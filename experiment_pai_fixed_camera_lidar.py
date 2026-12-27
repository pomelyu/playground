"""Compare saved Gaussian ICP poses with LiDAR refinement against seven fixed cameras.

Run from the project root after experiment_pai_lidar_calibration.py. Camera
poses are fixed throughout. LiDAR truth is used only for error evaluation.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from calibrate_pai import build_motion_model, extract_scan, project_points, read_frames, read_table
from calibrate_pai_camera import read_poses
from calibrate_pai_lidar import LIDAR, update_pose
from calibration_prior import GaussianPrior
from experiment_pai_lidar_calibration import (ERROR_COLUMNS, RMSE_COLUMNS, add_initial_errors, measure_error,
                                              prepare_evaluation, write_lidar_reports)


def prepare_returns(scan, interpolate):
    _, points, times, _ = scan
    rotation, position = interpolate(times)
    return points, rotation.as_matrix(), position


def select_edges(returns, frame_time, interpolate, camera, model, anchor, limit, generator):
    # Map vehicle axes at each return time into the camera at exposure time.
    points, rotations, positions = returns
    frame_rotation, frame_position = interpolate(frame_time)
    world_rotation = frame_rotation.as_matrix() @ camera[:3, :3]
    center = frame_position + frame_rotation.apply(camera[:3, 3])
    motion = world_rotation.T @ rotations
    translation = (positions - center) @ world_rotation
    vehicle = points @ anchor[:3, :3].T + anchor[:3, 3]
    rays = np.einsum("nij,nj->ni", motion, vehicle) + translation
    pixels = project_points(rays, np.eye(4), model)
    visible = np.flatnonzero(((pixels >= 0) & (pixels < model["resolution"])).all(axis=1))
    if len(visible) > limit:
        visible = generator.choice(visible, limit, replace=False)
    return points[visible], motion[visible], translation[visible]


def sample_distance(maps, frames, pixels):
    """Bilinear interpolation and its derivative. Off-image samples have zero support."""
    horizontal, vertical = pixels.T
    height, width = maps.shape[1:]
    inside = (horizontal >= 0) & (horizontal < width-1) & (vertical >= 0) & (vertical < height-1)
    columns = np.clip(horizontal.astype(int), 0, width-2)
    rows = np.clip(vertical.astype(int), 0, height-2)
    fraction_x = horizontal - columns
    fraction_y = vertical - rows
    top = maps[frames, rows, columns].astype(float)
    bottom = maps[frames, rows+1, columns].astype(float)
    slope_top = maps[frames, rows, columns+1] - top
    slope_bottom = maps[frames, rows+1, columns+1] - bottom
    slope_x = slope_top + fraction_y * (slope_bottom - slope_top)
    slope_y = bottom - top + fraction_x * (slope_bottom - slope_top)
    distance = top + fraction_y * (bottom - top) + fraction_x * slope_x
    distance[~inside] = 1e4
    return distance, np.column_stack((slope_x, slope_y))


def score_edges(rays, model, maps, frames, width):
    """F-theta edge similarity and derivative with respect to camera coordinates."""
    radial = np.maximum(np.linalg.norm(rays[:, :2], axis=1), 1e-10)
    direction = rays[:, :2] / radial[:, None]
    depth = rays[:, 2]
    angle = np.arctan2(radial, depth)
    polynomial = model["angle_to_pixeldist_poly"]
    radius = np.polynomial.polynomial.polyval(angle, polynomial)
    slope = np.polynomial.polynomial.polyval(angle, np.polynomial.polynomial.polyder(polynomial))
    pixels = model["principal_point"] + direction * radius[:, None]
    distance, gradient = sample_distance(maps, frames, pixels)
    distance /= 8
    gradient /= 8
    similarity = np.exp(-.5 * (distance / width)**2)
    similarity[angle > model["max_angle"]] = 0
    radial_gradient = (gradient * direction).sum(axis=1)
    angular = radial_gradient * slope / (radial**2 + depth**2)
    tangent = gradient - radial_gradient[:, None] * direction
    lateral = tangent * (radius / radial)[:, None] + direction * (angular * depth)[:, None]
    derivative = np.column_stack((lateral, -angular * radial))
    return -similarity.mean(), derivative * (similarity * distance / (width**2 * len(rays)))[:, None]


def refine_lidar(observations, initial, anchor, regularizer, has_icp):
    # Optimize rotation in degrees and translation in 5 cm units.
    scales = np.array([np.pi / 180] * 3 + [.05] * 3)
    # A local quadratic penalty retains ICP information in weak image directions.
    anchor_prior = GaussianPrior(.1, .05) if has_icp else None

    def compute_loss(offset):
        pose = update_pose(anchor, offset * scales)
        perturbations = np.eye(6) * 1e-6
        nearby = [update_pose(anchor, (offset + delta) * scales) for delta in perturbations]
        rotation_derivatives = (np.array([matrix[:3, :3] for matrix in nearby[:3]]) - pose[:3, :3]) / 1e-6
        loss = 0.
        gradient = np.zeros(6)
        for points, motion, translation, model, maps, frames in observations:
            vehicle = points @ pose[:3, :3].T + pose[:3, 3]
            rays = np.einsum("nij,nj->ni", motion, vehicle) + translation
            cost, derivative = score_edges(rays, model, maps, frames, width)
            vehicle_gradient = np.einsum("nij,ni->nj", motion, derivative)
            loss += cost
            gradient[:3] += np.einsum("ij,kij->k", vehicle_gradient.T @ points, rotation_derivatives)
            gradient[3:] += vehicle_gradient.sum(axis=0) * scales[3:]
        loss /= len(observations)
        gradient /= len(observations)
        for reference, prior in [(initial, regularizer), (anchor, anchor_prior)]:
            if prior is None:
                continue
            def compute_penalty(candidate):
                residual = prior.compute_residuals(candidate, reference)
                return .5 * (residual @ residual) / 1000
            penalty = compute_penalty(pose)
            loss += penalty
            gradient += (np.array([compute_penalty(candidate) for candidate in nearby]) - penalty) / 1e-6
        return loss, gradient

    offset = np.zeros(6)
    for width in (10., 4., 1.8):
        solution = minimize(compute_loss, offset, jac=True, method="L-BFGS-B",
                            bounds=[(-3., 3.)] * 6, options={"maxiter": 35})
        offset = solution.x
    return update_pose(anchor, offset * scales), solution.message


def classify_solution(message):
    if message.startswith("CONVERGENCE"):
        return "fitted"
    return "iteration_limit" if "LIMIT" in message else "line_search_failed"


def run_clip(clip, baseline, output, limit):
    payload = json.loads((baseline / clip.name / "results.json").read_text())
    if payload["clip"] != clip.name:
        raise ValueError("ICP clip mismatch")
    trial = payload["experiments"]["noisy"]
    initial = np.asarray(trial["priors"]["1"])
    regularizer = GaussianPrior(**trial["results"]["1"]["icp"]["gaussian_prior"])
    intrinsics = read_table(clip / "camera_intrinsics.offline").loc[clip.name]
    cameras = {label: read_poses(clip, table) for label, table in
               [("ICP + Raw cameras", "sensor_extrinsics"), ("ICP + Offline cameras", "sensor_extrinsics.offline")]}
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    interpolate = build_motion_model(read_table(clip / "egomotion.offline" / "egomotion.offline"))
    selections = {int(count): models["icp"]["spin_indices"] for count, models in trial["results"].items()}
    scans = {index: extract_scan(spins.iloc[index]) for index in sorted(set().union(*selections.values()))}
    returns = {index: prepare_returns(scan, interpolate) for index, scan in scans.items()}
    print(clip.name, "reading images", flush=True)
    views = {}
    for name, row in intrinsics.iterrows():
        model = json.loads(row.model_parameters)
        mask = cv2.imdecode(np.frombuffer(row.ego_mask_image_png, np.uint8), 0)
        frames = read_frames(clip / name, scans, mask)
        # Store the distance maps in eighths of a pixel to bound memory.
        maps = np.stack([np.minimum(frame[2]*8, 255).round().astype(np.uint8) for frame in frames.values()])
        views[name] = model, {index: (frame[0], number) for number, (index, frame) in enumerate(frames.items())}, maps
        del frames
    estimates = {}
    for count, selected in selections.items():
        baseline_result = trial["results"][str(count)]["icp"]
        anchor = np.asarray(baseline_result["lidar_to_vehicle"])
        estimates[count] = {"icp": baseline_result}
        for label, poses in cameras.items():
            generator = np.random.default_rng(42)
            observations = []
            for name, (model, times, maps) in views.items():
                samples = [select_edges(returns[index], times[index][0], interpolate, poses[name], model,
                                        anchor, limit, generator) for index in selected]
                points, motion, translation = map(np.concatenate, zip(*samples))
                frame_ids = np.repeat([times[index][1] for index in selected], [len(sample[0]) for sample in samples])
                if len(points):
                    observations.append((points, motion, translation, model, maps, frame_ids))
            if len(observations) != len(views):
                raise ValueError("No visible points in at least one camera")
            pose, message = refine_lidar(observations, initial, anchor, regularizer, baseline_result["status"] == "fitted")
            estimates[count][label] = dict(lidar_to_vehicle=pose.tolist(), status=classify_solution(message),
                                           matches=sum(len(item[0]) for item in observations), optimizer=message)
            print(clip.name, count, label, message, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(dict(clip=clip.name, initial=initial.tolist(),
        max_points_per_view=limit, estimates=estimates), indent=2))
    truth = np.asarray(payload["truth"])
    _, moments = prepare_evaluation(clip, {})
    records = [[clip.name, "noisy", "baseline", 0, "initial", 0, *measure_error(initial, truth, moments)]]
    for count, methods in estimates.items():
        for label, method in methods.items():
            errors = measure_error(np.asarray(method["lidar_to_vehicle"]), truth, moments)
            records.append([clip.name, "noisy", label, count, method["status"], method["matches"], *errors])
    report = add_initial_errors(pd.DataFrame(records, columns=["clip", "prior", "algorithm", "frames",
                                                               "status", "matches", *ERROR_COLUMNS]))
    write_lidar_reports(report, output / "errors.csv")


def summarize_experiment(output, baseline):
    """Compare identical spins to saved ICP scores and report per-clip improvements."""
    reports = []
    for result_path in sorted(output.glob("*/results.json")):
        payload = json.loads(result_path.read_text())
        table = pd.read_csv(result_path.with_name("errors.csv"))
        if not table["clip"].eq(payload["clip"]).all():
            raise ValueError("Mismatched experiment clip")
        reports.append(table)
    report = pd.concat(reports, ignore_index=True)
    previous = pd.read_csv(baseline / "all_errors.csv")
    previous = previous[(previous.prior == "noisy") & (previous.algorithm == "icp")]
    keys = ["clip", "frames"]
    reference = report[report.algorithm == "icp"].set_index(keys)
    np.testing.assert_allclose(reference[ERROR_COLUMNS], previous.set_index(keys).loc[reference.index, ERROR_COLUMNS],
                               atol=1e-8)
    write_lidar_reports(report, output / "all_errors.csv")
    metric = RMSE_COLUMNS[-1]
    paired = report[report.algorithm != "baseline"].pivot(index=keys, columns="algorithm", values=metric) * 100
    for label in list(paired.columns):
        if label != "icp":
            paired[label + " improvement_pct"] = 100 * (1 - paired[label] / paired.icp)
    paired.to_csv(output / "per_clip_cm.csv")
    print(paired.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", type=Path)
    mode.add_argument("--summarize", action="store_true", dest="is_summary")
    parser.add_argument("--baseline", type=Path, default=Path("output/gaussian/lidar"))
    parser.add_argument("--output", type=Path, default=Path("output/fixed_camera_lidar"))
    parser.add_argument("--max-points", type=int, default=300)
    args = parser.parse_args()
    if args.is_summary:
        summarize_experiment(args.output, args.baseline)
        return
    if args.max_points < 1:
        parser.error("max-points must be positive")
    cv2.setNumThreads(1)
    run_clip(args.clip, args.baseline, args.output / args.clip.name, args.max_points)


if __name__ == "__main__":
    main()
