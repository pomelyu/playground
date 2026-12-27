"""Compare noisy, identity and ground-height lidar priors against offline PAI extrinsics."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from build_lidar_report import build_report
from calibrate_pai_lidar import (ALGORITHMS, LIDAR, add_prior_options, calibrate_algorithms,
                                 get_prior_settings, read_table, select_spin_indices)


def build_pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = translation
    return matrix


def perturb_pose(matrix, degrees, metres):
    rotation = Rotation.from_matrix(matrix[:3, :3]) * Rotation.from_rotvec(np.radians(degrees))
    return build_pose(rotation, matrix[:3, 3] + metres)


SPHERE_RADII = (10, 30, 60)
RANGE_EDGES = (3, 10, 20, 30, 50, 65)
RMSE_COLUMNS = [f"sphere_rmse_{radius}m_m" for radius in SPHERE_RADII] + [
    "range_stratified_rmse_3_65m_uniform_m"
]


ERROR_COLUMNS = [*RMSE_COLUMNS, "rotation_deg", "translation_m", "yaw_deg", "pitch_deg",
                 "roll_deg", "dx_m", "dy_m", "dz_m"]
RMSE_PAIRS = [label for metric in RMSE_COLUMNS for label in (f"before_{metric}", metric)]


def add_initial_errors(report):
    """Pair each estimate with its initial errors, including count-specific ground priors."""
    keys = (["clip"] if "clip" in report else []) + ["prior", "frames"]
    baseline = report.loc[report.status == "initial"].set_index(keys)
    if not baseline.index.is_unique:
        raise ValueError("Duplicate initial errors for a calibration configuration")
    lookup = report[keys].copy()
    lookup.loc[lookup.prior.isin(["identity", "noisy"]), "frames"] = 0
    initial = baseline.reindex(pd.MultiIndex.from_frame(lookup))[ERROR_COLUMNS]
    if initial.isna().any().any():
        raise ValueError("Missing initial errors for a calibration configuration")
    paired = report.copy()
    for metric in ERROR_COLUMNS:
        paired.insert(paired.columns.get_loc(metric), f"before_{metric}", initial[metric].to_numpy())
    return paired


def accumulate_range_moments(points, moments):
    """Accumulate sums of [x,y,z,1] outer products in half-open 3D range bins."""
    coordinates = np.asarray(points, dtype=float)
    squared_ranges = np.einsum("ij,ij->i", coordinates, coordinates)
    bins = np.searchsorted(np.square(RANGE_EDGES), squared_ranges, side="right")
    for index, moment in enumerate(moments, start=1):
        selected = coordinates[bins == index]
        moment[:3, :3] += selected.T @ selected
        total = selected.sum(axis=0)
        moment[:3, 3] += total
        moment[3, :3] += total
        moment[3, 3] += len(selected)


def compute_displacement_rmse(matrix, reference, moments):
    """Exact sphere and uniform-band displacement RMSE in metres."""
    difference = matrix[:3] - reference[:3]
    translation_squared = np.sum(difference[:, 3] ** 2)
    rotation_factor = np.sum(difference[:, :3] ** 2) / 3
    spheres = np.sqrt(translation_squared + np.square(SPHERE_RADII) * rotation_factor)
    # Each band contributes equally, retaining real directions and cross terms.
    counts = moments[:, 3, 3]
    if np.any(counts == 0):
        raise ValueError("Uniform range RMSE requires points in every 3–65 m band")
    sums = np.einsum("ij,bjk,ik->b", difference, moments, difference)
    return [*spheres, np.sqrt(max(0., np.mean(sums / counts)))]


def measure_error(matrix, reference, moments):
    """Signed ZYX angles of estimated rotation times inverse truth, and vehicle-frame offsets."""
    rotation = Rotation.from_matrix(matrix[:3, :3] @ reference[:3, :3].T)
    translation = matrix[:3, 3] - reference[:3, 3]
    return [*compute_displacement_rmse(matrix, reference, moments),
            np.degrees(rotation.magnitude()), np.linalg.norm(translation),
            *rotation.as_euler("ZYX", degrees=True), *translation]


def prepare_evaluation(clip, selections):
    """Score on the full clip. Only selected spins contribute to each ground prior."""
    dimensions = read_table(clip / "vehicle_dimensions").loc[clip.name]
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    heights = {}
    moments = np.zeros((len(RANGE_EDGES) - 1, 4, 4))
    selected_indices = set().union(*selections.values())
    for index in range(len(spins)):
        points = DracoPy.decode(spins.iloc[index].draco_encoded_pointcloud).points
        accumulate_range_moments(points, moments)
        if index not in selected_indices:
            continue
        lateral = np.abs(points[:, 1])
        is_near_road = ((np.abs(points[:, 0]) < dimensions.length)
                        & (lateral > dimensions.width / 2 + .25)
                        & (lateral < dimensions.width / 2 + 2)
                        & (points[:, 2] < -dimensions.height / 2))
        if is_near_road.sum() >= 30:
            heights[index] = -np.median(points[is_near_road, 2])
    priors = {}
    for count, indices in selections.items():
        samples = [heights[index] for index in indices if index in heights]
        if not samples:
            raise ValueError(f"No usable ground returns for {count} frames")
        prior = np.eye(4)
        prior[2, 3] = np.median(samples)
        priors[count] = prior
    return priors, moments


def write_lidar_reports(report, csv_path):
    """Export the detailed table and one equal-weight summary per method and selection."""
    if report.duplicated(["clip", "prior", "frames", "algorithm"]).any():
        raise ValueError("Duplicate LiDAR results for the same clip and configuration")
    summary = []
    for (prior, frames, algorithm), group in report.groupby(["prior", "frames", "algorithm"]):
        row = dict(prior=prior, frames=frames, stage=algorithm, clip_count=len(group),
                   fitted_clips=int((group.status == "fitted").sum()),
                   status=",".join(sorted(group.status.unique())))
        for metric in [*RMSE_COLUMNS, "rotation_deg", "translation_m"]:
            key = metric.removesuffix("_m") + "_cm" if metric.endswith("_m") else metric
            for prefix in ("before_", ""):
                values = group[prefix + metric]
                score = np.sqrt(np.mean(values ** 2)) if metric in RMSE_COLUMNS else values.mean()
                row[prefix + key] = score * (100 if metric.endswith("_m") else 1)
        summary.append(row)
    report.to_csv(csv_path, index=False)
    pd.DataFrame(summary).to_csv(csv_path.with_name("comparison.csv"), index=False)
    print(build_report(csv_path))


def parse_arguments(parser):
    parser.add_argument("--clip", "--clip-dir", "--pai-clip", type=Path, required=True)
    parser.add_argument("--counts", "--frame-counts", "--frame_counts", nargs="+",
                        default=["1", "10", "100", "all"])
    parser.add_argument("--algorithm", nargs="+", choices=sorted(ALGORITHMS), default=list(ALGORITHMS))
    parser.add_argument("--workers", type=int, default=1)
    # argparse normally stops at the first number with "--counts=1 10 100".
    arguments = []
    for argument in sys.argv[1:]:
        if argument.startswith(("--counts=", "--frame-counts=", "--frame_counts=")):
            arguments.extend(argument.split("=", 1))
        else:
            arguments.append(argument)
    return parser.parse_args(arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trans_std", type=float, default=.10, help="Per-axis standard deviation in metres")
    parser.add_argument("--rot_std", type=float, default=1.0, help="Per-axis rotation vector std in degrees")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output/pai_lidar_experiment"))
    add_prior_options(parser)
    args = parse_arguments(parser)
    if not all(np.isfinite(value) and value >= 0 for value in (args.rot_std, args.trans_std)):
        parser.error("Noise standard deviations must be finite and nonnegative")
    try:
        noisy_prior = get_prior_settings(args, max(args.rot_std, 1e-6), max(args.trans_std, 1e-6))
    except ValueError as error:
        parser.error(str(error))
    extrinsics = read_table(args.clip / "sensor_extrinsics.offline").loc[args.clip.name]
    row = extrinsics.loc[LIDAR]
    truth = build_pose(Rotation.from_quat(row[["qx", "qy", "qz", "qw"]].values),
                       row[["x", "y", "z"]].values)
    # Preserve the original script's seeded draw for this sensor.
    generator = np.random.default_rng(args.seed)
    noise = generator.normal(size=(extrinsics.index.get_loc(LIDAR) + 1, 6))[-1]
    noisy = perturb_pose(truth, noise[:3] * args.rot_std, noise[3:] * args.trans_std)
    args.output.mkdir(parents=True, exist_ok=True)
    total = len(read_table(args.clip / LIDAR / "pointclouds"))
    try:
        selections = {len(indices): indices for indices in
                      (select_spin_indices(count, total) for count in args.counts)}
    except ValueError as error:
        parser.error(str(error))
    ground_priors, moments = prepare_evaluation(args.clip, selections)
    records = []
    experiments = {}
    jobs = []
    for name, fixed_prior in {"noisy": noisy, "identity": np.eye(4), "identity+estimate_ground": None}.items():
        priors = ground_priors if fixed_prior is None else dict.fromkeys(selections, fixed_prior)
        experiments[name] = dict(priors={count: pose.tolist() for count, pose in priors.items()}, results={})
        if fixed_prior is not None:
            (args.output / f"{name}.json").write_text(json.dumps({LIDAR: fixed_prior.tolist()}, indent=2))
            records.append([name, "baseline", 0, "initial", 0, *measure_error(fixed_prior, truth, moments), None])
        for count, prior in priors.items():
            if fixed_prior is None:
                records.append([name, "baseline", count, "initial", 0, *measure_error(prior, truth, moments), None])
            jobs.append((name, count, prior))

    columns = ["prior", "algorithm", "frames", "status", "matches", *ERROR_COLUMNS, "shared_voxels"]
    print("Before calibration (RMSE in metres, frames=0 applies to all counts)", flush=True)
    print(pd.DataFrame(records, columns=columns)[["prior", "frames", *RMSE_COLUMNS]]
          .to_string(index=False), flush=True)

    def run_comparison(job):
        name, count, prior = job
        print(f"Calibrating {name} with {count} spins", flush=True)
        return calibrate_algorithms(args.clip, count, args.algorithm, prior=prior,
                                    regularizer=noisy_prior if name == "noisy" else None)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for (name, count, _), results in zip(jobs, executor.map(run_comparison, jobs)):
            experiments[name]["results"][count] = results
            for algorithm, result in results.items():
                errors = measure_error(np.asarray(result["lidar_to_vehicle"]), truth, moments)
                records.append([name, algorithm, count, result["status"], result["matches"], *errors, result.get("shared_voxels")])
    report = add_initial_errors(pd.DataFrame(records, columns=columns))
    report.insert(0, "clip", args.clip.name)
    write_lidar_reports(report, args.output / "errors.csv")
    payload = dict(clip=args.clip.name, seed=args.seed, trans_std=args.trans_std, rot_std=args.rot_std,
                   truth=truth.tolist(), experiments=experiments,
                   evaluation=dict(sphere_radii_m=SPHERE_RADII, range_edges_m=RANGE_EDGES,
                                   range_weighting="uniform", spins=total,
                                   points_per_band=moments[:, 3, 3].astype(int).tolist(),
                                   metrics=report[["prior", "algorithm", "frames", "status", *RMSE_PAIRS]]
                                   .to_dict(orient="records")))
    (args.output / "results.json").write_text(json.dumps(payload, indent=2))
    print(report[["prior", "algorithm", "frames", "status", *RMSE_PAIRS]].to_string(index=False))


if __name__ == "__main__":
    main()
