"""Refine noisy sensor-to-vehicle poses on a local Physical AI AV clip.

Run with uv run --with DracoPy --with opencv-python-headless calibrate_pai.py
Use --initial path/to/noisy.json to reuse sensor-to-vehicle matrices (metres).
"""
import argparse
import json
from pathlib import Path

import cv2
import DracoPy
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation, Slerp

LIDAR = "lidar_top_360fov"


def read_table(folder):
    return pd.read_parquet(next(folder.glob("*.parquet")))


def build_pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = translation
    return matrix


def perturb_pose(matrix, degrees, metres):
    rotation = Rotation.from_matrix(matrix[:3, :3]) * Rotation.from_rotvec(np.radians(degrees))
    return build_pose(rotation, matrix[:3, 3] + metres)


def measure_error(matrix, reference):
    rotation = Rotation.from_matrix(matrix[:3, :3].T @ reference[:3, :3])
    return [float(np.degrees(rotation.magnitude())), float(np.linalg.norm(matrix[:3, 3] - reference[:3, 3]))]


def extract_scan(row):
    cloud = DracoPy.decode(row.draco_encoded_pointcloud)
    attributes = {attribute["name"]: attribute["data"] for attribute in cloud.attributes}
    points = cloud.points.astype(float)
    # The nearby road approximates vehicle z=0. Exclude the car footprint.
    road = points[(abs(points[:, 0]) < 5) & (abs(points[:, 1]) < 3)
                  & (abs(points[:, 1]) > 1) & (points[:, 2] < -1.8)]
    # Compare consecutive returns along each laser ring, retaining the near
    # side of occlusion boundaries and strong reflectance transitions.
    rings, columns = attributes["model_element"].astype(int).T
    order = np.lexsort((columns, rings))
    left, right = order[:-1], order[1:]
    ranges = np.linalg.norm(points, axis=1)
    intensity = attributes["intensity"].astype(float).ravel()
    is_neighbor = (rings[left] == rings[right]) & (columns[right] - columns[left] <= 3)
    has_edge = (abs(ranges[left] - ranges[right]) > 1.0) | (abs(intensity[left] - intensity[right]) > 25)
    nearest = np.where(ranges[left] < ranges[right], left, right)
    indices = np.unique(nearest[is_neighbor & has_edge & (ranges[nearest] > 4) & (ranges[nearest] < 80)])
    return road[::5], points[indices], attributes["timestamp"].ravel()[indices], int(
        (row.spin_start_timestamp + row.spin_end_timestamp) // 2)


def fit_lidar(road, initial):
    yaw, pitch, roll = Rotation.from_matrix(initial[:3, :3]).as_euler("ZYX")

    def compute_heights(parameters):
        normal = Rotation.from_euler("ZYX", [yaw, *parameters[:2]]).as_matrix()[2]
        return road @ normal + parameters[2]

    result = least_squares(compute_heights, [pitch, roll, initial[2, 3]], loss="soft_l1", f_scale=.04)
    return build_pose(Rotation.from_euler("ZYX", [yaw, *result.x[:2]]), [*initial[:2, 3], result.x[2]])


def build_motion_model(trajectory):
    times = trajectory.timestamp.to_numpy()
    rotations = Slerp(times, Rotation.from_quat(trajectory[["qx", "qy", "qz", "qw"]].values))

    def interpolate_poses(timestamps):
        timestamps = np.clip(timestamps, times[0], times[-1])
        return rotations(timestamps), np.stack(
            [np.interp(timestamps, times, trajectory[axis]) for axis in "xyz"], axis=-1)

    return interpolate_poses


def transform_returns(scan, lidar, frame_time, interpolate_poses):
    _, points, timestamps, _ = scan
    rotation, position = interpolate_poses(timestamps)
    camera_rotation, camera_position = interpolate_poses(frame_time)
    world = rotation.apply(points @ lidar[:3, :3].T + lidar[:3, 3]) + position
    return camera_rotation.inv().apply(world - camera_position)


def project_points(points, pose, model):
    rays = (points - pose[:3, 3]) @ pose[:3, :3]
    radius = np.maximum(np.hypot(*rays[:, :2].T), 1e-10)
    angle = np.arctan2(radius, rays[:, 2])
    scale = np.polynomial.polynomial.polyval(angle, model["angle_to_pixeldist_poly"]) / radius
    pixels = model["principal_point"] + rays[:, :2] * scale[:, None]
    pixels[angle > model["max_angle"]] = -1000
    return pixels


def read_frames(folder, scans, mask, *, on_frame=None):
    times = read_table(folder / "frame_timestamps").sort_index().timestamp
    video = cv2.VideoCapture(str(next((folder / "video").glob("*.mp4"))))
    frames = {}
    for index, scan in scans.items():
        frame = int((times - scan[-1]).abs().idxmin())
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        is_loaded, image = video.read()
        if not is_loaded:
            raise RuntimeError(f"Cannot decode {folder} frame {frame}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if on_frame is not None:
            on_frame(index, gray)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 45, 110)
        edges[mask != 0] = 0
        distances = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
        frames[index] = (int(times.loc[frame]), frame, distances)
    video.release()
    return frames


def fit_camera(samples, initial, model, *, rotation_penalty=.001, translation_penalty=.005,
               widths=(10, 4, 1.8), max_iterations=35, search_limit=3.):
    # Optimize in units of one degree and five centimetres. Keep the
    # candidate set fixed so moving points off screen cannot improve the score.
    observations = []
    for points, distances in samples:
        pixels = project_points(points, initial, model)
        is_visible = ((pixels >= 0) & (pixels < model["resolution"])).all(axis=1)
        observations.append((points[is_visible], distances))
    if not sum(len(points) for points, _ in observations):
        raise ValueError("No projected edges in camera view")

    def make_candidate(offset):
        return perturb_pose(initial, offset[:3], offset[3:] * .05)

    def compute_loss(offset):
        pose = make_candidate(offset)
        scores = []
        for points, distances in observations:
            pixels = project_points(points, pose, model)
            residual = map_coordinates(distances, pixels.T[::-1], order=1, cval=1000, output=float)
            scores.append(np.exp(-.5 * (residual / width) ** 2))
        return (-np.concatenate(scores).mean() + rotation_penalty * (offset[:3] @ offset[:3])
                + translation_penalty * (offset[3:] @ offset[3:]))

    offset = np.zeros(6)
    for width in widths:
        result = minimize(compute_loss, offset, method="L-BFGS-B", bounds=[(-search_limit, search_limit)] * 6,
                          options={"eps": .0001, "maxiter": max_iterations})
        offset = result.x
    return make_candidate(offset)


def align_rig_to_priors(poses, initial):
    """Resolve the common rigid transform using independent zero-mean pose priors.

    Preserve all fitted camera-to-lidar transforms. This estimates absolute
    poses only to the extent that the supplied priors anchor the vehicle frame.
    """
    corrections = [initial[name][:3, :3] @ pose[:3, :3].T for name, pose in poses.items()]
    rotation = Rotation.from_matrix(np.stack(corrections)).mean()
    translations = [initial[name][:3, 3] - rotation.apply(pose[:3, 3]) for name, pose in poses.items()]
    correction = build_pose(rotation, np.mean(translations, axis=0))
    return {name: correction @ pose for name, pose in poses.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rotation-std-deg", type=float, default=.5)
    parser.add_argument("--translation-std-m", type=float, default=.05)
    parser.add_argument("--output", type=Path, default=Path("output/pai_calibration"))
    args = parser.parse_args()
    clip = args.clip or sorted(Path("data/pai").glob("*/sensor_extrinsics.offline"))[0].parent
    args.output.mkdir(parents=True, exist_ok=True)
    extrinsics = read_table(clip / "sensor_extrinsics.offline").loc[clip.name]
    truth = {name: build_pose(Rotation.from_quat(row[["qx", "qy", "qz", "qw"]].values),
                              row[["x", "y", "z"]].values) for name, row in extrinsics.iterrows()}
    initial_path = args.initial
    if initial_path is None:
        generator = np.random.default_rng(args.seed)
        noisy = {name: perturb_pose(matrix, generator.normal(0, args.rotation_std_deg, 3),
                                    generator.normal(0, args.translation_std_m, 3)).tolist()
                 for name, matrix in truth.items()}
        initial_path = args.output / "noisy.json"
        initial_path.write_text(json.dumps(noisy, indent=2))
    initial = {name: np.asarray(matrix, float) for name, matrix in json.loads(initial_path.read_text()).items()}
    if initial.keys() != truth.keys():
        parser.error("initial JSON must contain one pose per sensor in the clip")
    for name, matrix in initial.items():
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1])
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(matrix[:3, :3]) < 0):
            parser.error(f"invalid rigid transform for {name}")
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    if not 1 <= min(args.counts) <= max(args.counts) <= len(spins):
        parser.error(f"counts must be between 1 and {len(spins)}")
    selections = {count: np.linspace(0, len(spins)-1, count).round().astype(int).tolist()
                  if count > 1 else [len(spins)//2] for count in args.counts}
    scans = {index: extract_scan(spins.iloc[index]) for index in sorted(set().union(*selections.values()))}
    interpolate_poses = build_motion_model(read_table(clip / "egomotion.offline" / "egomotion.offline"))
    estimates = {"noisy": initial}
    for count, indices in selections.items():
        estimates[count] = {LIDAR: fit_lidar(np.vstack([scans[index][0] for index in indices]), initial[LIDAR])}
    frame_indices = {}
    for name, row in read_table(clip / "camera_intrinsics.offline").loc[clip.name].iterrows():
        print(name, flush=True)
        mask = cv2.imdecode(np.frombuffer(row.ego_mask_image_png, np.uint8), 0)
        frames = read_frames(clip / name, scans, mask)
        frame_indices[name] = {index: values[:2] for index, values in frames.items()}
        for count, indices in selections.items():
            samples = [(transform_returns(scans[index], estimates[count][LIDAR], frames[index][0],
                                          interpolate_poses), frames[index][2]) for index in indices]
            estimates[count][name] = fit_camera(samples, initial[name], json.loads(row.model_parameters))

    for count in selections:
        estimates[count] = align_rig_to_priors(estimates[count], initial)
    records = []
    for label, poses in estimates.items():
        for name, matrix in poses.items():
            errors = measure_error(matrix, truth[name])
            if name != LIDAR:
                errors += measure_error(np.linalg.inv(poses[LIDAR]) @ matrix,
                                        np.linalg.inv(truth[LIDAR]) @ truth[name])
            else:
                errors += [np.nan, np.nan]
            records.append([label, name, *errors])
    report = pd.DataFrame(records, columns=["selection", "sensor", "vehicle_deg", "vehicle_m",
                                            "lidar_deg", "lidar_m"])
    report.to_csv(args.output / "errors.csv", index=False)
    print(report.groupby("selection", sort=False).mean(numeric_only=True))
    payload = dict(clip=clip.name, spin_indices=selections, frame_time_us_and_index=frame_indices,
                   sensor_to_vehicle={"truth": truth, **estimates})
    (args.output / "results.json").write_text(json.dumps(payload, default=lambda matrix: matrix.tolist(), indent=2))


if __name__ == "__main__":
    main()
