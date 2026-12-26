"""Refine PAI camera-to-vehicle poses with the raw lidar pose held fixed."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_pai import (LIDAR, build_motion_model, build_pose, extract_scan,
                           fit_camera, read_frames, read_table, transform_returns)


def read_poses(clip, table_name):
    rows = read_table(clip / table_name).loc[clip.name]
    return {name: build_pose(Rotation.from_quat(row[["qx", "qy", "qz", "qw"]].values),
                             row[["x", "y", "z"]].values)
            for name, row in rows.iterrows()}


def validate_camera_pose(matrix):
    pose = np.asarray(matrix, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("Expected a rigid 4x4 camera-to-vehicle matrix")
    return pose


def calibrate_camera_sets(clip_dir, counts, priors):
    """Reuse motion-compensated returns and distance maps across independent fits."""
    clip = Path(clip_dir)
    raw = read_poses(clip, "sensor_extrinsics")
    lidar = raw[LIDAR]
    intrinsics = read_table(clip / "camera_intrinsics.offline").loc[clip.name]
    names = intrinsics.index.tolist()
    initial = {}
    for label, poses in priors.items():
        source = raw if poses is None else poses
        initial[label] = {name: validate_camera_pose(source[name]) for name in names}
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    if not counts or min(counts) < 1 or max(counts) > len(spins):
        raise ValueError(f"Frame counts must be between 1 and {len(spins)}")
    selections = {count: (np.linspace(0, len(spins) - 1, count).round().astype(int).tolist()
                          if count > 1 else [len(spins) // 2]) for count in counts}
    indices = sorted(set().union(*selections.values()))
    scans = {index: extract_scan(spins.iloc[index]) for index in indices}
    trajectory = read_table(clip / "egomotion.offline" / "egomotion.offline")
    interpolate_poses = build_motion_model(trajectory)
    results = {label: {count: dict(spin_indices=selected, lidar_to_vehicle=lidar.tolist(),
                                   camera_to_vehicle={}, frame_indices={}, timestamps_us={})
                       for count, selected in selections.items()} for label in initial}
    for name in names:
        row = intrinsics.loc[name]
        model = json.loads(row.model_parameters)
        mask = cv2.imdecode(np.frombuffer(row.ego_mask_image_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        frames = read_frames(clip / name, scans, mask)
        samples = {index: (transform_returns(scans[index], lidar, frames[index][0], interpolate_poses),
                           frames[index][2]) for index in indices}
        for count, selected in selections.items():
            observations = [samples[index] for index in selected]
            for label, poses in initial.items():
                result = results[label][count]
                pose = fit_camera(observations, poses[name], model)
                result["camera_to_vehicle"][name] = pose.tolist()
                result["frame_indices"][name] = [frames[index][1] for index in selected]
                result["timestamps_us"][name] = [frames[index][0] for index in selected]
        del frames, samples, observations
    return results


def calibrate_camera(clip_dir, frame_counts, *, prior=None):
    """Use raw camera poses unless supplied a camera-name to 4x4 matrix mapping."""
    return calibrate_camera_sets(clip_dir, [frame_counts], {"initial": prior})["initial"][frame_counts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", "--clip", type=Path, required=True)
    parser.add_argument("--frame-counts", "--frame_counts", type=int, required=True)
    parser.add_argument("--initial", type=Path, help="JSON mapping camera names to camera-to-vehicle matrices")
    parser.add_argument("--output", type=Path, default=Path("output/pai_camera/calibration.json"))
    args = parser.parse_args()
    try:
        prior = json.loads(args.initial.read_text()) if args.initial else None
        result = calibrate_camera(args.clip_dir, args.frame_counts, prior=prior)
    except (KeyError, ValueError, OSError, StopIteration, RuntimeError) as error:
        parser.error(f"Cannot calibrate cameras: {error or 'missing clip data'}")
    payload = dict(clip=args.clip_dir.name, frame_counts=args.frame_counts, **result)
    output = json.dumps(payload, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
