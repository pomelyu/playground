"""Refine a static lidar-to-vehicle pose using per-return egomotion and point-to-plane ICP."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

LIDAR = "lidar_top_360fov"


def read_table(folder):
    return pd.read_parquet(next(folder.glob("*.parquet")))


def build_motion_model(trajectory):
    times = trajectory.timestamp.to_numpy()
    rotations = Slerp(times, Rotation.from_quat(trajectory[["qx", "qy", "qz", "qw"]].values))

    def interpolate_poses(timestamps):
        timestamps = np.clip(timestamps, times[0], times[-1])
        return rotations(timestamps), np.stack(
            [np.interp(timestamps, times, trajectory[axis]) for axis in "xyz"], axis=-1)

    return interpolate_poses


@dataclass
class Scan:
    points: np.ndarray
    rotations: np.ndarray
    positions: np.ndarray
    normals: np.ndarray


def rotate_vectors(rotations, vectors):
    return np.einsum("nij,nj->ni", rotations, vectors)


def transform_scan(scan, pose):
    vehicle = scan.points @ pose[:3, :3].T + pose[:3, 3]
    return rotate_vectors(scan.rotations, vehicle) + scan.positions


def prepare_scan(row, dimensions, initial, interpolate_poses):
    cloud = DracoPy.decode(row.draco_encoded_pointcloud)
    timestamps = next(item["data"] for item in cloud.attributes if item["name"] == "timestamp").ravel()
    points = cloud.points.astype(float)
    # Vehicle origin at rear axle. Pad the footprint for initial pose uncertainty.
    vehicle = points @ initial[:3, :3].T + initial[:3, 3]
    is_body = ((abs(vehicle[:, 0] - dimensions.rear_axle_to_bbox_center) < dimensions.length / 2 + .25)
               & (abs(vehicle[:, 1]) < dimensions.width / 2 + .25))
    indices = np.flatnonzero(~is_body & (np.linalg.norm(points, axis=1) < 65))
    if len(indices) < 12:
        raise ValueError(f"Insufficient points in spin {row.spin_index}")
    # Estimate normals on a denser sample than the one used for registration.
    generator = np.random.default_rng(int(row.spin_index))
    indices = generator.choice(indices, min(len(indices), 45000), replace=False)
    rotations, positions = interpolate_poses(timestamps[indices])
    world = rotations.apply(points[indices] @ initial[:3, :3].T + initial[:3, 3]) + positions
    centers = world[:8000]
    distances, neighbors = cKDTree(world).query(centers, k=12)
    patches = world[neighbors]
    patches -= patches.mean(axis=1, keepdims=True)
    values, axes = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
    is_plane = (distances[:, -1] < 1.5) & (values[:, 0] < .08 * values[:, 1])
    selected = np.flatnonzero(is_plane)
    # Store normals in lidar coordinates so they rotate with the updated pose.
    normals = rotations[selected].inv().apply(axes[selected, :, 0]) @ initial[:3, :3]
    return Scan(points[indices[selected]], rotations[selected].as_matrix(), positions[selected], normals)


def select_pairs(indices, scans):
    # Prefer overlapping views with enough displacement to constrain rotation.
    pairs = []
    for offset, first in enumerate(indices):
        for second in indices[offset + 1:]:
            distance = np.linalg.norm(scans[first].positions.mean(axis=0)
                                      - scans[second].positions.mean(axis=0))
            if distance >= 4 or second == indices[-1]:
                pairs.append((first, second))
                break
    return pairs


def compute_constraints(source, target, source_world, target_world, pose, radius):
    distances, nearest = cKDTree(target_world).query(source_world, distance_upper_bound=radius)
    matches = np.flatnonzero(np.isfinite(distances))
    targets = nearest[matches]
    rotation = pose[:3, :3]
    normals = target.normals[targets] @ rotation.T
    target_inverse = target.rotations[targets].transpose(0, 2, 1)
    relative = target_inverse @ source.rotations[matches]
    source_normals = rotate_vectors(relative.transpose(0, 2, 1), normals)
    agreement = np.sum(source_normals * (source.normals[matches] @ rotation.T), axis=1)
    delta = rotate_vectors(target_inverse, source_world[matches] - target_world[targets])
    residuals = np.sum(normals * delta, axis=1)
    # Left rotation increment about the sensor origin. Include the derivative
    # of the target plane normal as both scans depend on the same extrinsic.
    angular = (np.cross(source.points[matches] @ rotation.T, source_normals)
               - np.cross(target.points[targets] @ rotation.T + delta, normals))
    jacobian = np.column_stack((angular, source_normals - normals))
    is_consistent = (abs(agreement) > .95) & (abs(residuals) < radius * .35)
    return jacobian[is_consistent], residuals[is_consistent]


def fit_lidar(scans, indices, initial):
    pairs = select_pairs(indices, scans)
    if not pairs:
        return initial, 0, "single_spin"
    pose = initial.copy()
    # Prior scales limit drift in weakly observed directions, especially height.
    scales = np.array([np.radians(.5)] * 3 + [.05] * 3)
    for radius in (1.2, .9, .7, .6, .5, .5, .5, .5):
        world = {index: transform_scan(scans[index], pose) for index in indices}
        information = np.zeros((6, 6))
        gradient = np.zeros(6)
        matches = 0
        for first, second in pairs:
            jacobian, residuals = compute_constraints(
                scans[first], scans[second], world[first], world[second], pose, radius)
            if len(residuals) < 40:
                continue
            weights = 1 / (1 + (residuals / .05) ** 2)
            weighted = jacobian.T * weights
            information += weighted @ jacobian
            gradient += weighted @ residuals
            matches += len(residuals)
        if matches < 100:
            return initial, matches, "insufficient_overlap"
        offset = np.r_[Rotation.from_matrix(pose[:3, :3] @ initial[:3, :3].T).as_rotvec(),
                       pose[:3, 3] - initial[:3, 3]]
        prior = np.diag((.05 / scales) ** 2) * max(1, matches / 3000)
        step = -np.linalg.solve(information + prior, gradient + prior @ offset)
        pose[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix() @ pose[:3, :3]
        pose[:3, 3] += step[3:]
    return pose, matches, "fitted"


def calibrate_lidar(clip_dir, frame_counts, *, prior=None):
    """Estimate one lidar-to-vehicle matrix. Start from identity unless an experiment supplies a prior."""
    clip = Path(clip_dir)
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    if not 1 <= frame_counts <= len(spins):
        raise ValueError(f"frame count must be between 1 and {len(spins)}")
    indices = (np.linspace(0, len(spins) - 1, frame_counts).round().astype(int).tolist()
               if frame_counts > 1 else [len(spins) // 2])
    dimensions = read_table(clip / "vehicle_dimensions").loc[clip.name]
    initial = np.eye(4) if prior is None else np.asarray(prior, dtype=float)
    if (initial.shape != (4, 4) or not np.isfinite(initial).all()
            or not np.allclose(initial[3], [0, 0, 0, 1])
            or not np.allclose(initial[:3, :3].T @ initial[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(initial[:3, :3]) < 0):
        raise ValueError("Expected a rigid 4x4 lidar-to-vehicle prior")
    trajectory = read_table(clip / "egomotion.offline" / "egomotion.offline")
    interpolate_poses = build_motion_model(trajectory)
    scans = {index: prepare_scan(spins.iloc[index], dimensions, initial, interpolate_poses)
             for index in indices}
    pose, matches, status = fit_lidar(scans, indices, initial)
    return dict(spin_indices=indices, lidar_to_vehicle=pose.tolist(), matches=matches, status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--frame-counts", type=int, required=True, help="Number of evenly sampled spins")
    args = parser.parse_args()
    try:
        result = calibrate_lidar(args.clip_dir, args.frame_counts)
    except (ValueError, KeyError, OSError, StopIteration) as error:
        parser.error(f"Cannot calibrate {args.clip_dir}: {error or 'missing clip data'}")
    payload = dict(clip=args.clip_dir.name, frame_counts=args.frame_counts, **result)
    destination = Path("output/pai_lidar/calibration.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(payload, indent=2, allow_nan=False)
    destination.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
