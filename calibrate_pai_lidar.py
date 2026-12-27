"""Refine a static lidar-to-vehicle pose using ICP, hand-eye calibration or voxel entropy."""
import argparse
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from calibration_prior import GaussianPrior

LIDAR = "lidar_top_360fov"
# Normalize mean losses to the effective correspondence count used by ICP.
EFFECTIVE_SAMPLES = 3000


def add_prior_options(parser):
    parser.add_argument("--prior-rotation-deg", type=float, help="Rotation prior sigma in degrees")
    parser.add_argument("--prior-translation-m", type=float, help="Translation prior sigma in metres")
    parser.add_argument("--prior-weight", type=float, default=1., help="Gaussian weight, zero disables it")


def get_prior_settings(args, rotation_deg=.3, translation_m=.05):
    return GaussianPrior(rotation_deg if args.prior_rotation_deg is None else args.prior_rotation_deg,
                         translation_m if args.prior_translation_m is None else args.prior_translation_m,
                         args.prior_weight)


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


def linearize_icp(scans, pairs, pose, radius):
    world = {index: transform_scan(scans[index], pose) for index in scans}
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
    return information, gradient, matches


def fit_lidar(scans, indices, initial, *, regularizer=None):
    pairs = select_pairs(indices, scans)
    if not pairs:
        return initial, 0, "single_spin"
    pose = initial.copy()
    for radius in (1.2, .9, .7, .6, .5, .5, .5, .5):
        information, gradient, matches = linearize_icp(scans, pairs, pose, radius)
        if matches < 100:
            return initial, matches, "insufficient_overlap"
        if regularizer is not None:
            scale = .05**2 * max(1, matches / EFFECTIVE_SAMPLES)
            regularizer.add_to_system(information, gradient, pose, initial, scale)
        step, _, rank, _ = np.linalg.lstsq(information, -gradient, rcond=1e-10)
        if rank < 6:
            return initial, matches, "underdetermined"
        pose[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix() @ pose[:3, :3]
        pose[:3, 3] += step[3:]
    return pose, matches, "fitted"


def register_scan_pair(source, target, target_center):
    """Fit a free rigid correction in world axes, centered on the target lidar."""
    points, normals = source
    target_points, target_normals = target
    tree = cKDTree(target_points)
    correction = np.eye(4)
    for radius in (1.2, .9, .7, .6, .5, .5, .5, .5):
        transformed = points @ correction[:3, :3].T + correction[:3, 3]
        distances, nearest = tree.query(transformed, distance_upper_bound=radius)
        indices = np.flatnonzero(np.isfinite(distances))
        matched_normals = target_normals[nearest[indices]]
        agreement = np.sum((normals[indices] @ correction[:3, :3].T) * matched_normals, axis=1)
        differences = transformed[indices] - target_points[nearest[indices]]
        residuals = np.sum(differences * matched_normals, axis=1)
        is_valid = (abs(agreement) > .95) & (abs(residuals) < radius * .35)
        if is_valid.sum() < 40:
            return None
        residuals = residuals[is_valid]
        directions = matched_normals[is_valid]
        offsets = transformed[indices[is_valid]] - target_center
        jacobian = np.column_stack((np.cross(offsets, directions), directions))
        weights = 1 / np.sqrt(1 + (residuals / .05) ** 2)
        step, _, rank, _ = np.linalg.lstsq(jacobian * weights[:, None], -residuals * weights, rcond=1e-6)
        if rank < 6:
            return None
        update = Rotation.from_rotvec(step[:3]).as_matrix()
        correction[:3, :3] = update @ correction[:3, :3]
        correction[:3, 3] = update @ (correction[:3, 3] - target_center) + target_center + step[3:]
    return correction, len(residuals)


def update_pose(initial, offset):
    pose = initial.copy()
    pose[:3, :3] = Rotation.from_rotvec(offset[:3]).as_matrix() @ initial[:3, :3]
    pose[:3, 3] += offset[3:]
    return pose


def compute_motion_residuals(offset, vehicle_motions, lidar_motions, initial):
    pose = update_pose(initial, offset)
    left = vehicle_motions @ pose
    right = pose @ lidar_motions
    mismatch = left[:, :3, :3] @ right[:, :3, :3].transpose(0, 2, 1)
    angles = Rotation.from_matrix(mismatch).as_rotvec()
    translation = left[:, :3, 3] - right[:, :3, 3]
    return np.r_[angles.ravel() / np.radians(.1), translation.ravel() / .03]


def solve_hand_eye(vehicle_motions, lidar_motions, initial, regularizer=None):
    def compute_residuals(offset):
        errors = compute_motion_residuals(offset, vehicle_motions, lidar_motions, initial)
        # Apply the original robust loss only to motion data, never to the Gaussian.
        robust = errors * np.sqrt(2 / (np.hypot(1, errors) + 1))
        if regularizer is None:
            return robust
        return np.r_[robust, regularizer.compute_residuals(update_pose(initial, offset), initial)]

    solution = least_squares(compute_residuals, np.zeros(6))
    if not solution.success or np.linalg.matrix_rank(solution.jac, tol=1e-5) < 6:
        return None
    return update_pose(initial, solution.x)


def linearize_hand_eye(vehicle_motions, lidar_motions, pose):
    """Soft-L1 IRLS in the same local coordinates as the entropy update."""
    def evaluate(offset):
        return compute_motion_residuals(offset, vehicle_motions, lidar_motions, pose)

    residuals = evaluate(np.zeros(6))
    epsilon = 1e-6
    jacobian = np.column_stack([(evaluate(delta) - evaluate(-delta)) / (2 * epsilon)
                                for delta in epsilon * np.eye(6)])
    weighted = jacobian.T / np.sqrt(1 + residuals**2)
    return weighted @ jacobian, weighted @ residuals


def estimate_motion_pairs(scans, indices, initial, pairs):
    # Use one actual return time per spin as its reference. Per-point poses
    # deskew the scan; the initial extrinsic seeds pairwise registration.
    references = {}
    clouds = {}
    for index in indices:
        scan = scans[index]
        if len(scan.points) < 40:
            continue
        reference = np.eye(4)
        reference[:3, :3] = scan.rotations[0]
        reference[:3, 3] = scan.positions[0]
        references[index] = reference
        normals = rotate_vectors(scan.rotations, scan.normals @ initial[:3, :3].T)
        clouds[index] = transform_scan(scan, initial), normals

    vehicle_motions, lidar_motions = [], []
    matches = 0
    for first, second in pairs:
        if first not in clouds or second not in clouds:
            continue
        source = references[first]
        target = references[second]
        registration = register_scan_pair(clouds[first], clouds[second], (target @ initial)[:3, 3])
        if registration is None:
            continue
        correction, count = registration
        vehicle_motions.append(np.linalg.inv(target) @ source)
        lidar_motions.append(np.linalg.inv(target @ initial) @ correction @ source @ initial)
        matches += count
    return np.asarray(vehicle_motions), np.asarray(lidar_motions), matches


def fit_hand_eye(scans, indices, initial, *, regularizer=None):
    pairs = select_pairs(indices, scans)
    if not pairs:
        return initial, 0, "single_spin"
    vehicle_motions, lidar_motions, matches = estimate_motion_pairs(scans, indices, initial, pairs)
    if len(vehicle_motions) < 2:
        return initial, matches, "insufficient_pairs"
    pose = solve_hand_eye(vehicle_motions, lidar_motions, initial, regularizer)
    if pose is None:
        return initial, matches, "underdetermined"
    return pose, matches, "fitted"


def group_entropy_voxels(world, spin_ids, width, shift):
    """Keep cells containing enough points and at least two different spins."""
    cells = np.floor(world / width + shift).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
    _, groups, counts = np.unique(keys, return_inverse=True, return_counts=True)
    # Spin IDs increase with input order, so the first and last identify overlap.
    first = np.full(len(counts), spin_ids.max())
    last = np.full(len(counts), spin_ids.min())
    np.minimum.at(first, groups, spin_ids)
    np.maximum.at(last, groups, spin_ids)
    is_shared = (counts >= 8) & (first != last)
    selected = np.flatnonzero(is_shared[groups])
    return selected, np.cumsum(is_shared)[groups[selected]] - 1, counts[is_shared]


def center_by_voxel(values, groups, counts):
    totals = np.zeros((len(counts), values.shape[1]))
    for column in range(values.shape[1]):
        totals[:, column] = np.bincount(groups, weights=values[:, column], minlength=len(counts))
    return values - (totals / counts[:, None])[groups]


def linearize_entropy(points, rotations, world, groups, counts, noise):
    """Minimize sum(n/2 * log det(cov + noise² I)) for fixed voxel membership.

    The tangent upper bound of log det gives a weighted least-squares step
    with the inverse covariance of each voxel as its precision matrix.
    """
    centered = center_by_voxel(world, groups, counts)
    products = centered[:, :, None] * centered[:, None, :]
    covariance = np.stack([np.bincount(groups, weights=component)
                           for component in products.reshape(-1, 9).T], axis=1).reshape(-1, 3, 3)
    covariance /= counts[:, None, None]
    precision = np.linalg.inv(covariance + noise**2 * np.eye(3))
    # Derivatives of R_ego (R_lidar p + t_lidar) for a left rotation update.
    angular = np.cross(points[:, None, :], rotations)
    jacobian = np.concatenate((angular, rotations), axis=2)
    jacobian = center_by_voxel(jacobian.reshape(-1, 18), groups, counts).reshape(-1, 3, 6)
    weighted = precision[groups] @ jacobian
    information = weighted.reshape(-1, 6).T @ jacobian.reshape(-1, 6)
    gradient = weighted.reshape(-1, 6).T @ centered.ravel()
    return information, gradient


def fit_entropy(scans, indices, initial, *, joint_with=None, regularizer=None):
    """One shared pose update per scale. Joint modes use mean losses per
    point and per motion or correspondence, with an optional fixed Gaussian prior.
    """
    matches = 0 if joint_with else None

    def report(pose, voxels, status):
        return pose, dict(matches=matches, shared_voxels=voxels), status

    if len(indices) < 2:
        return report(initial, 0, "single_spin")
    if joint_with:
        pairs = select_pairs(indices, scans)
    if joint_with == "hand-eye":
        vehicle_motions, lidar_motions, matches = estimate_motion_pairs(scans, indices, initial, pairs)
        if len(vehicle_motions) < 2:
            return report(initial, 0, "insufficient_pairs")
    # Scan points have already been shuffled deterministically. Limit peak memory.
    limit = 180000 // len(indices)
    samples = [scans[index] for index in indices]
    points = np.concatenate([scan.points[:limit] for scan in samples])
    rotations = np.concatenate([scan.rotations[:limit] for scan in samples])
    positions = np.concatenate([scan.positions[:limit] for scan in samples])
    spin_ids = np.repeat(np.arange(len(samples)), [min(limit, len(scan.points)) for scan in samples])
    if len(points) < 100:
        return report(initial, 0, "insufficient_overlap")
    pose = initial.copy()
    for iteration, width in enumerate((2., 2., 1.5, 1.5, 1., 1., .75, .75, .5, .5)):
        rotated = points @ pose[:3, :3].T
        world = rotate_vectors(rotations, rotated + pose[:3, 3]) + positions
        selected, groups, counts = group_entropy_voxels(world, spin_ids, width, .5 * (iteration % 2))
        if len(counts) < 10 or len(selected) < 100:
            return report(initial, len(counts), "insufficient_overlap")
        information, gradient = linearize_entropy(rotated[selected], rotations[selected], world[selected],
                                                  groups, counts, .02 * width)
        if joint_with:
            if joint_with == "hand-eye":
                extra_information, extra_gradient = linearize_hand_eye(vehicle_motions, lidar_motions, pose)
                scale = len(vehicle_motions)
            else:
                radius = (1.2, .9, .7, .6, .5, .5, .5, .5, .5, .5)[iteration]
                extra_information, extra_gradient, matches = linearize_icp(scans, pairs, pose, radius)
                if matches < 100:
                    return report(initial, len(counts), "insufficient_overlap")
                # Express ICP distances in units of its 5 cm Cauchy scale.
                scale = matches * .05**2
            information = information / len(selected) + extra_information / scale
            gradient = gradient / len(selected) + extra_gradient / scale
        if regularizer is not None:
            scale = (1 if joint_with else len(selected)) / EFFECTIVE_SAMPLES
            regularizer.add_to_system(information, gradient, pose, initial, scale)
        step, _, rank, _ = np.linalg.lstsq(information, -gradient, rcond=1e-10)
        if rank < 6:
            return report(initial, len(counts), "underdetermined")
        pose = update_pose(pose, step)
    return report(pose, len(counts), "fitted")


ALGORITHMS = {
    "icp": fit_lidar,
    "hand-eye": fit_hand_eye,
    "entropy": fit_entropy,
    "hand-eye-entropy-joint": partial(fit_entropy, joint_with="hand-eye"),
    "icp-entropy-joint": partial(fit_entropy, joint_with="icp"),
}


def select_spin_indices(frame_counts, total):
    count = total if frame_counts == "all" else int(frame_counts)
    if not 1 <= count <= total:
        raise ValueError(f"frame count must be between 1 and {total} or all")
    return (np.linspace(0, total - 1, count).round().astype(int).tolist()
            if count > 1 else [total // 2])


def calibrate_algorithms(clip_dir, frame_counts, algorithms, *, prior=None, regularizer=GaussianPrior()):
    """Estimate one lidar-to-vehicle matrix. Start from identity unless an experiment supplies a prior."""
    clip = Path(clip_dir)
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    indices = select_spin_indices(frame_counts, len(spins))
    if not set(algorithms) <= ALGORITHMS.keys():
        raise ValueError(f"Unknown algorithms: {algorithms}")
    dimensions = read_table(clip / "vehicle_dimensions").loc[clip.name]
    initial = np.eye(4) if prior is None else np.asarray(prior, dtype=float)
    if (initial.shape != (4, 4) or not np.isfinite(initial).all()
            or not np.allclose(initial[3], [0, 0, 0, 1])
            or not np.allclose(initial[:3, :3].T @ initial[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(initial[:3, :3]) < 0):
        raise ValueError("Expected a rigid 4x4 lidar-to-vehicle prior")
    if np.array_equal(initial, np.eye(4)) or (regularizer is not None and regularizer.weight == 0):
        regularizer = None
    trajectory = read_table(clip / "egomotion.offline" / "egomotion.offline")
    interpolate_poses = build_motion_model(trajectory)
    scans = {index: prepare_scan(spins.iloc[index], dimensions, initial, interpolate_poses)
             for index in indices}
    results = {}
    for algorithm in algorithms:
        solver = ALGORITHMS[algorithm]
        pose, support, status = solver(scans, indices, initial, regularizer=regularizer)
        if not isinstance(support, dict):
            support = dict(matches=support)
        results[algorithm] = dict(algorithm=algorithm, spin_indices=indices, lidar_to_vehicle=pose.tolist(),
                                  status=status, gaussian_prior=asdict(regularizer) if regularizer else None, **support)
    return results


def calibrate_lidar(clip_dir, frame_counts, *, prior=None, algorithm="icp", regularizer=GaussianPrior()):
    return calibrate_algorithms(clip_dir, frame_counts, [algorithm], prior=prior, regularizer=regularizer)[algorithm]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="icp")
    parser.add_argument("--frame-counts", required=True, help="Number of evenly sampled spins or all")
    parser.add_argument("--initial", type=Path, help="JSON keyed by lidar sensor name")
    add_prior_options(parser)
    args = parser.parse_args()
    try:
        initial = json.loads(args.initial.read_text())[LIDAR] if args.initial else None
        result = calibrate_lidar(args.clip_dir, args.frame_counts, prior=initial, algorithm=args.algorithm,
                                 regularizer=get_prior_settings(args))
    except (ValueError, KeyError, OSError, StopIteration) as error:
        parser.error(f"Cannot calibrate {args.clip_dir}: {error or 'missing clip data'}")
    payload = dict(clip=args.clip_dir.name, frame_counts=len(result["spin_indices"]), **result)
    destination = Path("output/pai_lidar/calibration.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(payload, indent=2, allow_nan=False)
    destination.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
