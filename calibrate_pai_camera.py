"""Refine PAI camera-to-vehicle poses with the raw lidar pose held fixed."""
import argparse
from dataclasses import asdict, dataclass
from itertools import combinations, pairwise
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from calibration_prior import GaussianPrior
from calibrate_pai import (LIDAR, build_motion_model, build_pose, extract_scan,
                           fit_camera, perturb_pose, read_frames, read_table, transform_returns)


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


@dataclass(frozen=True)
class CalibrationSettings:
    prior_rotation_deg: float = .3
    prior_translation_m: float = .05
    prior_weight: float = 1.
    edge_rotation_penalty: float = .001
    edge_translation_penalty: float = .005
    edge_coarse_px: float = 10.
    edge_medium_px: float = 4.
    edge_fine_px: float = 1.8
    edge_max_iterations: int = 35
    edge_search_limit: float = 3.
    cross_view_weight: float = 1.0
    temporal_weight: float = 1.0
    anchor_rotation_deg: float = 0.3
    anchor_translation_m: float = 0.04
    angular_scale_deg: float = 0.12
    max_angle_error_deg: float = 2.0
    feature_limit: int = 2000
    match_ratio: float = 0.78
    min_matches: int = 8
    max_matches: int = 80
    min_baseline_m: float = .01
    joint_search_limit: float = 3.
    max_iterations: int = 30

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value < 0 or (value == 0 and not key.endswith("_weight")):
                raise ValueError(f"Invalid {key}")
        if not self.angular_scale_deg <= self.max_angle_error_deg <= 90:
            raise ValueError("Require angular scale <= max angle error <= 90 degrees")
        if self.match_ratio >= 1 or not 8 <= self.min_matches <= self.max_matches:
            raise ValueError("Require match ratio < 1 and 8 <= min matches <= max matches")


def add_calibration_options(parser):
    for key, value in asdict(CalibrationSettings()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value,
                            help=f"Calibration {key.replace('_', ' ')} (default {value})")


def get_settings(args):
    return CalibrationSettings(**{key: getattr(args, key) for key in asdict(CalibrationSettings())})


def extract_features(gray, mask, model, detector):
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    if descriptors is None:
        return np.empty((0, 3)), None
    pixels = np.array([point.pt for point in keypoints])
    radial = pixels - model["principal_point"]
    radius = np.linalg.norm(radial, axis=1)
    angle = np.polynomial.polynomial.polyval(radius, model["pixeldist_to_angle_poly"])
    scale = np.sin(angle) / np.maximum(radius, 1e-12)
    rays = np.column_stack((radial * scale[:, None], np.cos(angle)))
    return rays, descriptors


def match_features(first, second, settings):
    """Reject ambiguous descriptors and inconsistent two-view geometry."""
    first_rays, first_descriptors = first
    second_rays, second_descriptors = second
    if min(len(first_rays), len(second_rays)) < settings.min_matches:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def find_neighbors(source, target):
        return {best.queryIdx: best for best, other in matcher.knnMatch(source, target, k=2)
                if best.distance < settings.match_ratio * other.distance}

    forward = find_neighbors(first_descriptors, second_descriptors)
    backward = find_neighbors(second_descriptors, first_descriptors)
    matches = [match for match in forward.values() if match.trainIdx in backward
               and backward[match.trainIdx].trainIdx == match.queryIdx]
    if len(matches) < settings.min_matches:
        return None
    matches.sort(key=lambda match: match.distance)
    left = first_rays[[match.queryIdx for match in matches]]
    right = second_rays[[match.trainIdx for match in matches]]
    _, inliers = cv2.findFundamentalMat(left[:, :2] / left[:, 2:], right[:, :2] / right[:, 2:],
                                        cv2.FM_RANSAC, np.radians(settings.angular_scale_deg), .995)
    if inliers is None or inliers.sum() < settings.min_matches:
        return None
    indices = np.flatnonzero(inliers)[:settings.max_matches]
    return left[indices], right[indices]


def collect_constraints(names, indices, features, timestamps, interpolate_poses, settings, cache):
    """Map the second vehicle frame into the first at the actual exposure timestamps."""
    pairs = []
    if settings.cross_view_weight:
        pairs.extend(("cross_view", (left, index), (right, index))
                     for index in indices for left, right in combinations(names, 2))
    if settings.temporal_weight:
        pairs.extend(("temporal", (name, start), (name, end))
                     for name in names for start, end in pairwise(indices))
    constraints = []
    for kind, first, second in pairs:
        key = (first, second)
        if key not in cache:
            cache[key] = match_features(features[first], features[second], settings)
        if cache[key] is None:
            continue
        first_rotation, first_position = interpolate_poses(timestamps[first])
        second_rotation, second_position = interpolate_poses(timestamps[second])
        motion = build_pose(first_rotation.inv() * second_rotation,
                            first_rotation.inv().apply(second_position - first_position))
        constraints.append((kind, first[0], second[0], motion, *cache[key]))
    return constraints


def compute_epipolar_errors(first_pose, second_pose, first_rays, second_rays):
    """Signed sine of the angle from the second ray to the first epipolar plane."""
    baseline = second_pose[:3, 3] - first_pose[:3, 3]
    normals = np.cross(first_rays @ first_pose[:3, :3].T, baseline)
    lengths = np.linalg.norm(normals, axis=1)
    projections = np.einsum("ij,ij->i", normals, second_rays @ second_pose[:3, :3].T)
    return projections / np.maximum(lengths, 1e-10)


def refine_rig(result, constraints, settings, *, initial, regularizer):
    anchors = {name: np.asarray(matrix) for name, matrix in result["camera_to_vehicle"].items()}
    names = list(anchors)
    counts = {kind: dict(pairs=0, matches=0) for kind in ("cross_view", "temporal")}
    accepted = []
    for kind, first, second, motion, left, right in constraints:
        second_pose = motion @ anchors[second]
        if np.linalg.norm(second_pose[:3, 3] - anchors[first][:3, 3]) < settings.min_baseline_m:
            continue
        errors = compute_epipolar_errors(anchors[first], second_pose, left, right)
        is_valid = np.abs(errors) < np.sin(np.radians(settings.max_angle_error_deg))
        if is_valid.sum() < settings.min_matches:
            continue
        counts[kind]["pairs"] += 1
        counts[kind]["matches"] += int(is_valid.sum())
        accepted.append((kind, first, second, motion, left[is_valid], right[is_valid]))
    result["constraints"] = counts
    result["settings"] = asdict(settings)
    result["settings"].update(prior_rotation_deg=regularizer.rotation_deg,
                              prior_translation_m=regularizer.translation_m, prior_weight=regularizer.weight)
    result["gaussian_prior"] = asdict(regularizer) if regularizer.weight else None
    result["prior_camera_to_vehicle"] = {name: pose.tolist() for name, pose in initial.items()}
    prior_names = [name for name in names if regularizer.weight and not np.array_equal(initial[name], np.eye(4))]
    result["edge_camera_to_vehicle"] = result["camera_to_vehicle"]
    if not accepted:
        result["joint_status"] = "edge_only"
        return

    def build_candidates(offsets):
        return {name: perturb_pose(anchors[name], offset[:3] * settings.anchor_rotation_deg,
                                   offset[3:] * settings.anchor_translation_m)
                for name, offset in zip(names, offsets.reshape(-1, 6))}

    def compute_residuals(offsets):
        poses = build_candidates(offsets)
        residuals = [offsets]
        residuals.extend(regularizer.compute_residuals(poses[name], initial[name]) for name in prior_names)
        for kind, first, second, motion, left, right in accepted:
            errors = compute_epipolar_errors(poses[first], motion @ poses[second], left, right)
            scaled = errors / np.radians(settings.angular_scale_deg)
            # Cauchy loss on matches only. Keep the edge-fit anchors quadratic.
            weight = settings.cross_view_weight if kind == "cross_view" else settings.temporal_weight
            residuals.append(np.sign(scaled) * np.sqrt(weight * np.log1p(scaled ** 2)))
        return np.concatenate(residuals)

    size = 6 * len(names)
    prior_end = size + 6 * len(prior_names)
    pattern = lil_matrix((prior_end + sum(len(pair[4]) for pair in accepted), size), dtype=int)
    pattern.setdiag(1)
    for index, name in enumerate(prior_names):
        start = size + index * 6
        column = names.index(name) * 6
        pattern[start:start + 6, column:column + 6] = 1
    start = prior_end
    for _, first, second, _, left, _ in accepted:
        for name in (first, second):
            column = names.index(name) * 6
            pattern[start:start + len(left), column:column + 6] = 1
        start += len(left)
    solution = least_squares(compute_residuals, np.zeros(size), jac_sparsity=pattern.tocsr(),
                             max_nfev=settings.max_iterations, bounds=(-settings.joint_search_limit, settings.joint_search_limit))
    result["joint_status"] = "converged" if solution.success else "iteration_limit"
    result["camera_to_vehicle"] = {name: pose.tolist() for name, pose in build_candidates(solution.x).items()}


def calibrate_camera_sets(clip_dir, counts, priors, settings=CalibrationSettings(), *, noisy_prior=None):
    """Reuse motion-compensated returns and distance maps across priors and joint fits."""
    clip = Path(clip_dir)
    raw = read_poses(clip, "sensor_extrinsics")
    lidar = raw[LIDAR]
    intrinsics = read_table(clip / "camera_intrinsics.offline").loc[clip.name]
    names = intrinsics.index.tolist()
    default_prior = GaussianPrior(settings.prior_rotation_deg, settings.prior_translation_m, settings.prior_weight)
    regularizers = {label: noisy_prior if label == "noisy" and noisy_prior else default_prior for label in priors}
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
    features, timestamps, cache = {}, {}, {}
    detector = cv2.SIFT_create(nfeatures=settings.feature_limit)
    for name in names:
        row = intrinsics.loc[name]
        model = json.loads(row.model_parameters)
        mask = cv2.imdecode(np.frombuffer(row.ego_mask_image_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        feature_mask = (mask == 0).astype(np.uint8) * 255

        def save_features(index, gray):
            if settings.cross_view_weight or settings.temporal_weight:
                features[name, index] = extract_features(gray, feature_mask, model, detector)

        frames = read_frames(clip / name, scans, mask, on_frame=save_features)
        timestamps.update({(name, index): frame[0] for index, frame in frames.items()})
        samples = {index: (transform_returns(scans[index], lidar, frames[index][0], interpolate_poses),
                           frames[index][2]) for index in indices}
        for count, selected in selections.items():
            observations = [samples[index] for index in selected]
            for label, poses in initial.items():
                result = results[label][count]
                regularizer = regularizers[label]
                # The edge objective is a mean score. Convert the Gaussian to
                # offset units (1 degree, 5 cm) for 1000 effective edge samples.
                rotation_penalty = settings.edge_rotation_penalty
                translation_penalty = settings.edge_translation_penalty
                if not np.array_equal(poses[name], np.eye(4)):
                    rotation_penalty += .5 * regularizer.weight / (1000 * regularizer.rotation_deg**2)
                    translation_penalty += .5 * regularizer.weight * (.05 / regularizer.translation_m)**2 / 1000
                pose = fit_camera(
                    observations, poses[name], model,
                    rotation_penalty=rotation_penalty,
                    translation_penalty=translation_penalty,
                    widths=(settings.edge_coarse_px, settings.edge_medium_px, settings.edge_fine_px),
                    max_iterations=settings.edge_max_iterations, search_limit=settings.edge_search_limit,
                )
                result["camera_to_vehicle"][name] = pose.tolist()
                result["frame_indices"][name] = [frames[index][1] for index in selected]
                result["timestamps_us"][name] = [frames[index][0] for index in selected]
        del frames, samples, observations
    for count, selected in selections.items():
        constraints = collect_constraints(names, selected, features, timestamps, interpolate_poses, settings, cache)
        for label in initial:
            refine_rig(results[label][count], constraints, settings, initial=initial[label],
                       regularizer=regularizers[label])
    return results


def calibrate_camera(clip_dir, frame_counts, *, prior=None, settings=CalibrationSettings()):
    """Use raw camera poses unless supplied a camera-name to 4x4 matrix mapping."""
    return calibrate_camera_sets(clip_dir, [frame_counts], {"initial": prior}, settings)["initial"][frame_counts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-dir", "--clip", type=Path, required=True)
    parser.add_argument("--frame-counts", "--frame_counts", type=int, required=True)
    parser.add_argument("--initial", type=Path, help="JSON mapping camera names to camera-to-vehicle matrices")
    parser.add_argument("--output", type=Path, default=Path("output/pai_camera/calibration.json"))
    add_calibration_options(parser)
    args = parser.parse_args()
    try:
        prior = json.loads(args.initial.read_text()) if args.initial else None
        result = calibrate_camera(args.clip_dir, args.frame_counts, prior=prior, settings=get_settings(args))
    except (KeyError, ValueError, OSError, StopIteration, RuntimeError) as error:
        parser.error(f"Cannot calibrate cameras: {error or 'missing clip data'}")
    payload = dict(clip=args.clip_dir.name, frame_counts=args.frame_counts, **result)
    output = json.dumps(payload, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
