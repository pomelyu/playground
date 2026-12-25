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

from calibrate_pai_lidar import ALGORITHMS, LIDAR, calibrate_algorithms, read_table, select_spin_indices


def build_pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = translation
    return matrix


def perturb_pose(matrix, degrees, metres):
    rotation = Rotation.from_matrix(matrix[:3, :3]) * Rotation.from_rotvec(np.radians(degrees))
    return build_pose(rotation, matrix[:3, 3] + metres)


def measure_error(matrix, reference):
    """Signed ZYX angles of estimated rotation times inverse truth, and vehicle-frame offsets."""
    rotation = Rotation.from_matrix(matrix[:3, :3] @ reference[:3, :3].T)
    translation = matrix[:3, 3] - reference[:3, 3]
    return [np.degrees(rotation.magnitude()), np.linalg.norm(translation),
            *rotation.as_euler("ZYX", degrees=True), *translation]


def estimate_ground_priors(clip, selections):
    """Initialize only Z using the median nearby pavement height for each selection."""
    dimensions = read_table(clip / "vehicle_dimensions").loc[clip.name]
    spins = read_table(clip / LIDAR / "pointclouds").sort_values("spin_start_timestamp")
    heights = {}
    for index in sorted(set().union(*selections.values())):
        points = DracoPy.decode(spins.iloc[index].draco_encoded_pointcloud).points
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
    return priors


def parse_arguments(parser):
    parser.add_argument("--clip", "--clip-dir", "--pai-clip", type=Path, required=True)
    parser.add_argument("--counts", "--frame-counts", "--frame_counts", nargs="+",
                        default=["1", "10", "100", "all"])
    parser.add_argument("--algorithm", nargs="+", choices=sorted(ALGORITHMS), default=["icp", "hand-eye", "entropy"])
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
    args = parse_arguments(parser)
    if not all(np.isfinite(value) and value >= 0 for value in (args.rot_std, args.trans_std)):
        parser.error("Noise standard deviations must be finite and nonnegative")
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
    ground_priors = estimate_ground_priors(args.clip, selections)
    records = []
    experiments = {}
    jobs = []
    for name, fixed_prior in {"noisy": noisy, "identity": np.eye(4), "identity+estimate_ground": None}.items():
        priors = ground_priors if fixed_prior is None else dict.fromkeys(selections, fixed_prior)
        experiments[name] = dict(priors={count: pose.tolist() for count, pose in priors.items()}, results={})
        if fixed_prior is not None:
            (args.output / f"{name}.json").write_text(json.dumps({LIDAR: fixed_prior.tolist()}, indent=2))
            records.append([name, "baseline", 0, "initial", 0, *measure_error(fixed_prior, truth), None])
        for count, prior in priors.items():
            if fixed_prior is None:
                records.append([name, "baseline", count, "initial", 0, *measure_error(prior, truth), None])
            jobs.append((name, count, prior))

    def run_comparison(job):
        name, count, prior = job
        print(f"Calibrating {name} with {count} spins", flush=True)
        return calibrate_algorithms(args.clip, count, args.algorithm, prior=prior)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for (name, count, _), results in zip(jobs, executor.map(run_comparison, jobs)):
            experiments[name]["results"][count] = results
            for algorithm, result in results.items():
                errors = measure_error(np.asarray(result["lidar_to_vehicle"]), truth)
                records.append([name, algorithm, count, result["status"], result["matches"], *errors, result.get("shared_voxels")])
    report = pd.DataFrame(records, columns=["prior", "algorithm", "frames", "status", "matches",
                                            "rotation_deg", "translation_m", "yaw_deg", "pitch_deg",
                                            "roll_deg", "dx_m", "dy_m", "dz_m", "shared_voxels"])
    report.to_csv(args.output / "errors.csv", index=False)
    payload = dict(clip=args.clip.name, seed=args.seed, trans_std=args.trans_std, rot_std=args.rot_std,
                   truth=truth.tolist(), experiments=experiments)
    (args.output / "results.json").write_text(json.dumps(payload, indent=2))
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
