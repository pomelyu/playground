"""Compare noisy, identity and ground-height lidar priors against offline PAI extrinsics."""
import argparse
import json
import sys
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from calibrate_pai_lidar import LIDAR, calibrate_lidar, read_table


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
                        type=int, default=[1, 10, 100])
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
    records = []
    experiments = {}
    for name, prior in {"noisy": noisy, "identity": np.eye(4)}.items():
        print(f"Calibrating with {name} prior", flush=True)
        try:
            results = {count: calibrate_lidar(args.clip, count, prior=prior)
                       for count in dict.fromkeys(args.counts)}
        except ValueError as error:
            parser.error(str(error))
        (args.output / f"{name}.json").write_text(json.dumps({LIDAR: prior.tolist()}, indent=2))
        experiments[name] = dict(prior=prior.tolist(), results=results)
        records.append([name, 0, "initial", 0, *measure_error(prior, truth)])
        for count, result in results.items():
            errors = measure_error(np.asarray(result["lidar_to_vehicle"]), truth)
            records.append([name, count, result["status"], result["matches"], *errors])
    name = "identity+estimate_ground"
    print(f"Calibrating with {name} prior", flush=True)
    selections = {count: result["spin_indices"]
                  for count, result in experiments["identity"]["results"].items()}
    ground_priors = estimate_ground_priors(args.clip, selections)
    results = {}
    for count, prior in ground_priors.items():
        records.append([name, count, "initial", 0, *measure_error(prior, truth)])
        result = calibrate_lidar(args.clip, count, prior=prior)
        results[count] = result
        errors = measure_error(np.asarray(result["lidar_to_vehicle"]), truth)
        records.append([name, count, result["status"], result["matches"], *errors])
    experiments[name] = dict(priors={count: pose.tolist() for count, pose in ground_priors.items()},
                             results=results)
    report = pd.DataFrame(records, columns=["prior", "frames", "status", "matches",
                                            "rotation_deg", "translation_m", "yaw_deg", "pitch_deg",
                                            "roll_deg", "dx_m", "dy_m", "dz_m"])
    report.to_csv(args.output / "errors.csv", index=False)
    payload = dict(clip=args.clip.name, seed=args.seed, trans_std=args.trans_std, rot_std=args.rot_std,
                   truth=truth.tolist(), experiments=experiments)
    (args.output / "results.json").write_text(json.dumps(payload, indent=2))
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
