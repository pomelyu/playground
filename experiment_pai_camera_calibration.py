"""Compare raw and noisy camera priors against PAI offline camera extrinsics."""
import argparse
import json
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd

from calibration_prior import GaussianPrior
from build_lidar_report import build_report
from calibrate_pai import LIDAR, perturb_pose, read_table
from experiment_pai_lidar_calibration import (ERROR_COLUMNS, RANGE_EDGES, RMSE_COLUMNS,
                                               SPHERE_RADII, accumulate_range_moments, measure_error)
from calibrate_pai_camera import add_calibration_options, calibrate_camera_sets, get_settings, read_poses


def prepare_camera_evaluation(clip, truth):
    """Use all returns expressed in each reference camera frame, before any pose perturbation."""
    lidar = read_poses(clip, "sensor_extrinsics")[LIDAR]
    transforms = {name: np.linalg.inv(matrix) @ lidar for name, matrix in truth.items()}
    moments = {name: np.zeros((len(RANGE_EDGES) - 1, 4, 4)) for name in truth}
    spins = read_table(clip / LIDAR / "pointclouds")
    for encoded in spins.draco_encoded_pointcloud:
        points = DracoPy.decode(encoded).points.astype(float)
        for name, transform in transforms.items():
            camera_points = points @ transform[:3, :3].T + transform[:3, 3]
            accumulate_range_moments(camera_points, moments[name])
    return moments, len(spins)


def summarize_stages(report):
    rows = []
    for (prior, count), group in report.groupby(["prior", "frames"]):
        stages = [("edge", "edge_"), ("joint", "")] if count else [("initial", "")]
        for stage, prefix in stages:
            row = dict(prior=prior, frames=count, stage=stage,
                       rotation_deg=group[prefix + "rotation_deg"].mean(),
                       translation_cm=100 * group[prefix + "translation_m"].mean(),
                       joint_status=group.joint_status.iloc[0] if stage == "joint" else "n/a")
            for metric in RMSE_COLUMNS:
                row[metric.removesuffix("_m") + "_cm"] = 100 * np.sqrt((group[prefix + metric] ** 2).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def write_evaluation(clip, output, payload):
    if payload["clip"] != clip.name:
        raise ValueError("Saved experiment belongs to a different clip")
    truth = {name: np.asarray(matrix) for name, matrix in payload["truth"].items()}
    moments, total = prepare_camera_evaluation(clip, truth)
    records = []
    for label, experiment in payload["experiments"].items():
        estimates = {0: experiment["prior"]}
        results = {int(count): result for count, result in experiment["results"].items()}
        estimates.update({count: result["camera_to_vehicle"] for count, result in results.items()})
        for name, reference in truth.items():
            baseline = measure_error(np.asarray(estimates[0][name]), reference, moments[name])
            for count, matrices in estimates.items():
                errors = measure_error(np.asarray(matrices[name]), reference, moments[name])
                record = dict(clip=clip.name, prior=label, camera=name, frames=count,
                              status="estimated" if count else "initial")
                for metric, before, after in zip(ERROR_COLUMNS, baseline, errors, strict=True):
                    record[f"before_{metric}"] = before
                    record[metric] = after
                if count and "edge_camera_to_vehicle" in results[count]:
                    edge_pose = np.asarray(results[count]["edge_camera_to_vehicle"][name])
                    edge_errors = measure_error(edge_pose, reference, moments[name])
                    record.update({"edge_" + key: value for key, value in zip(ERROR_COLUMNS, edge_errors, strict=True)})
                    record["joint_status"] = results[count]["joint_status"]
                records.append(record)
    report = pd.DataFrame(records)
    if "joint_status" in report:
        if report.loc[report.frames > 0, "joint_status"].isna().any():
            raise ValueError("Incomplete edge estimates in saved calibration results")
        comparison = summarize_stages(report)
        comparison.to_csv(output / "comparison.csv", index=False)
    payload["evaluation"] = dict(sphere_radii_m=SPHERE_RADII, range_edges_m=RANGE_EDGES,
                                 range_weighting="uniform", spins=total,
                                 point_frame="offline_camera", field_of_view_filter=False,
                                 points_per_band={name: values[:, 3, 3].astype(int).tolist()
                                                  for name, values in moments.items()},
                                 metrics=records)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    report.to_csv(output / "errors.csv", index=False)
    (output / "results.json").write_text(serialized)
    print(build_report(output / "errors.csv"))
    print(report.groupby(["prior", "frames"])[RMSE_COLUMNS].agg(
        lambda values: np.sqrt(np.mean(values ** 2))).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", "--clip-dir", "--pai-clip", type=Path, required=True)
    parser.add_argument("--counts", "--frame-counts", "--frame_counts", type=int, nargs="+", default=[1, 10, 100])
    parser.add_argument("--rot_std", type=float, default=1.0, help="Per-axis rotation noise in degrees")
    parser.add_argument("--trans_std", type=float, default=.10, help="Per-axis position noise in metres")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output/pai_camera_all"))
    parser.add_argument("--report-only", action="store_true", dest="use_saved_results",
                        help="Re-evaluate existing results.json without running calibration")
    add_calibration_options(parser)
    parser.set_defaults(prior_rotation_deg=None, prior_translation_m=None)
    args = parser.parse_args()
    if args.use_saved_results:
        write_evaluation(args.clip, args.output, json.loads((args.output / "results.json").read_text()))
        return
    if not all(np.isfinite(value) and value >= 0 for value in (args.rot_std, args.trans_std)):
        parser.error("Noise standard deviations must be finite and nonnegative")
    offline = read_poses(args.clip, "sensor_extrinsics.offline")
    raw = read_poses(args.clip, "sensor_extrinsics")
    camera_names = [name for name in offline if name.startswith("camera_")]
    generator = np.random.default_rng(args.seed)
    # Keep seeded noise in dataset order.
    noisy = {name: perturb_pose(offline[name], generator.normal(0, args.rot_std, 3),
                                generator.normal(0, args.trans_std, 3)) for name in camera_names}
    priors = {label: {name: poses[name].tolist() for name in camera_names}
              for label, poses in (("raw", raw), ("noisy", noisy))}
    try:
        noisy_prior = GaussianPrior(
            max(args.rot_std, 1e-6) if args.prior_rotation_deg is None else args.prior_rotation_deg,
            max(args.trans_std, 1e-6) if args.prior_translation_m is None else args.prior_translation_m,
            args.prior_weight)
        if args.prior_rotation_deg is None:
            args.prior_rotation_deg = GaussianPrior().rotation_deg
        if args.prior_translation_m is None:
            args.prior_translation_m = GaussianPrior().translation_m
        results = calibrate_camera_sets(args.clip, args.counts, priors, get_settings(args), noisy_prior=noisy_prior)
    except (ValueError, KeyError, RuntimeError, OSError, StopIteration) as error:
        parser.error(f"Cannot run experiment: {error or 'missing clip data'}")
    args.output.mkdir(parents=True, exist_ok=True)
    experiments = {}
    for label, poses in priors.items():
        (args.output / f"{label}.json").write_text(json.dumps(poses, indent=2))
        experiments[label] = dict(prior=poses, results=results[label])
    payload = dict(clip=args.clip.name, seed=args.seed, rot_std=args.rot_std, trans_std=args.trans_std,
                   truth={name: offline[name].tolist() for name in camera_names}, experiments=experiments)
    write_evaluation(args.clip, args.output, payload)


if __name__ == "__main__":
    main()
