"""Alternate joint camera fitting and LiDAR ICP plus image alignment on PAI clips."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from calibrate_pai import LIDAR, build_motion_model, extract_scan, measure_error, read_frames, read_table
from calibrate_pai_camera import (CalibrationSettings, collect_constraints, compute_epipolar_errors,
                                  extract_features, read_poses)
from calibrate_pai_lidar import (EFFECTIVE_SAMPLES, linearize_icp, prepare_scan, select_pairs,
                                 update_pose, rotate_vectors)
from calibration_prior import GaussianPrior
from experiment_pai_fixed_camera_lidar import prepare_returns, score_edges, select_edges
from experiment_pai_camera_calibration import prepare_camera_evaluation
from experiment_pai_lidar_calibration import ERROR_COLUMNS, measure_error as score_pose, prepare_evaluation

SCALES = np.array([np.pi/180]*3 + [.05]*3)


def prepare_images(clip, scans, initial, interpolate, settings, limit):
    intrinsics = read_table(clip / 'camera_intrinsics.offline').loc[clip.name]
    names = intrinsics.index.tolist()
    features, timestamps, views = {}, {}, []
    detector = cv2.SIFT_create(nfeatures=settings.feature_limit)
    generator = np.random.default_rng(42)
    returns = {index: prepare_returns(scan, interpolate) for index, scan in scans.items()}
    for name, row in intrinsics.iterrows():
        model = json.loads(row.model_parameters)
        mask = cv2.imdecode(np.frombuffer(row.ego_mask_image_png, np.uint8), 0)
        feature_mask = (mask == 0).astype(np.uint8)*255

        def save_features(index, gray):
            features[name, index] = extract_features(gray, feature_mask, model, detector)

        frames = read_frames(clip/name, scans, mask, on_frame=save_features)
        samples, maps = [], []
        camera = initial[name]
        for index, (time, _, distances) in frames.items():
            timestamps[name, index] = time
            points, motion, translation = select_edges(returns[index], time, interpolate, camera, model,
                                                        initial[LIDAR], limit, generator)
            # Undo the fixed camera transform. Both sensor poses will change.
            samples.append((points, camera[:3, :3] @ motion,
                            translation @ camera[:3, :3].T + camera[:3, 3]))
            maps.append(np.minimum(distances*8, 255).round().astype(np.uint8))
        points, motion, translation = map(np.concatenate, zip(*samples))
        frame_ids = np.repeat(np.arange(len(maps)), [len(sample[0]) for sample in samples])
        if not len(points):
            raise ValueError(f"No visible edges for {name}")
        views.append((points, motion, translation, model, np.stack(maps), frame_ids))
    constraints = collect_constraints(names, list(scans), features, timestamps, interpolate, settings, {})
    return names, views, constraints


def prepare_pairs(constraints, names, initial, settings):
    groups = []
    support = np.zeros(len(names))
    counts = dict(cross_view=0, temporal=0)
    for kind, first, second, motion, left, right in constraints:
        target = motion @ initial[second]
        if np.linalg.norm(target[:3, 3]-initial[first][:3, 3]) < settings.min_baseline_m:
            continue
        errors = compute_epipolar_errors(initial[first], target, left, right)
        valid = np.flatnonzero(abs(errors) < np.sin(np.radians(settings.max_angle_error_deg)))
        if len(valid) < settings.min_matches:
            continue
        source_index, target_index = names.index(first), names.index(second)
        support[source_index] += len(valid)
        support[target_index] += len(valid)
        counts[kind] += len(valid)
        groups.append((np.full(len(valid), source_index), np.full(len(valid), target_index),
                       np.repeat(motion[None], len(valid), axis=0), left[valid], right[valid]))
    if not groups:
        raise ValueError("No usable epipolar matches")
    # Saturate confidence so highly textured views cannot dominate the edge term.
    confidence = .2 + .8 * support/(support+200)
    return tuple(map(np.concatenate, zip(*groups))), confidence, counts


def add_epipolar_cost(poses, pairs, gradient, scale):
    first, second, motion, left, right = pairs
    rotation = motion[:, :3, :3]
    source = rotate_vectors(poses[first, :3, :3], left)
    target = rotate_vectors(rotation, rotate_vectors(poses[second, :3, :3], right))
    baseline = rotate_vectors(rotation, poses[second, :3, 3]) + motion[:, :3, 3] - poses[first, :3, 3]
    normals = np.cross(source, baseline)
    lengths = np.maximum(np.linalg.norm(normals, axis=1), 1e-10)
    normals /= lengths[:, None]
    error = (normals * target).sum(axis=1)
    # Cauchy loss. Accumulate both endpoints, including same-camera temporal matches.
    weight = (error / (scale**2 + error**2))[:, None]
    normal_gradient = (target - normals * error[:, None]) * weight / lengths[:, None]
    shift = np.cross(normal_gradient, source)
    first_angle = np.cross(source, np.cross(baseline, normal_gradient))
    second_angle = np.cross(target, normals * weight)
    inverse = rotation.transpose(0, 2, 1)
    np.add.at(gradient, first, np.column_stack((first_angle, -shift)))
    np.add.at(gradient, second, np.column_stack((rotate_vectors(inverse, second_angle),
                                                rotate_vectors(inverse, shift))))
    return .5*np.log1p((error/scale)**2).sum()


def compute_image_cost(poses, lidar, views, weights, width, is_camera):
    gradient = np.zeros((len(poses) if is_camera else 1, 6))
    cost = 0.
    for index, (points, motion, translation, model, maps, frame_ids) in enumerate(views):
        camera = poses[index]
        rotated = points @ lidar[:3, :3].T
        relative = rotate_vectors(motion, rotated + lidar[:3, 3]) + translation - camera[:3, 3]
        rays = relative @ camera[:3, :3]
        score, derivative = score_edges(rays, model, maps, frame_ids, width)
        cost += weights[index] * score
        vehicle_gradient = weights[index] * derivative @ camera[:3, :3].T
        if is_camera:
            gradient[index, :3] = -np.cross(relative, vehicle_gradient).sum(axis=0)
            gradient[index, 3:] = -vehicle_gradient.sum(axis=0)
        else:
            local = rotate_vectors(motion.transpose(0, 2, 1), vehicle_gradient)
            gradient[0, :3] += np.cross(rotated, local).sum(axis=0)
            gradient[0, 3:] += local.sum(axis=0)
    return cost, gradient


def convert_gradient(rotation, gradient):
    """Apply the transposed SO(3) left Jacobian to a local rotation gradient."""
    angle = np.linalg.norm(rotation)
    if angle < 1e-7:
        return gradient
    cross = np.cross(rotation, gradient)
    return (gradient - (1-np.cos(angle))/angle**2*cross
            + (angle-np.sin(angle))/angle**3*np.cross(rotation, cross))


def optimize_block(start, references, prior, data_cost, icp=None):
    def evaluate(flat):
        offsets = flat.reshape(-1, 6)*SCALES
        poses = np.array([update_pose(pose, delta) for pose, delta in zip(start, offsets)])
        cost, gradient = data_cost(poses)
        for index, pose in enumerate(poses):
            deviation = prior.compute_offset(pose, references[index])
            penalty_gradient = prior.get_precision()*deviation
            cost += .5 * penalty_gradient @ deviation
            gradient[index] += penalty_gradient
            gradient[index, :3] = convert_gradient(offsets[index, :3], gradient[index, :3])
        if icp is not None:
            information, slope = icp
            delta = offsets[0]
            cost += delta @ (slope + .5*information @ delta)
            gradient[0] += slope + information @ delta
        return cost, (gradient*SCALES).ravel()

    zero = np.zeros(6*len(start))
    solution = minimize(evaluate, zero, jac=True, method='L-BFGS-B', bounds=[(-1, 1)]*len(zero),
                        options=dict(maxiter=35, maxls=35, ftol=1e-8))
    if not np.isfinite(solution.fun) or solution.fun > evaluate(zero)[0]:
        raise ValueError("Block optimization did not produce a finite descent step")
    poses = np.array([update_pose(pose, delta) for pose, delta in zip(start, solution.x.reshape(-1, 6)*SCALES)])
    return poses, str(solution.message)


def run_experiment(clip, args):
    saved = json.loads((args.baseline/clip.name/'results.json').read_text())
    trial = saved['experiments']['noisy']
    baseline = trial['results'][str(args.frames)]['icp']
    if saved['clip'] != clip.name or baseline['status'] != 'fitted':
        raise ValueError("Expected a fitted multi-spin ICP baseline for this clip")
    indices = baseline['spin_indices']
    original = np.asarray(trial['priors'][str(args.frames)])
    lidar_prior = GaussianPrior(**baseline['gaussian_prior'])
    camera_prior = GaussianPrior()
    settings = CalibrationSettings()
    lidar = np.array(baseline['lidar_to_vehicle'])
    initial = read_poses(clip, 'sensor_extrinsics')
    initial[LIDAR] = lidar
    spins = read_table(clip/LIDAR/'pointclouds').sort_values('spin_start_timestamp')
    dimensions = read_table(clip/'vehicle_dimensions').loc[clip.name]
    interpolate = build_motion_model(read_table(clip/'egomotion.offline'/'egomotion.offline'))
    scans = {index: prepare_scan(spins.iloc[index], dimensions, original, interpolate) for index in indices}
    spin_pairs = select_pairs(indices, scans)
    edges = {index: extract_scan(spins.iloc[index]) for index in indices}
    names, views, constraints = prepare_images(clip, edges, initial, interpolate, settings, args.max_points)
    pairs, confidence, counts = prepare_pairs(constraints, names, initial, settings)
    weights = args.edge_weight*confidence
    cameras = np.stack([initial[name] for name in names])
    references = cameras.copy()
    history = [dict(iteration=0, poses={name: initial[name].tolist() for name in [*names, LIDAR]})]
    for iteration in range(1, args.iterations+1):
        width = 4. if iteration == 1 else 1.8
        previous = np.concatenate((cameras, lidar[None]))

        def camera_cost(candidates):
            value, gradient = compute_image_cost(candidates, lidar, views, weights, width, True)
            value += add_epipolar_cost(candidates, pairs, gradient, np.radians(settings.angular_scale_deg))
            return value, gradient

        cameras, camera_status = optimize_block(cameras, references, camera_prior, camera_cost)
        information, slope, matches = linearize_icp(scans, spin_pairs, lidar, .5)
        if matches < 100:
            raise ValueError("Insufficient ICP overlap")
        # Freeze correspondences for one local solve, then relinearize next cycle.
        scale = args.icp_weight / (.05**2 * max(1., matches/EFFECTIVE_SAMPLES))

        def lidar_cost(candidate):
            return compute_image_cost(cameras, candidate[0], views, weights, width, False)

        updated, lidar_status = optimize_block(lidar[None], original[None], lidar_prior, lidar_cost,
                                               (information*scale, slope*scale))
        lidar = updated[0]
        current = np.concatenate((cameras, lidar[None]))
        changes = np.array([measure_error(new, old) for new, old in zip(current, previous)])
        angle, distance = changes.max(axis=0)
        history.append(dict(iteration=iteration, poses={name: matrix.tolist() for name, matrix in
                            zip([*names, LIDAR], current)}, icp_matches=matches, camera_status=camera_status,
                            lidar_status=lidar_status, max_step_deg=angle, max_step_m=distance))
        print(clip.name, iteration, angle, distance, camera_status, lidar_status, flush=True)
        if iteration > 1 and angle < .005 and distance < .0005:
            break
    directory = args.output/clip.name
    directory.mkdir(exist_ok=True, parents=True)
    payload = dict(clip=clip.name, frames=args.frames, spin_indices=indices, initial_lidar=original.tolist(),
                   confidence=dict(zip(names, confidence)), matches=counts, history=history,
                   edge_weight=args.edge_weight, icp_weight=args.icp_weight, max_points=args.max_points,
                   converged=bool(iteration > 1 and angle < .005 and distance < .0005))
    (directory/'results.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


def evaluate_history(clip, payload):
    truth = read_poses(clip, 'sensor_extrinsics.offline')
    camera_truth = {name: pose for name, pose in truth.items() if name.startswith('camera_')}
    moments, _ = prepare_camera_evaluation(clip, camera_truth)
    _, moments[LIDAR] = prepare_evaluation(clip, {})
    records = []
    for step in payload['history']:
        for name, matrix in step['poses'].items():
            errors = score_pose(np.asarray(matrix), truth[name], moments[name])
            records.append([clip.name, step['iteration'], name, *errors])
    return pd.DataFrame(records, columns=['clip','iteration','sensor',*ERROR_COLUMNS])


def summarize_runs(output):
    tables, states = [], []
    for path in sorted(output.glob('*/results.json')):
        payload = json.loads(path.read_text())
        table = pd.read_csv(path.with_name('errors.csv'))
        table['group'] = np.where(table.sensor == LIDAR, 'LiDAR', 'Camera')
        table['frames'] = payload['frames']
        tables.append(table)
        last = payload['history'][-1]
        states.append(dict(clip=payload['clip'], rounds=last['iteration'], converged=payload['converged'],
                           max_deg=last['max_step_deg'], max_cm=100*last['max_step_m']))
    report = pd.concat(tables, ignore_index=True)
    if report.frames.nunique() != 1:
        raise ValueError('Use separate output directories for different frame counts')
    report.to_csv(output/'all_errors.csv', index=False)
    summary = []
    for label, group in [('all', report), *report.groupby('clip')]:
        for sensor, subset in group.groupby('group'):
            for stage, rows in [('initial', subset[subset.iteration == 0]),
                                ('one pass', subset[subset.iteration == 1]),
                                ('alternating', subset[subset.iteration == subset.groupby('clip').iteration.transform('max')])]:
                row = dict(clip=label, sensor=sensor, stage=stage, rotation_deg=rows.rotation_deg.mean(),
                           translation_cm=100*rows.translation_m.mean())
                for metric in ERROR_COLUMNS[:4]:
                    row[metric.removesuffix('_m')+'_cm'] = 100*np.sqrt(np.mean(rows[metric]**2))
                summary.append(row)
    comparison = pd.DataFrame(summary)
    comparison.to_csv(output/'comparison.csv', index=False)
    print(comparison.to_string(index=False))
    comparison.columns = ['片段', '感測器', '階段', '旋轉 °', '平移 cm', '10 m', '30 m', '60 m', '分層 RMSE']
    comparison['片段'] = comparison['片段'].str[:6]
    comparison['階段'] = comparison['階段'].replace({'initial':'起點', 'one pass':'第一輪', 'alternating':'最後一輪'})
    status = pd.DataFrame(states)
    status.columns = ['片段','輪數','更新量達標','最大旋轉更新 °','最大平移更新 cm']
    def render_table(data):
        return data.to_html(index=False, border=0, float_format=lambda value: f'{value:.4f}')
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>交替外參校正</title>
    <style>body{{margin:3% auto;max-width:1130px;padding:18px;color:#143247;font:15px system-ui}}
    table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
    td,th{{text-align:right;padding:9px;border-bottom:1px solid #d6e4e9}}th{{background:#16384c;color:white}}
    tr:nth-child(3n){{background:#def5ee}}section{{overflow:auto}}a{{color:#067465}}</style>
    <h1>相機與 LiDAR 交替校正</h1><p>{len(states)} 個片段，每段 {int(report.frames.iloc[0])} 幀。起點為 Raw 相機與 ICP 校正後的 LiDAR。
    每輪先固定 LiDAR 調整相機，再固定相機調整 LiDAR。</p>
    <p>旋轉與平移取平均。球面和 3–65 m 分層 RMSE 以公分顯示，先平均均方誤差再開根號。包含未達停止條件的最後估計。</p>
    <section>{render_table(comparison.iloc[:6])}</section><h2>停止條件</h2>
    <p>所有感測器的旋轉更新小於 0.005° 且平移更新小於 0.05 cm。</p>
    <section>{render_table(status)}</section><h2>逐片段比較</h2><section>{render_table(comparison.iloc[6:])}</section>
    <p><a href="comparison.csv">比較表 CSV</a>　<a href="all_errors.csv">每輪各感測器誤差 CSV</a></p></html>"""
    (output/'all_errors.html').write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--clip', type=Path)
    mode.add_argument('--summarize', action='store_true', dest='is_summary')
    parser.add_argument('--baseline', type=Path, default=Path('output/gaussian/lidar'))
    parser.add_argument('--output', type=Path, default=Path('output/alternating'))
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--max-points', type=int, default=400)
    parser.add_argument('--edge-weight', type=float, default=300.)
    parser.add_argument('--icp-weight', type=float, default=1.)
    args = parser.parse_args()
    if args.is_summary:
        summarize_runs(args.output)
        return
    if min(args.iterations, args.max_points) <= 0 or min(args.edge_weight, args.icp_weight) < 0:
        parser.error('Use positive counts and nonnegative weights')
    cv2.setNumThreads(1)
    payload = run_experiment(args.clip, args)
    evaluate_history(args.clip, payload).to_csv(args.output/args.clip.name/'errors.csv', index=False)


if __name__ == '__main__':
    main()
