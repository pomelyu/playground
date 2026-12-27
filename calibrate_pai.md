# PAI calibration

Run the combined LiDAR and camera calibration from the project root.

```sh
uv run --with DracoPy --with opencv-python-headless calibrate_pai.py --counts 1 5 10
```

Use `--clip data/pai/<clip-id>` to choose a clip. One sample uses the middle
LiDAR spin. Larger selections span the clip evenly, including both endpoints.

The script generates `noisy.json` from `sensor_extrinsics.offline` using seed
42 and per-axis Gaussian noise with standard deviations of 0.5 degrees and
0.05 metres. Pass `--initial output/pai_calibration/noisy.json` to reuse poses.

For each selection the script fits LiDAR roll, pitch and height using nearby
road points, then aligns projected LiDAR edges with camera edges using offline
egomotion and F-theta intrinsics. It aligns the whole rig to the initial poses.
This final step can change the LiDAR pose. Road slope and biased initial poses
can affect the results.

The default output directory is `output/pai_calibration`. Use `--output` to
change it. The script saves sensor-to-vehicle matrices and sample indices in
`results.json` and errors in degrees and metres in `errors.csv`.

## Camera calibration with fixed LiDAR

Set `clip` to a local clip directory. Both commands use the helpers in
`calibrate_pai.py` and skip LiDAR fitting and rig alignment.

```sh
clip=data/pai/000525f6-3999-4812-9924-8adff40ca514
.venv/bin/python calibrate_pai_camera.py --clip-dir "$clip" --frame-counts 10
.venv/bin/python experiment_pai_camera_calibration.py --clip "$clip" --counts 1 10 100
```

Both commands calibrate every camera in the clip and read the fixed LiDAR pose from `sensor_extrinsics`
and use offline camera intrinsics and egomotion. The calibration command defaults
to raw camera poses. Pass `--initial output/pai_camera_all/noisy.json`
to supply camera poses. Any LiDAR entry in that file is ignored. The output
file defaults to `output/pai_camera/calibration.json`.

The experiment compares raw camera poses and noisy offline poses with
`sensor_extrinsics.offline` as the camera reference. Defaults are seed 42,
`--rot_std 1` degree and `--trans_std 0.1` metre per axis. Each frame count
starts independently from the same priors. This local optimizer searches up
to 3 degrees and 15 cm per axis from each starting pose.

The experiment writes `raw.json`, `noisy.json`, `results.json` and `errors.csv`
to `output/pai_camera_all`. Zero frames denotes the initial pose.
Rotation error is the relative rotation angle. Signed yaw, pitch and roll use
ZYX decomposition of the estimated rotation times the inverse reference rotation.
Position errors are measured in vehicle coordinates.

### Camera error report

Each camera experiment creates a self-contained `errors.html` next to
`errors.csv`. To score saved estimates again without recalibrating, run

```sh
.venv/bin/python experiment_pai_camera_calibration.py --clip "$clip" --report-only
```

Use the same `--output` directory as the original experiment. This refreshes
the CSV, HTML and evaluation section of `results.json`. To rebuild only the
HTML from an evaluated CSV, use
`python build_lidar_report.py output/pai_camera_all/errors.csv`.

The sphere metrics measure displacement RMSE over uniformly distributed
directions at 10, 30 and 60 m. For the range metric, all LiDAR returns from
the clip are transformed into each offline reference camera frame using the
fixed raw LiDAR pose. Points outside the image are included. The five bands
[3,10), [10,20), [20,30), [30,50) and [50,65) m each contribute 20% of
the mean squared displacement before taking the square root. These 3D metrics
use metres in the CSV and centimetres in the report. Each estimate is paired
with the initial pose for the same camera and prior.

### Cross-view and temporal consistency

The camera scripts first fit each camera to LiDAR edges. A second optimization
jointly refines all camera poses. Its quadratic priors are the edge estimates.
It uses mutual SIFT descriptor matches and fundamental-matrix RANSAC on
undistorted rays. Cross-view pairs use different cameras at the same selected
spin. Temporal pairs use consecutive selected spins from the same camera.
Vehicle motion between actual image timestamps maps both rays into a common
frame. A robust epipolar error penalizes inconsistent rays. The LiDAR pose
stays fixed throughout.

`CalibrationSettings` in `calibrate_pai_camera.py` defines the defaults for both
commands. Run either with `--help` to see all overrides. For example,

```sh
.venv/bin/python calibrate_pai_camera.py --clip-dir "$clip" --frame-counts 10 \
  --cross-view-weight 1 --temporal-weight 1 --anchor-rotation-deg 0.3 \
  --anchor-translation-m 0.04 --angular-scale-deg 0.12
```

Weights apply per match. Set either weight to zero to disable that constraint,
or both to zero for the original edge-only estimates. The anchor scales set
the allowed motion per unit of the quadratic penalty. The joint stage limits
each axis to three anchor scales. The angular scale controls the robust loss
and RANSAC threshold. The angle gate rejects large errors at the edge poses.

Each result stores `settings`, accepted `constraints` counts, `joint_status`,
`edge_camera_to_vehicle` and final `camera_to_vehicle`. One spin has no
temporal pairs. Wide time gaps, small baselines or little image overlap can
leave few usable matches. With no usable pairs the edge poses are retained.

The edge stage exposes the three distance-map widths in pixels, rotation
and translation penalties, per-level iteration cap and search limit.
One edge search unit corresponds to one degree or five centimetres.
`--joint-search-limit` sets the second-stage bound in anchor units.
`--min-baseline-m` excludes pairs with negligible camera displacement.

## Gaussian pose priors

The dedicated camera and LiDAR calibration scripts and their experiment
drivers accept `--prior-rotation-deg`, `--prior-translation-m` and
`--prior-weight`. For a known starting pose the default standard deviations
are 0.3 degrees and 0.05 m per axis, with weight 1. Noisy trials default to
the injected noise standard deviations (floored at 1e-6 in each unit).
Explicit prior options override these defaults. Identity and the LiDAR
experiment's height-only initialization have no six-axis Gaussian prior.
The standalone LiDAR script accepts `--initial` with a JSON mapping from
the LiDAR sensor name to its 4x4 pose.

The penalty is half the weight times the sum of squared normalized rotation
vector and translation differences from the original pose. The camera joint
stage keeps that reference fixed even when the edge stage moves the pose.
The existing edge penalties, edge-to-joint anchor and search bounds remain.
Use `--prior-weight 0` to disable the Gaussian term alone. ICP previously
applied a fixed penalty even to identity starts. It now uses the configurable
prior only for known poses. No sparsity penalty is applied.

The mean edge score uses 1000 effective samples and the mean LiDAR losses
use 3000 to scale the prior relative to the data. These are heuristic weights.
Hand-eye and joint image residuals use summed losses. The Gaussian is a soft
constraint and does not guarantee a maximum deviation.
