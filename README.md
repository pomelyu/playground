# PAI sensor calibration and NuRec scene viewer

This repository contains experiments for calibrating a seven-camera rig and a roof LiDAR on NVIDIA Physical AI AV (PAI) clips, plus a [NuRec scene viewer](#nurec-scene-viewer).

## Camera and LiDAR calibration

Each experiment estimates one static 4×4 sensor-to-vehicle transform per sensor and clip. Frame counts refer to evenly sampled LiDAR spins. A single sample uses the middle spin. Camera frames are matched by timestamp, and offline egomotion compensates for vehicle motion during each scan.

| Experiment | Method |
| --- | --- |
| [LiDAR](experiment_pai_lidar_calibration.py) | Compare ICP, hand-eye, voxel entropy and two joint methods. A single spin retains the initial pose. |
| [Camera](experiment_pai_camera_calibration.py) | Hold the raw LiDAR pose fixed. Align projected LiDAR edges to image edges, then refine all cameras using cross-view and temporal feature matches. |
| [Fixed cameras](experiment_pai_fixed_camera_lidar.py) | Refine LiDAR against seven fixed raw or offline camera poses and compare with ICP. |
| [Alternating](experiment_pai_alternating.py) | Start from raw cameras and ICP-calibrated LiDAR. Alternate camera updates with LiDAR updates that combine ICP and image alignment. |

The experiments use `sensor_extrinsics` for raw poses and `sensor_extrinsics.offline` as the evaluation reference. Synthetic noisy starts use seed 42 with per-axis standard deviations of 1° and 0.10 m. Gaussian priors penalize drift from the original known poses. Identity and height-only LiDAR starts omit the six-axis prior. See [calibration settings and metrics](calibrate_pai.md).

### Results across three clips

The table shows 3–65 m range-stratified displacement RMSE in centimetres. Lower is better. Each of five distance bands contributes equally. Each run starts from the same raw cameras and its own frame-count-specific ICP result.

| Selected spins | Camera start | Camera final | LiDAR start | LiDAR final | Clips reaching the stopping thresholds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 18.28 | 11.52 | 10.92 | 6.79 | 1 of 3 |
| 100 | 18.28 | 8.69 | 6.61 | 12.36 | 0 of 3 |

**More frames improved the final camera score but increased LiDAR error.** At 100 spins, keeping the ICP estimate gave a lower aggregate LiDAR error than alternating. These results include the last estimates from runs that reached the 10-round limit. Stopping early required every sensor update to fall below 0.005° and 0.5 mm.

### Reproduce the comparison

Run from the project root with Python 3.12 or newer and `uv`. Place exported clips under `data/pai/<clip-id>`. When using [the downloader](download_pai_clip.py), pass `--output data/pai`, `--clip-id` and `--revision`. The dataset requires authorized Hugging Face access.

```sh
for clip in data/pai/*; do
  uv run --with DracoPy experiment_pai_lidar_calibration.py \
    --clip "$clip" --counts 10 100 --algorithm icp \
    --output "output/reproduction/lidar/$(basename "$clip")"
done

for frames in 10 100; do
  folder="output/reproduction/alternating_$frames"
  for clip in data/pai/*; do
    uv run --with DracoPy --with opencv-python-headless experiment_pai_alternating.py \
      --clip "$clip" --baseline output/reproduction/lidar --frames "$frames" --output "$folder"
  done
  uv run --with DracoPy --with opencv-python-headless experiment_pai_alternating.py \
    --summarize --output "$folder"
done
```

Open `all_errors.html` in each output folder for the initial, first-round and final scores. The folder also contains `comparison.csv`, per-iteration errors in `all_errors.csv` and per-clip pose histories in `results.json`.

## NuRec scene viewer

Run `uv run visualize_nurec.py data/nurec` and open http://127.0.0.1:8765 in an H.264-capable browser. Substitute any parent directory or a single scene folder. Use `--port 9000` to change the port. The viewer scans recursively on startup.

The viewer reads the NuRec 26.04 archive layout used by the two sample scenes. It expects `rig_trajectories.json`, `mesh_ground.ply`, and ClipGT Parquet annotations. The sibling `camera_front_wide_120fov.mp4` supplies the front view. Scenes without this file play in BEV only.

- Choose a scene, scrub the timeline or press Play. Autoplay starts playback, loops the clip and starts newly selected scenes.
- Scroll or use + and − to zoom. Dragging disables Follow ego. Recenter restores the default scale and tracking. By default the initial heading stays up. Enable **Ego up** to rotate the map as the vehicle turns. **Follow ego** controls centering independently.
- Teal shows the ego box and trajectory. Dashes indicate future poses. Orange boxes show active obstacle tracks. Arrows indicate orientation, including for parked vehicles. Zoom in to separate crowded labels.
- The shaded green footprint approximates ground coverage from projected mesh vertices. Gray polygons show lanes. Map layers include boundaries, lane lines, islands, intersections, crossings, wait lines, markings, buffer and gore areas where available. Purple, gold and gray dots indicate traffic lights, signs and poles. They show positions only.

The viewer aligns the first DriveWorks video timestamp with camera metadata and advances scene time using the MP4 playback clock. It interpolates positions and headings between labeled samples. Speed is estimated from horizontal ego displacement. The slider uses seconds from the first ego pose. The camera panel shows scene time in microseconds.

### Other archive contents

Expand **Scene layers and archive contents** for the selected archive's full file list and displayed feature counts. The viewer omits these additional data from the drawing.

- Neural reconstruction weights, volume, training configuration and metadata
- USD scene composition, alternate ground and track representations, OpenDRIVE roads and geographic pose records
- Sensor calibration, other camera snapshots, lidar timing and datasource summaries
- Clip metadata, annotation associations, traces, lane topology, detailed sign attributes, obstacle flags, heights, roll and pitch

### Object criticality

The viewer adapts [Ceccarelli and Montecchi’s DetectionBox model](https://github.com/AndreaCeccarelli/metrics_model/blob/HEAD/eval/detection/data_classes.py) to NuRec. It estimates planar velocity from samples adjacent to the nearest pose, using one side at track endpoints and skipping gaps over 0.3 s. Positions use the ego rig origin and obstacle centers.

The sliders start at the [example notebook](https://github.com/AndreaCeccarelli/metrics_model/blob/HEAD/compute_APCRIT-ANONYMIZED.ipynb) settings of D = 30 m, R = 20 m and T = 10 s. For current distance, predicted closest separation and time to that point, each component is `max(0, 1 − (value / limit)²)`. The score is `1 − (1 − d)(1 − r)(1 − t)` using those components. Increasing a limit extends its influence. Receding objects and zero relative velocity use distance alone. Unknown velocity gets the reference fallback score of 1.

Red highlights scores at or above a viewer-defined cutoff (initially 0.90). Changing this cutoff leaves scores unchanged. The table includes all active obstacles, even outside the viewport. Scores assume constant relative velocity and ignore box dimensions and future turns. They are exploratory rankings, not collision probabilities.
