# NuRec scene viewer

Run `uv run visualize_nurec.py data/nurec` and open http://127.0.0.1:8765 in an H.264-capable browser. Substitute any parent directory or a single scene folder. Use `--port 9000` to change the port. The viewer scans recursively on startup.

The viewer reads the NuRec 26.04 archive layout used by the two sample scenes. It expects `rig_trajectories.json`, `mesh_ground.ply`, and ClipGT Parquet annotations. The sibling `camera_front_wide_120fov.mp4` supplies the front view. Scenes without this file play in BEV only.

- Choose a scene, scrub the timeline or press Play. Autoplay starts playback, loops the clip and starts newly selected scenes.
- Scroll or use + and − to zoom. Dragging disables Follow ego. Recenter restores the default scale and tracking. By default the initial heading stays up. Enable **Ego up** to rotate the map as the vehicle turns. **Follow ego** controls centering independently.
- Teal shows the ego box and trajectory. Dashes indicate future poses. Orange boxes show active obstacle tracks. Arrows indicate orientation, including for parked vehicles. Zoom in to separate crowded labels.
- The shaded green footprint approximates ground coverage from projected mesh vertices. Gray polygons show lanes. Map layers include boundaries, lane lines, islands, intersections, crossings, wait lines, markings, buffer and gore areas where available. Purple, gold and gray dots indicate traffic lights, signs and poles. They show positions only.

The viewer aligns the first DriveWorks video timestamp with camera metadata and advances scene time using the MP4 playback clock. It interpolates positions and headings between labeled samples. Speed is estimated from horizontal ego displacement. The slider uses seconds from the first ego pose. The camera panel shows scene time in microseconds.

## Other archive contents

Expand **Scene layers and archive contents** for the selected archive's full file list and displayed feature counts. The viewer omits these additional data from the drawing.

- Neural reconstruction weights, volume, training configuration and metadata
- USD scene composition, alternate ground and track representations, OpenDRIVE roads and geographic pose records
- Sensor calibration, other camera snapshots, lidar timing and datasource summaries
- Clip metadata, annotation associations, traces, lane topology, detailed sign attributes, obstacle flags, heights, roll and pitch

## Object criticality

The viewer adapts [Ceccarelli and Montecchi’s DetectionBox model](https://github.com/AndreaCeccarelli/metrics_model/blob/HEAD/eval/detection/data_classes.py) to NuRec. It estimates planar velocity from samples adjacent to the nearest pose, using one side at track endpoints and skipping gaps over 0.3 s. Positions use the ego rig origin and obstacle centers.

The sliders start at the [example notebook](https://github.com/AndreaCeccarelli/metrics_model/blob/HEAD/compute_APCRIT-ANONYMIZED.ipynb) settings of D = 30 m, R = 20 m and T = 10 s. For current distance, predicted closest separation and time to that point, each component is `max(0, 1 − (value / limit)²)`. The score is `1 − (1 − d)(1 − r)(1 − t)` using those components. Increasing a limit extends its influence. Receding objects and zero relative velocity use distance alone. Unknown velocity gets the reference fallback score of 1.

Red highlights scores at or above a viewer-defined cutoff (initially 0.90). Changing this cutoff leaves scores unchanged. The table includes all active obstacles, even outside the viewport. Scores assume constant relative velocity and ignore box dimensions and future turns. They are exploratory rankings, not collision probabilities.
