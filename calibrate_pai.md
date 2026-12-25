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
