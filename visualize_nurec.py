# /// script
# requires-python = ">=3.12"
# dependencies = ["flask>=3", "pyarrow>=16", "numpy>=2", "pillow>=10"]
# ///
"""Serve a local viewer for NuRec 26.04 ClipGT scenes."""
import argparse
import io
import json
import math
import mmap
import struct
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as parquet
from flask import Flask, abort, send_file
from PIL import Image, ImageFilter

CAMERA = "camera_front_wide_120fov"
LAYERS = ("lane", "lane_line", "road_boundary", "crosswalk", "wait_line",
          "road_island", "buffer_zone", "gore_area", "intersection_area",
          "road_marking", "traffic_light", "traffic_sign", "pole")


def read_video_start(video_path, rig):
    # DriveWorks stores column-major timestamps in the final MP4 metadata box.
    with video_path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = data.rfind(b"uuidusrdef_timestamp")
        if offset < 4:
            raise ValueError("Missing DriveWorks video timestamps")
        first_timestamp = struct.unpack_from(">Q", data, offset + 24)[0]
        camera_frames = rig["cameras_frame_timestamps_us"][CAMERA + "@" + rig["sequence_id"]]
        first_frame = struct.pack(">Q", camera_frames[0][1])
        if first_frame not in data[offset + 24:offset + 24 + 8 * 120]:
            raise ValueError("Camera timestamps do not match this scene")
        return first_timestamp


def render_ground(archive):
    # Project dense ground vertices at 20 cm per pixel and close sampling gaps.
    with archive.open("mesh_ground.ply") as stream:
        stream.readline()
        if stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Unsupported ground format")
        count = int(stream.readline().split()[-1])
        while header := stream.readline():
            if header.strip() == b"end_header":
                break
        vertices = np.frombuffer(stream.read(count * 12), "<f4").reshape(count, 3)
    pixels = np.rint(vertices[:, :2] * 5).astype(int)
    origin = pixels.min(axis=0)
    pixels -= origin
    width, height = pixels.max(axis=0) + 1
    if width * height > 32_000_000:
        raise ValueError("Ground projection too large")
    raster = np.zeros((height, width), dtype=np.uint8)
    raster[pixels[:, 1], pixels[:, 0]] = 255
    mask = Image.fromarray(raster).filter(ImageFilter.MaxFilter(5))
    ground = Image.new("RGB", mask.size, "#25413f")
    ground.putalpha(mask)
    output = io.BytesIO()
    ground.save(output, "PNG")
    return (origin / 5).tolist(), output.getvalue()


def read_rows(archive, layer):
    filename = f"clipgt/{layer}.parquet"
    if filename not in archive.namelist():
        return []
    return parquet.read_table(io.BytesIO(archive.read(filename))).to_pylist()


def read_map(archive):
    features = []
    for layer in LAYERS:
        for row in read_rows(archive, layer):
            feature = row[layer]
            if layer == "lane":
                points = feature["left_rail"] + feature["right_rail"][::-1]
            elif layer == "lane_line":
                points = feature["line_rail"]
            elif "center" in feature:
                points = [feature["center"]]
            else:
                points = feature.get("location", [])
            coordinates = [[round(point["x"], 3), round(point["y"], 3)]
                           for point in points if point and point.get("x") is not None]
            if coordinates:
                features.append([layer, coordinates, (feature.get("styles") or [""])[0],
                                 (feature.get("colors") or [""])[0]])
    return features


def read_tracks(archive):
    tracks = {}
    for row in read_rows(archive, "obstacle"):
        obstacle = row["obstacle"]
        center, size = obstacle["center"], obstacle["size"]
        rotation = obstacle["orientation"]
        yaw = math.atan2(2 * (rotation["w"] * rotation["z"] + rotation["x"] * rotation["y"]),
                         1 - 2 * (rotation["y"] ** 2 + rotation["z"] ** 2))
        track = tracks.setdefault(obstacle["trackline_id"],
                                  dict(category=obstacle["category"], samples=[]))
        track["samples"].append([row["key"]["timestamp_micros"], center["x"], center["y"],
                                 yaw, size["x"], size["y"]])
    for track in tracks.values():
        track["samples"].sort()
    return tracks


@lru_cache(maxsize=2)
def load_scene(path):
    with ZipFile(path) as archive:
        rig = json.loads(archive.read("rig_trajectories.json"))["rig_trajectories"][0]
        ego = [[timestamp, matrix[0][3], matrix[1][3], math.atan2(matrix[1][0], matrix[0][0])]
               for timestamp, matrix in zip(rig["T_rig_world_timestamps_us"], rig["T_rig_worlds"], strict=True)]
        video = path.with_name(CAMERA + ".mp4")
        video_start = read_video_start(video, rig) if video.exists() else None
        origin, ground = render_ground(archive)
        scene = dict(ego=ego, box=rig["rig_bbox"], videoStart=video_start,
                     tracks=read_tracks(archive), features=read_map(archive),
                     origin=origin, files=archive.namelist())
        return scene, ground


def create_viewer(directory):
    paths = sorted(directory.rglob("*.usdz"))
    if not paths:
        raise ValueError(f"No USDZ files under {directory}")
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def show_viewer():
        return send_file(Path(__file__).with_name("nurec.html"))

    @app.get("/scenes")
    def list_scenes():
        return [str(path.relative_to(directory)) for path in paths]

    @app.get("/scene/<int:index>/<resource>")
    def serve_resource(index, resource):
        if index >= len(paths):
            abort(404)
        path = paths[index]
        if resource == "video":
            return send_file(path.with_name(CAMERA + ".mp4"), conditional=True)
        try:
            scene, ground = load_scene(path)
        except Exception as error:
            app.logger.exception("Cannot load %s", path)
            return {"error": str(error)}, 422
        if resource == "ground":
            return ground, 200, {"Content-Type": "image/png"}
        if resource == "data":
            return scene
        abort(404)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    create_viewer(arguments.directory.resolve()).run(port=arguments.port)
