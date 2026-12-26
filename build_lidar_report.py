"""Build a self-contained calibration report beside a LiDAR or camera experiment CSV."""
import argparse
import csv
import json
from pathlib import Path


def build_report(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.reader(source))
    if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular all_errors.csv")
    template = Path(__file__).with_name("calibration_report.template.html").read_text(encoding="utf-8")
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    destination = csv_path.with_suffix(".html")
    destination.write_text(template.replace("<!--ROWS-->", data), encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?", default=Path("output/pai_lidar_all/all_errors.csv"))
    print(build_report(parser.parse_args().csv_path))
