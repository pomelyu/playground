"""Export one NVIDIA Physical AI AV clip with every available feature."""
import argparse
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

import pandas as pd
from huggingface_hub.errors import GatedRepoError
from physical_ai_av.dataset import PhysicalAIAVDatasetInterface


def export_clip(dataset, clip_id, output_root):
    if clip_id not in dataset.clip_index.index:
        raise ValueError(f"Unknown AV clip ID {clip_id!r}.")
    clip_folder = output_root / clip_id
    metadata_folder = clip_folder / "metadata"
    metadata_folder.mkdir(parents=True, exist_ok=True)
    for table_name in ("clip_index", "feature_presence", "data_collection"):
        table = getattr(dataset, table_name)
        table.loc[[clip_id]].to_parquet(metadata_folder / f"{table_name}.parquet")

    presence = dataset.feature_presence.loc[clip_id]
    chunk_id = dataset.get_clip_chunk(clip_id)
    for feature in sorted(dataset.features.ALL):
        if not presence.get(feature, True):
            continue
        print(f"Downloading {clip_id} / {feature}", flush=True)
        feature_folder = clip_folder / feature
        feature_folder.mkdir(exist_ok=True)
        filename = dataset.features.get_chunk_feature_filename(chunk_id, feature)
        if filename.endswith(".parquet"):
            # Calibration tables are shared across clips in the same chunk.
            with dataset.open_file(filename, maybe_stream=True) as source:
                rows = pd.read_parquet(source).loc[[clip_id]]
            rows.to_parquet(feature_folder / f"{feature}.parquet")
        elif filename.endswith(".zip"):
            paths = dataset.get_clip_feature_paths(clip_id, feature, maybe_stream=True)
            for alias, source_path in paths.items():
                member_folder = feature_folder / alias
                member_folder.mkdir(exist_ok=True)
                shutil.copyfile(source_path, member_folder / source_path.name)
        else:
            raise ValueError(f"Unsupported chunk format for {filename}")
    print(f"Saved clip to {clip_folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-id", required=True, help="Clip ID from the AV dataset index")
    parser.add_argument("-o", "--output", type=Path, default=Path("data/av"))
    parser.add_argument("--revision", required=True, help="Dataset branch, tag, or commit hash")
    arguments = parser.parse_args()
    try:
        dataset = PhysicalAIAVDatasetInterface(revision=arguments.revision)
        export_clip(dataset, arguments.clip_id, arguments.output)
    except GatedRepoError:
        parser.exit(1, "Request access at https://huggingface.co/datasets/nvidia/"
                    "PhysicalAI-Autonomous-Vehicles and check HF_TOKEN in .env.\n")
    except (ValueError, KeyError) as error:
        parser.exit(1, f"Clip export failed: {error}\n")


if __name__ == "__main__":
    main()
