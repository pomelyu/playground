# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=1,<2", "python-dotenv>=1"]
# ///
"""Download one NVIDIA NuRec scene, preserving its nested files."""
import argparse
import re
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

from huggingface_hub import HfApi, RepoFile
from huggingface_hub.errors import (
    GatedRepoError, HfHubHTTPError, RemoteEntryNotFoundError, RevisionNotFoundError,
)

REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"


def parse_clip_id(clip_id: str) -> UUID:
    """NuRec folders use the UUID embedded in the CSV clip_id."""
    try:
        return UUID(clip_id.strip().removeprefix("clipgt-"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a UUID or clipgt-<UUID>") from error


def format_file_size(size_bytes: int) -> str:
    return (
        f"{size_bytes / 1_000_000_000:,.3f} GB, "
        f"{size_bytes / 1_000_000:,.2f} MB, {size_bytes:,} bytes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="NuRec release, e.g. 26.10")
    parser.add_argument("--clip-id", required=True, type=parse_clip_id,
                        help="CSV clip_id (clipgt-<UUID>) or bare clip UUID")
    parser.add_argument("--output", "-o", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="List files and sizes only")
    args = parser.parse_args()
    version = args.version
    if not re.fullmatch(r"\d{2}\.\d{2}", version):
        parser.error("Expected a version like 26.10")

    # The 25.05 branch also contains the subsequent 25.07 release.
    branch = "25.05" if version == "25.07" else version
    release = version + "_release" + ("(archived)" if version == "25.05" else "")
    folder = f"sample_set/{release}/{args.clip_id}"
    api = HfApi()
    try:
        revision = api.dataset_info(REPO, revision=branch).sha
        entries = api.list_repo_tree(
            REPO, repo_type="dataset", revision=revision, path_in_repo=folder, recursive=True
        )
        files = [entry for entry in entries if isinstance(entry, RepoFile)]
        if not files:
            parser.error(f"No files in {folder}")
        destination = args.output / folder
        total_bytes = sum(entry.size for entry in files)
        print(f"{len(files)} files, {format_file_size(total_bytes)} -> {destination}")
        for entry in files:
            relative = Path(entry.path).relative_to(folder)
            print(f"{relative} ({format_file_size(entry.size)})", flush=True)
            if not args.dry_run:
                api.hf_hub_download(
                    REPO, filename=entry.path, repo_type="dataset",
                    revision=revision, local_dir=args.output,
                )
    except GatedRepoError:
        parser.error(f"Check HF_TOKEN and request access at https://huggingface.co/datasets/{REPO}")
    except RevisionNotFoundError:
        parser.error(f"Unknown release {version}")
    except RemoteEntryNotFoundError:
        parser.error(f"Clip {args.clip_id} unavailable in {version}")
    except (HfHubHTTPError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
