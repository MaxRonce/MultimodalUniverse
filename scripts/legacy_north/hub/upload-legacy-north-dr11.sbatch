#!/usr/bin/env bash
#SBATCH --job-name=hf-legacy-north
#SBATCH --partition=genx
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --dependency=singleton

set -euo pipefail

if [[ $# != 3 ]]; then
    printf 'Usage: sbatch %s HATS_ROOT CARD_DIR UPLOAD_TOOLS_DIR\n' "$0" >&2
    exit 2
fi

hats_root=$1
card_dir=$2
upload_tools=$3
export HF_HOME="$HOME/.hf-legacy-north-dr11"
export HF_HUB_CACHE="$upload_tools/cache/hub"
export HF_XET_CACHE="$upload_tools/cache/xet"
export HF_HUB_VERBOSITY="${HF_HUB_VERBOSITY:-info}"
export XDG_CACHE_HOME="$upload_tools/cache"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"

"$upload_tools/venv/bin/python" -u - "$hats_root" "$card_dir" <<'PY'
import importlib.metadata
import json
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from huggingface_hub import CommitOperationAdd, HfApi, get_token
from huggingface_hub.hf_api import RepoFile

client_version = importlib.metadata.version("huggingface_hub")
if client_version != "2.6.0":
    raise SystemExit("Install huggingface_hub==2.6.0 in the upload environment.")

from huggingface_hub._upload_pipeline import pipelined_upload
from huggingface_hub.lfs import UploadInfo
from huggingface_hub.utils._runtime import is_xet_available

if not is_xet_available():
    raise SystemExit("This job requires hf_xet. Install it and enable Xet before resuming the upload.")

repo = "hugging-science/MMU_LegacySurvey_North_DR11"
primary = "legacysurvey_dr11_north"
margin = "legacysurvey_dr11_north_10arcs"
coauthor = "Co-authored-by: Maxime Ronceray <65395264+MaxRonce@users.noreply.github.com>"
source, card = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
metadata_files = ["collection.properties", "north-build.json"]
card_files = ["README.md", "preview-dr11-north.png"]


def read_properties(path):
    return dict(
        line.split("=", 1)
        for line in path.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("#")
    )


def file_size(path):
    file_stat = path.lstat()
    if not stat.S_ISREG(file_stat.st_mode):
        raise SystemExit(f"Expected a regular file: {path}")
    return file_stat.st_size


def unbuffered_upload_info(cls, path):
    # UploadInfo.from_path uses peek(512), which fills the 4 MiB buffer on Rusty Ceph.
    # Keep the same sample and lazy SHA256 while reading exactly the sample size.
    with open(path, "rb", buffering=0) as stream:
        return cls(
            size=os.fstat(stream.fileno()).st_size,
            sample=stream.read(512),
            source_path=path,
        )


if not get_token():
    raise SystemExit("Hugging Face login for this job is missing. Run hf auth login with the same HF_HOME.")

api = HfApi(endpoint="https://huggingface.co", token=True)
repo_args = {"repo_id": repo, "repo_type": "dataset"}
info = api.dataset_info(repo, expand=["sha", "private"])
print(f"Target: {repo} | private={info.private} | client={client_version}")

collection = read_properties(source / "collection.properties")
if collection.get("hats_primary_table_url") != primary or collection.get("default_margin") != margin:
    raise SystemExit("Unexpected HATS collection layout.")
report = json.loads((source / "north-build.json").read_text(encoding="utf-8"))
if report.get("rows") != 39_179_955 or report.get("pilot_max_bricks") is not None:
    raise SystemExit("The build report must describe the full, validated 39,179,955-row catalog.")

expected = {name: file_size(source / name) for name in metadata_files}
for member, row_count, part_count in ((primary, 39_179_955, 99_281), (margin, 5_044_291, 99_313)):
    member_path = source / member
    if member_path.is_symlink() or not member_path.is_dir():
        raise SystemExit(f"Expected a collection member directory: {member_path}")
    properties = read_properties(member_path / "properties")
    if int(properties["hats_nrows"]) != row_count:
        raise SystemExit(f"Unexpected HATS row count in {member_path}.")
    parts = 0
    for folder, dirs, files in os.walk(member_path):
        directory = Path(folder)
        if len(dirs) + len(files) > 10_000:
            raise SystemExit(f"Hub limit exceeded: more than 10,000 entries in {directory}.")
        if any((directory / name).is_symlink() for name in dirs):
            raise SystemExit(f"Unexpected symbolic link in {directory}.")
        for name in files:
            path = directory / name
            relative = path.relative_to(source)
            if any(piece.startswith(".") for piece in relative.parts) or name.endswith((".part", ".tmp")):
                raise SystemExit(f"Unexpected temporary or hidden file in the catalog: {path}.")
            expected[relative.as_posix()] = file_size(path)
            parts += relative.parts[1] == "dataset" and name.startswith("Npix=") and name.endswith(".parquet")
    if parts != part_count:
        raise SystemExit(f"{member}: found {parts:,} spatial Parquet files, expected {part_count:,}.")
    print(f"{member}: {row_count:,} rows | {parts:,} spatial Parquet files")

print(f"HATS inventory: {len(expected):,} files | {sum(expected.values()) / 1e12:.3f} TB")
hats_paths = sorted(expected)
expected.update({name: file_size(card / name) for name in card_files})

print("Uploading the dataset card and preview")
api.upload_folder(
    **repo_args,
    folder_path=card,
    revision="main",
    allow_patterns=card_files,
    commit_message="Document Legacy Surveys North DR11",
    commit_description=coauthor,
)

def prepare_addition(name):
    operation = CommitOperationAdd(path_in_repo=name, path_or_fileobj=source / name)
    if operation.upload_info.size != expected[name]:
        raise SystemExit(f"File changed after inventory: {name}")
    return operation


# Reuse the validated inventory and the client's normal commit operations.
# Bound the number of pending futures to one batch.
workers = min(32, 2 * int(os.environ.get("SLURM_CPUS_PER_TASK", "12")))
print(f"Preparing {len(hats_paths):,} HATS files with {workers} threads and 512-byte samples")
operations = []
batch_size = 4096
with patch.object(UploadInfo, "from_path", classmethod(unbuffered_upload_info)):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(hats_paths), batch_size):
            operations.extend(pool.map(prepare_addition, hats_paths[start:start + batch_size]))
            print(f"Prepared {len(operations):,}/{len(hats_paths):,} HATS files")

print("Uploading HATS collection with Xet (resumable)")
# This is the same pipeline upload_folder() calls in huggingface_hub 2.6.0.
pipelined_upload(
    api,
    **repo_args,
    add_operations=operations,
    delete_operations=[],
    revision="main",
    commit_message="Publish Legacy Surveys North DR11 HATS",
    commit_description=coauthor,
)

revision = api.dataset_info(repo, revision="main", expand=["sha"]).sha
print(f"Verifying file paths and byte counts on Hugging Face at {revision}")
size_mismatches = []
verified_files = 0
verified_bytes = 0
for entry in api.list_repo_tree(**repo_args, revision=revision, recursive=True):
    if not isinstance(entry, RepoFile) or entry.path not in expected:
        continue
    local_bytes = expected.pop(entry.path)
    if entry.size != local_bytes:
        size_mismatches.append(entry.path)
    verified_files += 1
    verified_bytes += entry.size
if expected or size_mismatches:
    raise SystemExit(
        f"Verification failed: {len(expected):,} missing, {len(size_mismatches):,} with incorrect size. "
        f"Examples: {list(expected)[:5] + size_mismatches[:5]}"
    )
print(f"Verified: {verified_files:,} files | {verified_bytes / 1e12:.3f} TB | commit {revision}")
print(f"https://huggingface.co/datasets/{repo}/tree/{revision}")
PY
