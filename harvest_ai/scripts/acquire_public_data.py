"""Catalog and hash-verify licensed source archives under harvest_ai only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
HARVEST_ROOT = ROOT / "harvest_ai"
RAW_ROOT = HARVEST_ROOT / "datasets" / "raw"
CATALOG = [
    {"id": "mendeley_cherry_v1", "title": "Cherry Tomato Datasets", "doi": "10.17632/ffgp73gfsr.1",
     "version": "1", "url": "https://data.mendeley.com/datasets/ffgp73gfsr/1",
     "metadata_api": "https://data.mendeley.com/api/datasets/ffgp73gfsr/files?version=1",
     "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
     "description": "Five cherry-tomato types; separately labeled detection and keypoint archives. Shape/ripeness taxonomy remains to be audited.",
     "task_status": "CANDIDATE_REVIEW_REQUIRED", "files": [
         {"filename": "dataset1.rar", "id": "45084d94-583a-453f-af3f-69cf8fd5006e", "bytes": 1651390437, "sha256": "2472ac43ef8b2950db84512b4727d18407299b3a5474b868264eb3374845a4e4"},
         {"filename": "dataset2.rar", "id": "39eb24e6-e53e-45fa-8939-013ee8e2ccdd", "bytes": 1688872968, "sha256": "a038896dcc74c3c6c2ef7673aaa341ac09d6b932c7a2764a65378123cfe7e607"},
         {"filename": "YOLOv8-pose.rar", "id": "d394c41f-6244-4e9a-b5af-a1f1364f3796", "bytes": 1525908, "sha256": "461076427066e8bf767041248c6c2c652aa1803fd9b9eef7a2b68d56ff348946"},
     ]},
    {"id": "wur_tomato_greenhouse", "title": "Tomato Greenhouse Dataset", "version": "23aaed91f04daf6871b145f25635e08ce9312710",
     "doi": None, "url": "https://github.com/akshaykburusa/tomato_greenhouse_dataset/tree/23aaed91f04daf6871b145f25635e08ce9312710",
     "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
     "description": "756 COCO images, tomato/MainStem bbox+mask and six point peduncle/petiole labels. High-wire truss-tomato domain, not fruit pedicel ground truth.",
     "task_status": "STRUCTURAL_CONFUNDER_AND_ANNOTATION_PIPELINE_REVIEW", "tree_api": "https://api.github.com/repos/akshaykburusa/tomato_greenhouse_dataset/git/trees/23aaed91f04daf6871b145f25635e08ce9312710?recursive=1",
     "archive_url": "https://codeload.github.com/akshaykburusa/tomato_greenhouse_dataset/legacy.zip/23aaed91f04daf6871b145f25635e08ce9312710",
     "max_archive_bytes": 520000000, "tree_bytes": 447337570, "files": []},
    {"id": "4tu_peduncle_3d", "title": "3D pose of tomato peduncle nodes using deep keypoint detection and point cloud",
     "doi": "10.4121/bca55ad7-da67-408d-a083-01376124f514", "version": "1", "url": "https://data.4tu.nl/datasets/bca55ad7-da67-408d-a083-01376124f514",
     "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
     "description": "503 train + 149 test images with depth/pose, five angles per peduncle node. Peduncle nodes are not individual fruit pedicels.",
     "task_status": "BLOCKED_PUBLIC_AUTOMATED_ACCESS_403_TIMEOUT", "files": []},
    {"id": "science_db_string_tomato", "title": "2022 Dataset of String Tomato in Shanxi Nonggu Tomato Town",
     "doi": "10.57760/sciencedb.05228", "version": "V1", "url": "https://www.scidb.cn/detail?dataSetId=42525d00518b423baae7a55c4e001a68",
     "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "bytes": 5702344599, "images": 3665,
     "task_status": "EXCLUDED_INCOMPLETE_BOXES_FOR_DETECTION", "excluded_for_training": True,
     "description": "String/truss tomatoes; labels intentionally cover nearest row only and omit distant/small fruit. Do not use as complete detection labels.", "files": []},
]


def destination_path(root: Path, relative: str | Path) -> Path:
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or ":" in str(relative):
        raise ValueError(f"Unsafe source-relative destination: {relative}")
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Destination escapes acquisition root: {relative}")
    return target


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> dict:
    path = Path(path)
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != expected_bytes:
        raise ValueError(f"File size mismatch for {path}: got {size}, expected {expected_bytes}")
    if digest.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: got {digest}, expected {expected_sha256}")
    return {"status": "PASS", "bytes": size, "sha256": digest}


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def request_json(url: str, headers: dict | None = None) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "TotetHarvestAI/1.0"} | (headers or {}))
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read public source metadata {url}: {exc}") from exc


def download_verified(url: str, destination: Path, expected_bytes: int,
                      expected_sha256: str, progress: bool = True) -> dict:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return {"path": str(destination), **verify_file(destination, expected_bytes, expected_sha256), "download": "already verified"}
    partial = destination.with_name(destination.name + ".part")
    if partial.is_symlink() or destination.is_symlink():
        raise ValueError(f"Refusing to follow a symlink at {destination}")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected_bytes:
        raise ValueError(f"Partial exceeds expected source size; inspect manually: {partial}")
    if offset == expected_bytes:
        result = verify_file(partial, expected_bytes, expected_sha256)
        partial.rename(destination)
        return {"path": str(destination), **result, "download": "verified interrupted transfer"}
    if shutil.disk_usage(destination.parent).free < expected_bytes - offset:
        raise OSError(f"Not enough disk space for {destination}: need {expected_bytes - offset} bytes")

    request = urllib.request.Request(url, headers={"User-Agent": "TotetHarvestAI/1.0", "Accept-Encoding": "identity"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Download failed for {url}; any valid .part file is retained: {exc}") from exc
    with response:
        status = getattr(response, "status", 200)
        if offset and status == 206:
            mode, start = "ab", offset
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise ValueError(f"Invalid resume Content-Range from source: {content_range}")
        else:
            mode, start = "wb", 0
        received = start
        last_report = received
        with partial.open(mode) as stream:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                received += len(block)
                if received > expected_bytes:
                    raise ValueError(f"Download exceeded catalog size for {destination}; retained partial for inspection")
                stream.write(block)
                if progress and received - last_report >= 256 * 1024 * 1024:
                    print(f"  {destination.name}: {received:,}/{expected_bytes:,} bytes", flush=True)
                    last_report = received
    result = verify_file(partial, expected_bytes, expected_sha256)
    # On Windows Path.rename refuses to replace an existing file.
    partial.rename(destination)
    return {"path": str(destination), **result, "download": "downloaded"}


def mendeley_entries() -> list[dict]:
    source = next(item for item in CATALOG if item["id"] == "mendeley_cherry_v1")
    listing = request_json(source["metadata_api"])
    if not isinstance(listing, list):
        raise ValueError("Unexpected Mendeley file-list response")
    indexed = {item.get("id"): item for item in listing}
    output = []
    for expected in source["files"]:
        item = indexed.get(expected["id"])
        if item is None or item.get("filename") != expected["filename"] or item.get("size") != expected["bytes"]:
            raise ValueError(f"Mendeley public file metadata changed: {expected['filename']}")
        details = item.get("content_details") or {}
        if details.get("sha256_hash", "").lower() != expected["sha256"]:
            raise ValueError(f"Mendeley file checksum changed: {expected['filename']}")
        if item.get("status") != "COMPLETED" or not details.get("download_url"):
            raise ValueError(f"Mendeley source file is unavailable: {expected['filename']}")
        output.append(expected | {"download_url": details["download_url"], "content_type": details.get("content_type")})
    return output


def github_manifest() -> tuple[dict, list[dict]]:
    source = next(item for item in CATALOG if item["id"] == "wur_tomato_greenhouse")
    tree_response = request_json(source["tree_api"], {"Accept": "application/vnd.github+json"})
    if tree_response.get("truncated"):
        raise ValueError("GitHub source tree was truncated; refusing an incomplete snapshot")
    files = []
    for item in tree_response.get("tree", []):
        if item.get("type") == "blob":
            files.append({"path": item["path"], "git_blob_sha": item["sha"], "bytes": item["size"],
                          "url": "https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/" + source["version"] + "/" + item["path"]})
    total = sum(item["bytes"] for item in files)
    if total != source["tree_bytes"] or len(files) != 787:
        raise ValueError(f"Pinned GitHub tree changed: {len(files)} files, {total} bytes")
    return source, files


def verify_git_blob(path: Path, expected_sha: str, expected_size: int) -> str:
    size = Path(path).stat().st_size
    if size != expected_size:
        raise ValueError(f"GitHub blob size mismatch: {path}: {size} != {expected_size}")
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode())
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha:
        raise ValueError(f"GitHub pinned blob checksum mismatch: {path}")
    sha256 = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_mendeley(root: Path = HARVEST_ROOT) -> dict:
    source = next(item for item in CATALOG if item["id"] == "mendeley_cherry_v1")
    print(f"Checking public Mendeley v1 checksums and generating temporary download URLs: {source['url']}", flush=True)
    files = mendeley_entries()
    folder = destination_path(root, "datasets/raw/mendeley_cherry_v1")
    results = []
    for item in files:
        results.append(download_verified(item["download_url"], destination_path(folder, item["filename"]),
                                         item["bytes"], item["sha256"]))
    manifest = source | {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": results,
                         "extraction_status": "NOT_YET_AUDITED",
                         "note": "CC BY 4.0; inspect each source schema and morphology before conversion or training."}
    atomic_json(destination_path(folder, "source_manifest.json"), manifest)
    return manifest


def extract_pinned_github_archive(root: Path = HARVEST_ROOT) -> dict:
    source, files = github_manifest()
    folder = destination_path(root, "datasets/raw/wur_tomato_greenhouse_v1")
    folder.mkdir(parents=True, exist_ok=True)
    archive = destination_path(folder, "tomato_greenhouse_dataset-23aaed9.zip")
    archive_entry = download_unhashed_archive(source["archive_url"], archive, source["max_archive_bytes"])
    root_name = f"akshaykburusa-tomato_greenhouse_dataset-{source['version'][:7]}"
    indexed = {f"{root_name}/{item['path']}": item for item in files}
    extracted, present = [], set()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            member = PurePosixPath(info.filename)
            if info.is_dir():
                if member.is_absolute() or ".." in member.parts or not member.parts or member.parts[0] != root_name:
                    raise ValueError(f"Unexpected or unsafe directory in pinned GitHub archive: {info.filename}")
                continue
            if member.is_absolute() or ".." in member.parts or len(member.parts) < 2 or member.parts[0] != root_name or info.filename not in indexed:
                raise ValueError(f"Unexpected or unsafe member in pinned GitHub archive: {info.filename}")
            if info.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in GitHub archive: {info.filename}")
            item = indexed[info.filename]
            if info.file_size != item["bytes"]:
                raise ValueError(f"Archive size differs from pinned GitHub tree: {info.filename}")
            target = destination_path(folder / "snapshot", item["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                sha256 = verify_git_blob(target, item["git_blob_sha"], item["bytes"])
                extracted.append(item | {"sha256": sha256, "status": "already verified"})
            else:
                with bundle.open(info) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
                sha256 = verify_git_blob(target, item["git_blob_sha"], item["bytes"])
                extracted.append(item | {"sha256": sha256, "status": "PASS"})
            present.add(item["path"])
    if present != {item["path"] for item in files}:
        raise ValueError(f"GitHub archive is missing pinned files: {sorted({f['path'] for f in files} - present)[:10]}")
    annotation = next((folder / "snapshot").glob("**/annotations.json"))
    doc = json.loads(annotation.read_text(encoding="utf-8"))
    if not all(isinstance(doc.get(k), list) for k in ("images", "categories", "annotations")):
        raise ValueError("Pinned WUR annotations.json is not the documented COCO schema")
    annotations = doc["annotations"]
    classes = {category["id"]: category["name"] for category in doc["categories"]}
    counts = {name: 0 for name in classes.values()}
    for ann in annotations:
        if ann["category_id"] not in classes:
            raise ValueError(f"Unknown COCO category id: {ann['category_id']}")
        counts[classes[ann["category_id"]]] += 1
    manifest = source | {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "archive": archive_entry,
        "extracted_root": str((folder / "snapshot").resolve()), "files": extracted,
        "source_inventory_files": len(files), "source_images": len(doc["images"]),
        "annotation_count": len(annotations), "category_annotation_counts": counts,
        "empty_images": len({image["id"] for image in doc["images"]} - {ann["image_id"] for ann in annotations}),
        "source_image_files": sum(item["path"].startswith("images/") for item in files),
        "training_policy": "Do not map 6kp_peduncle to pedicel. Audit image inventory and grouping before any use."}
    atomic_json(destination_path(folder, "source_manifest.json"), manifest)
    return manifest


def download_unhashed_archive(url: str, destination: Path, maximum_bytes: int) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        size = destination.stat().st_size
        if size > maximum_bytes:
            raise ValueError(f"Pinned source archive exceeds safety cap: {size}")
        return {"path": str(destination), "bytes": size, "sha256": sha256_file(destination), "download": "already present; repository contents still verified"}
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "TotetHarvestAI/1.0", "Accept-Encoding": "identity"})
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > maximum_bytes:
        raise ValueError(f"Interrupted archive exceeds safety cap: {partial}")
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Public pinned GitHub archive download failed; .part is retained: {exc}") from exc
    with response:
        status = getattr(response, "status", 200)
        append = offset > 0 and status == 206
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Invalid Content-Range from GitHub archive")
        received = offset if append else 0
        last_report = received
        with partial.open("ab" if append else "wb") as stream:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                received += len(block)
                if received > maximum_bytes:
                    raise ValueError(f"GitHub archive exceeded {maximum_bytes:,} byte cap")
                stream.write(block)
                if received - last_report >= 128 * 1024 * 1024:
                    print(f"  pinned GitHub snapshot: {received:,} bytes", flush=True)
                    last_report = received
    if not zipfile.is_zipfile(partial):
        raise ValueError("GitHub archive download did not produce a readable ZIP; .part is retained")
    sha256 = sha256_file(partial)
    partial.rename(destination)
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": sha256,
            "git_tree_bytes": 447337570, "download": "archive pinned by full Git commit; each extracted blob is verified against GitHub"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HARVEST_ROOT)
    parser.add_argument("--source", choices=("catalog", "mendeley", "wur", "all"), default="catalog")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if root != HARVEST_ROOT.resolve():
        parser.error(f"For preservation, downloads are restricted to {HARVEST_ROOT.resolve()}")
    root.mkdir(parents=True, exist_ok=True)
    print("Pinned source catalog:")
    print(json.dumps(CATALOG, indent=2, ensure_ascii=False))
    atomic_json(root / "reports/research_catalog.json", {"checked_utc": datetime.now(timezone.utc).isoformat(), "sources": CATALOG})
    if args.source == "catalog":
        return 0
    result = {}
    if args.source in ("mendeley", "all"):
        result["mendeley_cherry_v1"] = download_mendeley(root)
    if args.source in ("wur", "all"):
        result["wur_tomato_greenhouse"] = extract_pinned_github_archive(root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
