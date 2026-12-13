"""Audit extracted public candidate data without converting or merging annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_yolo_archive(base: Path, task: str) -> dict:
    split_rows = {}
    groups: dict[str, set[str]] = defaultdict(set)
    group_member_counts: Counter[str] = Counter()
    digests: dict[str, list[str]] = defaultdict(list)
    all_class_ids = Counter()
    total_instances = 0
    for split in ("train", "val", "test"):
        image_dir, label_dir = base / "images" / split, base / "labels" / split
        if not image_dir.is_dir() and not label_dir.is_dir():
            continue
        images = sorted(p for p in image_dir.glob("*") if p.is_file()) if image_dir.is_dir() else []
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        class_counts, rows, label_rows, malformed, visibility = Counter(), 0, 0, [], Counter()
        for path in labels:
            for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                values = line.split()
                if not values:
                    continue
                label_rows += 1
                try:
                    cls = int(values[0])
                    class_counts[cls] += 1
                    all_class_ids[cls] += 1
                    nums = [float(item) for item in values[1:]]
                    if task == "pose":
                        if len(values) < 8 or (len(values) - 5) % 3 != 0:
                            raise ValueError("pose row must contain bbox plus x/y/visibility triples")
                        if any(not 0 <= value <= 1 for index, value in enumerate(nums) if index < 4 or (index >= 4 and (index - 4) % 3 < 2)):
                            raise ValueError("normalized bbox/keypoint coordinate outside [0,1]")
                    elif any(not 0 <= value <= 1 for value in nums):
                        raise ValueError("normalized coordinate outside [0,1]")
                    rows += 1
                    if task == "pose":
                        for offset in range(7, len(values), 3):
                            code = int(float(values[offset]))
                            if code not in {0, 1, 2}:
                                raise ValueError(f"unsupported keypoint visibility: {code}")
                            visibility[code] += 1
                except (ValueError, OverflowError) as exc:
                    malformed.append({"file": path.name, "line": line_no, "reason": str(exc)})
        for image in images:
            base_name = re.sub(r"_[12]$", "", image.stem)
            groups[base_name].add(split)
            group_member_counts[base_name] += 1
            digests[sha256(image)].append(f"{split}/{image.name}")
        split_rows[split] = {"images": len(images), "label_files": len(labels), "label_rows": label_rows,
            "valid_rows": rows,
            "numeric_class_instance_counts": dict(sorted(class_counts.items())),
            "images_without_label_file": sorted(image_stems - label_stems),
            "label_files_without_image": sorted(label_stems - image_stems),
            "malformed_rows": malformed[:20], "malformed_row_count": len(malformed),
            "keypoint_visibility_counts_0_1_2": dict(sorted(visibility.items())) if task == "pose" else None}
        total_instances += rows
    duplicates = [paths for paths in digests.values() if len(paths) > 1]
    duplicate_groups_cross_split = [paths for paths in duplicates if len({path.split("/", 1)[0] for path in paths}) > 1]
    return {"task_format": task, "splits_preserved": split_rows,
        "numeric_class_ids_only": sorted(all_class_ids), "total_instances": total_instances,
        "shared_filename_base_groups": len(groups),
        "variant_count_per_shared_filename_group": dict(sorted(Counter(group_member_counts.values()).items())),
        "shared_filename_groups_crossing_source_splits": sorted(k for k, v in groups.items() if len(v) > 1),
        "exact_sha256_duplicate_groups": duplicates,
        "exact_sha256_duplicate_groups_cross_split": duplicate_groups_cross_split,
        "exact_content_split_leakage": bool(duplicate_groups_cross_split),
        "source_class_names": None,
        "mapping_status": "NOT_MAPPED_CLASS_SEMANTICS_UNVERIFIED",
        "training_use": "NOT_APPROVED"}


def audit_mendeley(root: Path = ROOT) -> dict:
    base = root / "datasets/raw/mendeley_cherry_v1"
    datasets = {
        "dataset1": audit_yolo_archive(base / "extracted_dataset1/dataset1", "detect"),
        "dataset2": audit_yolo_archive(base / "extracted_dataset2/dataset2", "pose"),
    }
    pose_package = base / "extracted_yolov8_pose/ultralytics-main"
    code_files = [p for p in pose_package.rglob("*") if p.is_file()]
    image_files = [p for p in pose_package.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    license_path = pose_package / "LICENSE"
    upstream_license = "AGPL-3.0" if license_path.exists() and "GNU AFFERO GENERAL PUBLIC LICENSE" in license_path.read_text(encoding="utf-8", errors="replace")[:200] else "UNKNOWN"
    result = {"source": "mendeley_cherry_v1", "doi": "10.17632/ffgp73gfsr.1", "license": "CC-BY-4.0",
        "audited_utc": datetime.now(timezone.utc).isoformat(), "datasets": datasets,
        "pose_archive_contents": {"extracted_repository": "Ultralytics source tree, not a tomato dataset",
            "files": len(code_files), "image_files": [str(p.relative_to(pose_package)) for p in image_files],
            "license_file_present": license_path.exists(), "upstream_code_license": upstream_license, "tomato_dataset_samples": 0,
            "use": "EXCLUDED_FROM_DATA_TRAINING; inspect/record upstream code license separately"},
        "mapping_and_converted_records": 0,
        "decision": "KEEP_RAW_AND_SEPARATE. Archive labels lack category names, morphology taxonomy, and a verified grape-fruit to individual-pedicel link."
    }
    manifest_path = base / "source_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["extraction_status"] = "EXTRACTED_CONTENT_AUDITED_NOT_TRAINING_APPROVED"
        manifest["content_audit_report"] = "../../../reports/public_data_audit.json"
        manifest["extracted_subfolders"] = {"dataset1": "extracted_dataset1", "dataset2": "extracted_dataset2",
                                             "yolov8_pose": "extracted_yolov8_pose"}
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def audit_wur(root: Path = ROOT) -> dict:
    base = root / "datasets/raw/wur_tomato_greenhouse_v1/snapshot"
    doc_path = base / "annotations.json"
    if not doc_path.is_file():
        raise FileNotFoundError(doc_path)
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    listed_names = {row["file_name"] for row in doc["images"]}
    disk_names = {p.name for p in (base / "images").iterdir() if p.is_file()}
    category_map = {row["id"]: row for row in doc["categories"]}
    counts = Counter(category_map[row["category_id"]]["name"] for row in doc["annotations"])
    no_annotation_ids = {row["id"] for row in doc["images"]} - {row["image_id"] for row in doc["annotations"]}
    return {"source": "wur_tomato_greenhouse", "version": "23aaed91f04daf6871b145f25635e08ce9312710",
        "license": "CC-BY-4.0", "audited_utc": datetime.now(timezone.utc).isoformat(),
        "repository_image_files": len(disk_names), "coco_image_records": len(doc["images"]),
        "coco_annotation_records": len(doc["annotations"]), "category_annotation_counts": dict(counts),
        "images_missing_from_disk": sorted(list(listed_names - disk_names)),
        "repository_images_not_in_coco": sorted(list(disk_names - listed_names)),
        "listed_images_without_annotations": len(no_annotation_ids),
        "source_split": "unassigned; COCO does not define train/val/test membership",
        "category_definitions": [{"name": c["name"], "keypoints": c.get("keypoints", []),
                                  "skeleton": c.get("skeleton", [])} for c in doc["categories"]],
        "mapping_and_converted_records": 0,
        "decision": "KEEP_SOURCE_CLASSES_SEPARATE. The peduncle and petiole classes are not fruit pedicels; no training negatives are inferred from unlisted images."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("mendeley", "wur", "all"), default="all")
    args = parser.parse_args(argv)
    reports = {}
    if args.source in {"mendeley", "all"}:
        reports["mendeley"] = audit_mendeley()
    if args.source in {"wur", "all"}:
        reports["wur"] = audit_wur()
    out = ROOT / "reports" / "public_data_audit.json"
    out.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value.get("decision") for key, value in reports.items()}, indent=2))
    print(f"Audit saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
