"""Review and export V6 pose labels on the frozen split of a reviewed full-frame dataset."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

import yaml
from data_v6 import SPLITS, check_review, inside, load_dataset, publish, read_json, rgb, sha, write_json


ORDER = ("P1", "P2", "P3")
PROTOCOL = "TOTET-V6.2-2D-v1"


def make_template(frame):
    check_review(frame)
    instances = []
    for link in frame["links"]:
        instances.append({
            "fruit_id": link["fruit"], "pedicel_id": link.get("pedicel"),
            "keypoints": {point: {"v": None, "xy": None} for point in ORDER},
            "support_junction": None, "pedicel_centerline": [],
        })
    return {"key": frame["key"], "image_sha256": frame["image_sha256"],
            "reviewed": False, "reviewer": "", "instances": instances}


def point_xy(value, width, height):
    if not isinstance(value, list) or len(value) != 2 or any(
        type(v) not in (int, float) or not math.isfinite(v) for v in value
    ):
        raise ValueError("Expected two finite pixel coordinates")
    x, y = value
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Point outside oriented image")
    return x, y


def pose_rows(frame, review):
    check_review(frame)
    if (review["reviewed"] is not True or not isinstance(review["reviewer"], str)
            or not review["reviewer"].strip()):
        raise ValueError("Pose labels require named human review")
    if (review["key"], review["image_sha256"]) != (frame["key"], frame["image_sha256"]):
        raise ValueError("Pose labels bound to a different image")
    fruits = {o["id"]: o["points"] for o in frame["objects"] if o["label"] == "fruit"}
    links = {link["fruit"]: link.get("pedicel") for link in frame["links"]}
    ids = [instance["fruit_id"] for instance in review["instances"]]
    if len(ids) != len(fruits) or set(ids) != fruits.keys():
        raise ValueError("Need one pose record for every reviewed fruit in the image")
    width, height = frame["width"], frame["height"]
    rows = []
    for instance in review["instances"]:
        fruit, pedicel = instance["fruit_id"], instance["pedicel_id"]
        if pedicel != links[fruit] or set(instance["keypoints"]) != set(ORDER):
            raise ValueError("Pedicel identity or keypoint names disagree with protocol")
        extras = instance.get("pedicel_centerline", [])
        if not isinstance(extras, list):
            raise ValueError("Expected a centerline point list")
        if instance.get("support_junction") is not None:
            extras = [*extras, instance["support_junction"]]
        if extras and not pedicel:
            raise ValueError("Auxiliary path needs an associated pedicel")
        for point in extras:
            point_xy(point, width, height)
        extent = list(fruits[fruit])
        points = []
        for name in ORDER:
            point = instance["keypoints"][name]
            v, xy = point["v"], point["xy"]
            if type(v) is not int or v not in (0, 1, 2):
                raise ValueError("Explicit integer visibility 0, 1 or 2 required")
            if v == 0:
                if xy is not None:
                    raise ValueError("Unknown points require null coordinates")
                points.extend([0, 0, 0])
                continue
            if name == "P1" and not pedicel:
                raise ValueError("Localized P1 requires a reviewed pedicel ID")
            if v == 1 and (not isinstance(point.get("evidence"), str) or not point["evidence"].strip()):
                raise ValueError("Occluded coordinates require localization evidence")
            x, y = point_xy(xy, width, height)
            extent.append((x, y))
            points.extend([x / width, y / height, v])
        xs, ys = zip(*extent)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        box = [(x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
               (x1 - x0) / width, (y1 - y0) / height]
        rows.append(" ".join(format(v, ".10g") for v in [0, *box, *points]))
    return rows


def prepare_pose(dataset, review_path, output=None):
    dataset = dataset.resolve()
    manifest = load_dataset(dataset)
    locked_hash = sha(dataset / "manifest.json")
    if output is None:
        template = {"protocol": PROTOCOL, "dataset_manifest_sha256": locked_hash,
                    "images": [make_template(frame) for frame in manifest["images"]]}
        with review_path.open("x", encoding="utf-8") as stream:
            json.dump(template, stream, ensure_ascii=False, indent=2)
        return {"status": "DRAFT", "images": len(template["images"])}

    review = read_json(review_path)
    if review["protocol"] != PROTOCOL or review["dataset_manifest_sha256"] != locked_hash:
        raise ValueError("Wrong pose protocol or source dataset hash")
    frames = {frame["key"]: frame for frame in manifest["images"]}
    records = {row["key"]: row for row in review["images"]}
    if len(records) != len(review["images"]) or set(records) != frames.keys():
        raise ValueError("Keep the complete review inventory and mark pending images reviewed=false")
    output = output.resolve()
    if output.is_relative_to(dataset):
        raise ValueError("Publish pose dataset separately from segmentation dataset")

    def build(stage):
        counts = {split: Counter() for split in SPLITS}
        emitted = []
        for key, frame in frames.items():
            entry = records[key]
            if entry["reviewed"] is False:
                continue
            lines = pose_rows(frame, entry)
            split = frame["split"]
            for instance in entry["instances"]:
                for name in ORDER:
                    if instance["keypoints"][name]["v"] > 0:
                        counts[split][name] += 1
            source = inside(dataset, frame["image"])
            if rgb(source).size != (frame["width"], frame["height"]):
                raise ValueError("Pose dimensions differ from displayed image")
            image = source.relative_to(dataset)
            label = inside(dataset, frame["label"]).relative_to(dataset)
            (stage / image.parent).mkdir(parents=True, exist_ok=True)
            (stage / label.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, stage / image)
            (stage / label).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            emitted.append(dict(entry, split=split, image=image.as_posix(), label=label.as_posix(),
                                label_sha256=sha(stage / label)))
        if any(counts[s][name] == 0 for s in SPLITS for name in ORDER):
            raise ValueError("KEYPOINT_TRAINING_BLOCKED: each frozen split needs reviewed P1, P2 and P3 observations")
        config = {"path": str(output), **{s: f"images/{s}" for s in SPLITS},
                  "names": {0: "fruit"}, "kpt_shape": [3, 3], "flip_idx": [0, 1, 2],
                  "kpt_names": {0: list(ORDER)}}
        (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        receipt = {"status": "REVIEWED_POSE_EXPORT", "protocol": PROTOCOL, "images": emitted,
                   "dataset_manifest_sha256": locked_hash, "review_sha256": sha(review_path),
                   "yaml_sha256": sha(stage / "data.yaml"), "localized_points": counts,
                   "skipped_pending_images": len(records) - len(emitted)}
        write_json(stage / "manifest.json", receipt)
        return {"status": receipt["status"], "images": len(emitted)}

    return publish(output, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("template", "export"):
        command = sub.add_parser(name)
        command.add_argument("--dataset", required=True, type=Path)
        command.add_argument("--review", required=True, type=Path)
        if name == "export":
            command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare_pose(args.dataset, args.review, getattr(args, "output", None))))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"KEYPOINT_TRAINING_BLOCKED: {exc}\n")


if __name__ == "__main__":
    main()
