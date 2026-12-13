"""Import candidate RGB/COCO annotations, review them and build a V6 dataset."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CLASSES = ("fruit", "calyx", "pedicel", "supporting_branch")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
TAGS = ("elongated", "on_plant", "crowded", "occluded", "competing",
        "green_fruit", "leaf", "stem", "no_visible_pedicel")
VISIBILITY = ("visible", "occluded", "absent", "ambiguous")
PHASH_RADIUS = 6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its input directory: {name}")
    return path


def publish(destination, build):
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}.pending")
    staging.mkdir()
    try:
        result = build(staging)
        staging.rename(destination)
        return result
    except Exception:
        shutil.rmtree(staging)
        raise


def polygon(points, width, height):
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("Polygon needs at least three vertices")
    pts = [tuple(map(float, p)) for p in points]
    if pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3 or len(set(pts)) != len(pts):
        raise ValueError("Polygon has repeated/insufficient vertices")
    if not all(math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height for x, y in pts):
        raise ValueError("Polygon outside EXIF-oriented image")
    edges = list(zip(pts, pts[1:] + pts[:1]))
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)) / 2
    if area < 1:
        raise ValueError("Polygon area below one native pixel")

    def area2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def hit(a, b, c, d):
        return (max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
                and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
                and area2(a, b, c) * area2(a, b, d) <= 0
                and area2(c, d, a) * area2(c, d, b) <= 0)

    for i, (a, b) in enumerate(edges):
        if any(hit(a, b, c, d) for c, d in edges[i + 2: len(edges) - (i == 0)]):
            raise ValueError("Polygon self-intersects")
    return pts, area


def intake(args):
    source = read_json(args.source)
    for field in ("id", "url", "license", "attribution"):
        if not isinstance(source.get(field), str) or not source[field].strip():
            raise ValueError(f"Source requires {field}")
    if source["license"].strip().lower() in {"unknown", "pending", "unverified"}:
        raise ValueError("Source requires a documented license")

    def build(stage):
        (stage / "images").mkdir()
        images, issues, receipts = [], [], []
        mapping = read_json(args.mapping) if args.mapping else {}
        if set(mapping.values()) - set(CLASSES):
            raise ValueError("Class map must target the V6 schema")
        skipped = Counter()

        def add(path, objects, expected=None):
            image = rgb(path)
            if expected is not None and image.size != expected:
                raise ValueError(f"COCO dimensions differ after EXIF transpose: {path.name}")
            key = f"img-{len(images) + 1:05}"
            item = dict(id=key, image=f"images/{key}.png", original_name=path.name,
                        original_sha256=sha(path), width=image.width, height=image.height,
                        group=None, reviewer="", reviewed=False, notes="", tags=[], links=[], objects=[])
            normalized = Image.fromarray(np.asarray(image))
            normalized.save(stage / item["image"])
            item["image_sha256"] = sha(stage / item["image"])
            for ann, label in objects:
                if label not in mapping:
                    skipped[label] += 1
                    continue
                try:
                    segmentation = ann["segmentation"]
                    if ann.get("iscrowd") or not isinstance(segmentation, list) or len(segmentation) != 1:
                        raise ValueError("Expected a single polygon per noncrowd instance")
                    coords = segmentation[0]
                    if len(coords) % 2:
                        raise ValueError("Odd number of polygon coordinates")
                    points, _ = polygon(list(zip(coords[::2], coords[1::2])), image.width, image.height)
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(dict(image=key, annotation=ann["id"], error=str(exc)))
                    continue
                item["objects"].append(dict(id=f"a-{ann['id']}", label=mapping[label], points=points))
            images.append(item)

        for coco in args.coco or []:
            doc = read_json(coco)
            categories = {c["id"]: c["name"] for c in doc["categories"]}
            object_groups = defaultdict(list)
            image_ids = {i["id"] for i in doc["images"]}
            if len(image_ids) != len(doc["images"]):
                raise ValueError(f"Duplicate COCO image IDs: {coco}")
            for ann in doc["annotations"]:
                if ann["image_id"] not in image_ids:
                    raise ValueError(f"COCO annotation has no image: {ann['id']}")
                object_groups[ann["image_id"]].append((ann, categories[ann["category_id"]]))
            receipts.append(dict(name=coco.name, sha256=sha(coco)))
            for item in doc["images"]:
                add(inside(coco.parent, item["file_name"]), object_groups[item["id"]],
                    (item["width"], item["height"]))
        if args.images:
            for path in sorted(args.images.iterdir()):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    add(path, [])
        if not images:
            raise ValueError("No images imported")
        archive = dict(name=args.archive.name, sha256=sha(args.archive)) if args.archive else None
        write_json(stage / "review.json", dict(version=1, source=source, images=images))
        write_json(stage / "intake_audit.json", dict(source=source, archive=archive, coco=receipts,
                   image_count=len(images), invalid_objects=issues, unmapped_counts=dict(skipped),
                   class_map=mapping, review_status="PENDING"))

    publish(args.output.resolve(), build)


def check_review(item):
    if item["reviewed"] is not True or not item["reviewer"].strip():
        raise ValueError("Image requires a named human review")
    if set(item["tags"]) - set(TAGS):
        raise ValueError("Unknown image tag")
    by_class = defaultdict(set)
    areas = Counter()
    ids = set()
    for obj in item["objects"]:
        name, key = obj["label"], obj["id"]
        if name not in CLASSES or not key or key in ids:
            raise ValueError("Unknown class or duplicate/empty object ID")
        ids.add(key)
        by_class[name].add(key)
        obj["points"], area = polygon(obj["points"], item["width"], item["height"])
        areas[name] += area
    linked = defaultdict(set)
    visibility = Counter()
    for link in item["links"]:
        state, fruit = link["visibility"], link["fruit"]
        if state not in VISIBILITY or fruit not in by_class["fruit"] or fruit in linked["fruit"]:
            raise ValueError("Each fruit needs one visibility record")
        linked["fruit"].add(fruit)
        visibility[state] += 1
        if (state == "visible") != bool(link["pedicel"]):
            raise ValueError("A visible pedicel requires a specific instance, only clear links are accepted")
        for part in ("calyx", "pedicel"):
            key = link.get(part)
            if key:
                if key not in by_class[part] or key in linked[part]:
                    raise ValueError(f"Invalid or reused {part} ID")
                linked[part].add(key)
    if any(by_class[name] != linked[name] for name in ("fruit", "calyx", "pedicel")):
        raise ValueError("Unreviewed fruit visibility or unlinked calyx/pedicel")
    if "no_visible_pedicel" in item["tags"] and visibility["visible"]:
        raise ValueError("no_visible_pedicel tag conflicts with reviewed links")
    if not by_class["pedicel"] and "no_visible_pedicel" not in item["tags"]:
        raise ValueError("Confirm zero visible pedicels explicitly")
    return areas, visibility


def fingerprints(image):
    digest = hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode())
    digest.update(image.tobytes())
    small = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()[1:]
    bits = int("".join("1" if bit else "0" for bit in dct > np.median(dct)), 2)
    return digest.hexdigest(), bits


def official_exclusions():
    source = PROJECT / "laboro_little"
    membership = read_json(source / "annotations" / "test.json")["images"]
    names = {str(Path(i["file_name"]).name).casefold() for i in membership}
    if len(membership) != 73 or len(names) != 73:
        raise ValueError("Laboro official test list must have 73 distinct names")
    paths = {p.name.casefold(): p for p in (source / "test").rglob("*") if p.is_file()}
    if not names <= paths.keys():
        raise ValueError("Cannot resolve all 73 official-test images for exclusion")
    return names, [fingerprints(rgb(paths[name])) for name in sorted(names)]


def is_near(left, right):
    return left[0] == right[0] or (left[1] ^ right[1]).bit_count() <= PHASH_RADIUS


def partition(rows, seed, allow_unknown):
    groups = defaultdict(list)
    unknown = any(not row["group"] for row in rows)
    if unknown and not allow_unknown:
        raise ValueError("Document plant/capture groups, or explicitly allow an exploratory UNKNOWN split")
    for row in rows:
        groups[(row["source_id"], row["group"]) if row["group"] else ("", row["key"])].append(row)
    if len(groups) < 3:
        raise ValueError("Need at least three nonempty groups for train/val/test")
    labels = {obj["label"] for row in rows for obj in row["objects"]}
    if not {"fruit", "pedicel"} <= labels:
        raise ValueError("Reviewed fruit and individual pedicel polygons are required")
    sizes = dict(zip(SPLITS, (0.70, 0.15, 0.15)))
    for attempt in range(128):
        allocation = {split: [] for split in SPLITS}
        ordered = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{attempt}:{key}".encode()).digest())
        for key in ordered:
            split = min(SPLITS, key=lambda s: len(allocation[s]) / sizes[s])
            allocation[split].extend(groups[key])
        if all({o["label"] for row in subset for o in row["objects"]} == labels
               for subset in allocation.values()):
            return allocation, [name for name in CLASSES if name in labels], unknown
    raise ValueError("Could not distribute reviewed classes across all three splits under the group constraints")


def prepare(args):
    names, exclusions = official_exclusions()
    rows, rejected, receipts, seen = [], [], [], set()
    source_audit = ROOT / "evidence" / "v61_source_audit.json"
    v7 = read_json(source_audit)["images"] if source_audit.is_file() else {}
    fixed = any(read_json(path)["source"]["id"] == "roboflow-tomato-ripeness0429-v7" for path in args.review)
    if fixed and len(args.review) != 1:
        raise ValueError("Prepare the supplied v7 release independently to preserve its test split")
    if fixed and not v7:
        raise ValueError("Run source_v61.py before preparing the v7 reviewed dataset")
    group_split = {}
    split_priority = {"test": 0, "val": 1, "train": 2}
    for path in args.review:
        doc = read_json(path)
        if doc.get("annotation_contract") == "TOTET_V64":
            raise ValueError("Use revision_v64.py to preserve V6.4 split, coverage and multipart gates")
        intake_audit = path.parent / "intake_audit.json"
        original = read_json(path.parent / "review.json")
        if doc["version"] != 1 or doc["source"] != original["source"] or doc["source"] != read_json(intake_audit)["source"]:
            raise ValueError(f"Review is not bound to its intake: {path}")
        base = {item["id"]: item for item in original["images"]}
        if len(doc["images"]) != len(base) or {i["id"] for i in doc["images"]} != base.keys():
            raise ValueError("Every original image must occur once in its review")
        receipts.append(dict(review_sha256=sha(path), intake=read_json(intake_audit)))
        for item in doc["images"]:
            for key in ("id", "image", "image_sha256", "original_name", "original_sha256", "width", "height"):
                if item[key] != base[item["id"]][key]:
                    raise ValueError(f"Review changed the original {key}: {item['id']}")
            source_id = doc["source"]["id"]
            key = f"{source_id}:{item['id']}"
            if key in seen:
                raise ValueError(f"Duplicate source/image identity: {key}")
            seen.add(key)
            source_row = v7.get(item["original_name"]) if fixed else None
            if fixed and (source_row is None or source_row["sha256"] != item["original_sha256"]):
                raise ValueError(f"v7 review is not bound to the audited source: {key}")
            if source_row and item["group"]:
                declared = item["group"]
                split = source_row["split"]
                if split_priority[split] < split_priority.get(group_split.get(declared), 3):
                    group_split[declared] = split
            if source_row and source_row["exclude"]:
                rejected.append(dict(key=key, reason=source_row["exclude"]))
                continue
            image_path = inside(path.parent, item["image"])
            if sha(image_path) != item["image_sha256"]:
                raise ValueError(f"Review image bytes changed: {image_path}")
            image = rgb(image_path)
            if image.size != (item["width"], item["height"]):
                raise ValueError(f"Review image dimensions changed: {image_path}")
            fp = fingerprints(image)
            if item["original_name"].casefold() in names or any(is_near(fp, old) for old in exclusions):
                rejected.append(dict(key=key, reason="Laboro official test exclusion"))
                continue
            if args.reviewed_only and item["reviewed"] is not True:
                rejected.append(dict(key=key, reason="Pending review"))
                continue
            areas, visibility = check_review(item)
            rows.append(dict(item, key=key, source_id=source_id, fingerprint=fp, source_path=image_path,
                             polygon_area=dict(areas), visibility=dict(visibility),
                             **({"source_split": source_row["split"]} if source_row else {})))
    retained = []
    # Every retained pair must pass the same decoded-pixel and perceptual checks.
    for row in sorted(rows, key=lambda item: (split_priority.get(item.get("source_split"), 0),
                                              -len(item["objects"]), item["key"])):
        match = next((other for other in retained if is_near(row["fingerprint"], other["fingerprint"])), None)
        if match:
            rejected.append(dict(key=row["key"], reason="Duplicate candidate", retained=match["key"],
                                 phash_distance=(row["fingerprint"][1] ^ match["fingerprint"][1]).bit_count()))
        else:
            retained.append(row)
    if fixed:
        # A human-supplied group can span several filename blocks. Protect the
        # original higher-priority holdout and leave its siblings unpublished.
        dropped = [row for row in retained if row["group"]
                   and group_split[row["group"]] != row["source_split"]]
        rejected.extend(dict(key=row["key"], reason="Declared group crosses source splits") for row in dropped)
        retained = [row for row in retained if not row["group"]
                    or group_split[row["group"]] == row["source_split"]]
        allocation = {split: [row for row in retained if row["source_split"] == split] for split in SPLITS}
        classes = split_classes(allocation)
        unknown = True
    else:
        allocation, classes, unknown = partition(retained, args.seed, args.allow_unknown_groups)
    publish_dataset(args.output.resolve(), allocation, classes, receipts, rejected, args.seed, unknown)


def split_classes(allocation):
    classes = {obj["label"] for subset in allocation.values() for row in subset for obj in row["objects"]}
    if not {"fruit", "pedicel"} <= classes or any(
            {obj["label"] for row in subset for obj in row["objects"]} != classes
            for subset in allocation.values()):
        raise ValueError("Each split needs examples of every exported class including fruit and pedicel")
    return [name for name in CLASSES if name in classes]


def publish_dataset(destination, allocation, classes, receipts, rejected, seed, unknown, *,
                    annotation_mode="HUMAN_REVIEWED", variant="full_frame", metadata=None):

    def build(stage):
        records, splits = [], {}
        for split, subset in allocation.items():
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
            counts, states, tags = Counter(), Counter(), Counter()
            for row in subset:
                name = f"v6-{len(records) + 1:06}"
                image = Path("images") / split / f"{name}.png"
                label = Path("labels") / split / f"{name}.txt"
                if row.get("prepared_image_path"):
                    shutil.copyfile(row["prepared_image_path"], stage / image)
                elif "roi_xyxy" in row:
                    rgb(row["source_path"]).crop(row["roi_xyxy"]).save(stage / image)
                elif row["source_path"].suffix.lower() == ".png":
                    shutil.copyfile(row["source_path"], stage / image)
                else:
                    rgb(row["source_path"]).save(stage / image)
                lines = []
                for obj in row["objects"]:
                    if obj.get("parts") or obj.get("holes"):
                        raise ValueError("MULTIPART_OR_HOLES_QUARANTINE: YOLO requires one simple ring per instance")
                    counts[obj["label"]] += 1
                    coords = [str(round(q, 9)) for x, y in obj["points"] for q in (x / row["width"], y / row["height"])]
                    lines.append(f"{classes.index(obj['label'])} " + " ".join(coords))
                (stage / label).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
                states.update(row["visibility"])
                tags.update(row["tags"])
                clean = {k: v for k, v in row.items()
                         if k not in ("source_path", "prepared_image_path", "fingerprint", "sealed_hashes")}
                records.append(dict(clean, split=split, image=image.as_posix(), label=label.as_posix(),
                                    image_sha256=sha(stage / image),
                                    label_sha256=sha(stage / label), pixel_sha256=row["fingerprint"][0],
                                    phash=f"{row['fingerprint'][1]:016x}"))
                if any(records[-1][kind] != digest for kind, digest in row.get("sealed_hashes", {}).items()):
                    raise ValueError(f"Sealed test member changed: {row['key']}")
            splits[split] = dict(images=len(subset), objects=dict(counts), visibility=dict(states), tags=dict(tags))
        config = dict(path=str(destination), **{s: f"images/{s}" for s in SPLITS}, names=dict(enumerate(classes)))
        (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        write_json(stage / "manifest.json", dict(version=1, status="PASS", names=classes, images=records,
                   source_reviews=receipts, data_sha256=sha(stage / "data.yaml"),
                   annotation_mode=annotation_mode, variant=variant, **(metadata or {})))
        write_json(stage / "annotation_audit.json", dict(status="PASS", seed=seed, splits=splits,
                   scene_independence="UNKNOWN", groups="INCOMPLETE" if unknown else "DECLARED_GROUPS_DISJOINT",
                   official_laboro_test_exclusions_screened=73, phash_radius=PHASH_RADIUS, rejected=rejected,
                   annotation_mode=annotation_mode, variant=variant))

    publish(destination, build)
    print(destination / "annotation_audit.json")


def load_dataset(root):
    doc = read_json(root / "manifest.json")
    if doc.get("status") != "PASS" or doc.get("version") != 1 or doc["data_sha256"] != sha(root / "data.yaml"):
        raise ValueError("Dataset manifest or data.yaml verification failed")
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    if (Path(cfg["path"]).resolve() != root.resolve() or cfg["names"] != dict(enumerate(doc["names"]))
            or any(cfg[s] != f"images/{s}" for s in SPLITS)):
        raise ValueError("data.yaml paths or names differ from the manifest")
    expected = defaultdict(set)
    for row in doc["images"]:
        for kind in ("image", "label"):
            entry = inside(root, row[kind])
            if entry.parent != root / f"{kind}s" / row["split"] or entry in expected[kind]:
                raise ValueError(f"Incorrect or repeated split member: {entry}")
            expected[kind].add(entry)
            if sha(entry) != row[f"{kind}_sha256"]:
                raise ValueError(f"Dataset content changed: {entry}")
    for split in SPLITS:
        for kind in ("image", "label"):
            actual = {p.resolve() for p in (root / f"{kind}s" / split).rglob("*")
                      if p.suffix.lower() in (EXTENSIONS if kind == "image" else {".txt"}) and p.is_file()}
            wanted = {p for p in expected[kind] if p.parent.name == split}
            if not wanted or actual != wanted:
                raise ValueError(f"Unexpected or missing {kind} files for {split}")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("intake")
    ingest.add_argument("--source", required=True, type=Path)
    ingest.add_argument("--coco", nargs="+", type=Path)
    ingest.add_argument("--mapping", type=Path)
    ingest.add_argument("--images", type=Path)
    ingest.add_argument("--archive", type=Path)
    ingest.add_argument("--output", required=True, type=Path)
    build = commands.add_parser("prepare")
    build.add_argument("--review", required=True, nargs="+", type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--reviewed-only", action="store_true")
    build.add_argument("--allow-unknown-groups", action="store_true")
    args = parser.parse_args()
    if args.command == "intake" and args.coco and not args.mapping:
        parser.error("COCO import requires an explicit class map")
    try:
        (intake if args.command == "intake" else prepare)(args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"V6 dataset blocked: {exc}\n")


if __name__ == "__main__":
    main()
