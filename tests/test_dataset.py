import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def api():
    import dataset
    return dataset


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    (root / "annotations").mkdir(parents=True)
    categories = [{"id": 20, "name": "l_green"}, {"id": 9, "name": "l_fully_ripened"},
                  {"id": 42, "name": "l_half_ripened"}]
    for split, n in [("train", 10), ("test", 2)]:
        (root / split).mkdir()
        images, annotations = [], []
        for i in range(n):
            name = f"sample_{split}_{i}.png"
            Image.new("RGB", (100, 80), (i * 17, 20 if split == "train" else 90, 30)).save(root / split / name)
            images.append(dict(id=i, file_name=name, width=100, height=80, sequence_id=f"{split}_{i // 2}"))
            annotations.append(dict(id=i, image_id=i, category_id=[9, 42, 20][i % 3], bbox=[10, 20, 40, 20], iscrowd=0))
        (root / "annotations" / f"{split}.json").write_text(json.dumps(dict(categories=categories, images=images, annotations=annotations)), encoding="utf-8")
    return root


def change_json(source, fn, split="train"):
    path = source / "annotations" / f"{split}.json"
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data))


def test_mapping_by_name_with_noncontiguous_ids():
    cats = [{"id": 80, "name": "l_green"}, {"id": 7, "name": "l_fully_ripened"}, {"id": 35, "name": "l_half_ripened"}]
    assert api().category_mapping(cats) == {7: 0, 35: 1, 80: 2}


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="categor"):
        api().category_mapping([{"id": 1, "name": "leaf"}])


def test_bbox_conversion():
    assert api().bbox_to_yolo([10, 20, 40, 20], 100, 80) == pytest.approx((.3, .375, .4, .25))


@pytest.mark.parametrize("box", [[-1, 0, 2, 2], [0, 0, 0, 2], [90, 0, 20, 2], [0, 0, float("nan"), 2], [0, 0, 2]])
def test_invalid_bbox_fails(box):
    with pytest.raises(ValueError, match="bbox"):
        api().bbox_to_yolo(box, 100, 80)


def test_prepare_pairing_yaml_groups_and_seed(source, tmp_path):
    out = tmp_path / "yolo"
    report = api().prepare_dataset(source, out)
    assert {s: report["splits"][s]["images"] for s in ["train", "val", "test"]} == dict(train=8, val=2, test=2)
    config = yaml.safe_load((out / "data.yaml").read_text())
    assert Path(config["path"]).is_absolute()
    assert config["names"] == {0: "l_fully_ripened", 1: "l_half_ripened", 2: "l_green"}
    assert api().validate_dataset(out / "data.yaml")["status"] == "PASS"
    manifest = json.loads((out / "manifest.json").read_text())
    train_groups = {r["group"] for r in manifest["images"] if r["split"] == "train"}
    val_groups = {r["group"] for r in manifest["images"] if r["split"] == "val"}
    assert train_groups.isdisjoint(val_groups)
    api().prepare_dataset(source, tmp_path / "yolo2")
    other = json.loads((tmp_path / "yolo2/manifest.json").read_text())
    assert [(r["source"], r["split"]) for r in manifest["images"]] == [(r["source"], r["split"]) for r in other["images"]]
    assert len(list((out / "previews").glob("*.jpg"))) == 3


@pytest.mark.parametrize("mutation,match", [
    (lambda d: d["annotations"][0].update(category_id=999), "category"),
    (lambda d: d["annotations"][0].update(image_id=999), "image"),
    (lambda d: d["annotations"][0].update(bbox=[0, 0, -2, 4]), "bbox"),
    (lambda d: d["images"][0].update(file_name="../escape.png"), "path"),
    (lambda d: d["images"][0].update(width=99), "dimension"),
    (lambda d: d["annotations"][0].update(iscrowd=1), "iscrowd"),
])
def test_malformed_source_fails(source, mutation, match):
    change_json(source, mutation)
    with pytest.raises(ValueError, match=match):
        api().inspect_source(source)


def test_corrupt_image_fails(source):
    (source / "train/sample_train_0.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="image"):
        api().inspect_source(source)


def test_orphan_image_fails(source):
    Image.new("RGB", (10, 10)).save(source / "train/orphan.png")
    with pytest.raises(ValueError, match="unreferenced"):
        api().inspect_source(source)


def test_exact_pixel_leakage_fails(source, tmp_path):
    Image.open(source / "train/sample_train_0.png").save(source / "test/sample_test_0.png")
    with pytest.raises(ValueError, match="[Ll]eakage|duplicate"):
        api().prepare_dataset(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_exif_normalized_before_labels(source, tmp_path):
    old = source / "train/sample_train_0.png"
    old.unlink()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 100), (55, 66, 77)).save(source / "train/rotated.jpg", exif=exif)
    change_json(source, lambda d: d["images"][0].update(file_name="rotated.jpg"))
    api().prepare_dataset(source, tmp_path / "out")
    path = next((tmp_path / "out/images").rglob("*rotated.png"))
    with Image.open(path) as im:
        assert im.size == (100, 80)
        assert im.getexif().get(274, 1) == 1


@pytest.mark.parametrize("kind", ["missing_label", "bad_label", "orphan_label", "yaml", "valid_but_changed_label", "missing_test_image"])
def test_validator_detects_tampering(source, tmp_path, kind):
    out = tmp_path / "out"
    api().prepare_dataset(source, out)
    label = next((out / "labels/train").glob("*.txt"))
    if kind == "missing_label": label.unlink()
    elif kind == "bad_label": label.write_text("0 0.99 0.5 0.5 0.5\n")
    elif kind == "valid_but_changed_label": label.write_text("0 0.5 0.5 0.2 0.2\n")
    elif kind == "orphan_label": (label.parent / "ghost.txt").write_text("")
    elif kind == "missing_test_image": next((out / "images/test").glob("*.*")).unlink()
    else: (out / "data.yaml").write_text("names: [wrong]\n")
    with pytest.raises(ValueError):
        api().validate_dataset(out / "data.yaml")


def test_output_not_overwritten(source, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    with pytest.raises((ValueError, FileExistsError)):
        api().prepare_dataset(source, out)
    assert (out / "keep.txt").read_text() == "keep"


def test_missing_source_image_fails(source):
    (source / "train/sample_train_0.png").unlink()
    with pytest.raises(ValueError, match="image path"):
        api().inspect_source(source)


def test_negative_images_have_empty_label_files(source, tmp_path):
    change_json(source, lambda d: d.update(annotations=[a for a in d["annotations"] if a["image_id"] != 0]))
    out = tmp_path / "out"
    api().prepare_dataset(source, out)
    label = next((out / "labels").rglob("*sample_train_0.txt"))
    assert label.read_text() == ""
    assert api().validate_dataset(out / "data.yaml")["status"] == "PASS"


def test_validator_checks_bbox_even_if_manifest_hash_matches(source, tmp_path):
    out = tmp_path / "out"
    api().prepare_dataset(source, out)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["images"][0]
    label = out / entry["label"]
    label.write_text("0 0.99 0.5 0.5 0.5\n")
    entry["label_sha256"] = api().file_hash(label)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="bbox"):
        api().validate_dataset(out / "data.yaml")


@pytest.mark.parametrize("field", ["categories", "images", "annotations"])
def test_malformed_json_entries_fail_clearly(source, field):
    change_json(source, lambda d: d[field].__setitem__(0, None))
    with pytest.raises(ValueError, match="object"):
        api().inspect_source(source)
