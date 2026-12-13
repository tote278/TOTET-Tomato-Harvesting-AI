"""Synthetic pose rows exercise the interface. The numbers are not field annotations."""

import copy

import pytest
from PIL import Image
import yaml

import data_v6 as data
from pose_v6 import make_template, pose_rows, prepare_pose


def frame():
    return {
        "key": "synthetic:one", "width": 100, "height": 100, "reviewed": True, "reviewer": "fixture",
        "tags": [], "image_sha256": "a" * 64,
        "objects": [
            {"id": "fruit-1", "label": "fruit", "points": [[40, 40], [60, 40], [60, 80], [40, 80]]},
            {"id": "stem-1", "label": "pedicel", "points": [[40, 41], [16, 10], [18, 10], [45, 41]]},
        ],
        "links": [{"fruit": "fruit-1", "pedicel": "stem-1", "visibility": "visible"}],
    }


def review():
    item = make_template(frame())
    item.update(reviewer="human fixture", reviewed=True)
    points = item["instances"][0]["keypoints"]
    points.update(P3={"v": 0, "xy": None}, P1={"v": 2, "xy": [18, 10]},
                  P2={"v": 1, "xy": [41, 40], "evidence": "fixture partial attachment"})
    return item


def test_named_order_visibility_and_pose_box_extends_past_flesh():
    row = list(map(float, pose_rows(frame(), review())[0].split()))
    assert row[0] == 0
    assert row[1:5] == pytest.approx([.39, .45, .42, .70])
    assert row[5:] == pytest.approx([.18, .1, 2, .41, .40, 1, 0, 0, 0])


@pytest.mark.parametrize("mutation", ["draft", "wrong_owner", "missing_fruit", "duplicate",
                                       "stale", "unlocalizable", "outside", "nan", "missing_note"])
def test_blocks_unreviewed_or_invalid(mutation):
    item = review()
    point = item["instances"][0]["keypoints"]["P2"]
    if mutation == "draft":
        item["reviewed"] = False
    elif mutation == "wrong_owner":
        item["instances"][0]["pedicel_id"] = "neighbour"
    elif mutation == "missing_fruit":
        item["instances"].clear()
    elif mutation == "duplicate":
        item["instances"].append(copy.deepcopy(item["instances"][0]))
    elif mutation == "stale":
        item["image_sha256"] = "b" * 64
    elif mutation == "unlocalizable":
        point["v"] = 0
    elif mutation == "missing_note":
        del point["evidence"]
    else:
        point["xy"] = [100 if mutation == "outside" else float("nan"), 15]
    with pytest.raises(ValueError):
        pose_rows(frame(), item)


def test_export_preserves_frozen_split_and_blocks_drafts(tmp_path):
    dataset, output = tmp_path / "seg data", tmp_path / "pose data"
    dataset.mkdir()
    rows = []
    cfg = dict(path=str(dataset), names={0: "fruit", 1: "pedicel"})
    for split in data.SPLITS:
        cfg[split] = f"images/{split}"
        image = dataset / "images" / split / "example.png"
        label = dataset / "labels" / split / "example.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        Image.new("RGB", (100, 100)).save(image)
        label.write_text("0 .4 .4 .6 .4 .6 .8 .4 .8\n1 .4 .41 .16 .1 .18 .1 .45 .41\n")
        rows.append(dict(frame(), key=f"fixture:{split}", split=split, image_sha256=data.sha(image),
                         image=image.relative_to(dataset).as_posix(), label=label.relative_to(dataset).as_posix(),
                         label_sha256=data.sha(label)))
    (dataset / "data.yaml").write_text(yaml.safe_dump(cfg))
    data.write_json(dataset / "manifest.json", dict(images=rows, status="PASS", version=1,
                    names=["fruit", "pedicel"], data_sha256=data.sha(dataset / "data.yaml")))
    path = tmp_path / "draft.json"
    assert prepare_pose(dataset, path)["status"] == "DRAFT"
    with pytest.raises(ValueError, match="KEYPOINT_TRAINING_BLOCKED"):
        prepare_pose(dataset, path, output)
    assert not output.exists()
    doc = data.read_json(path)
    for row in doc["images"]:
        row.update(reviewed=True, reviewer="human fixture")
        row["instances"][0]["keypoints"] = copy.deepcopy(review()["instances"][0]["keypoints"])
        row["instances"][0]["keypoints"]["P3"] = {"v": 2, "xy": [50, 77]}
    data.write_json(path, doc)
    assert prepare_pose(dataset, path, output)["images"] == 3
    assert yaml.safe_load((output / "data.yaml").read_text())["kpt_shape"] == [3, 3]
    for split in data.SPLITS:
        numbers = (output / "labels" / split / "example.txt").read_text().split()
        assert len(numbers) == 14
        assert list(map(float, numbers[-3:])) == [.5, .77, 2]
    with pytest.raises(ValueError, match="already exists"):
        prepare_pose(dataset, path, output)
