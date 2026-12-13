import argparse

import numpy as np
from PIL import Image
import pytest

import data_v6 as data
from metrics_v6 import binary_mask, centerline_f1, match, scores


def test_polygon_rejects_nonzero_area_crossing():
    with pytest.raises(ValueError, match="self-intersects"):
        data.polygon([[0, 0], [10, 10], [0, 10], [9, 0]], 20, 20)


def test_review_rejects_shared_pedicel():
    shape = [[1, 1], [9, 1], [9, 5], [1, 5]]
    row = dict(reviewed=True, reviewer="Fixture", tags=[], width=32, height=32,
               objects=[dict(id=key, label=label, points=shape)
                        for key, label in (("f1", "fruit"), ("f2", "fruit"), ("p1", "pedicel"))],
               links=[dict(fruit=f, pedicel="p1", visibility="visible") for f in ("f1", "f2")])
    with pytest.raises(ValueError, match="reused pedicel"):
        data.check_review(row)


def test_intake_normalizes_exif(tmp_path):
    source = tmp_path / "source.json"
    data.write_json(source, dict(id="fixture", attribution="Fixture", url="urn:fixture", license="CC0"))
    inputs = tmp_path / "images"
    inputs.mkdir()
    image = Image.new("RGB", (21, 42), "red")
    exif = image.getexif()
    exif[274] = 6
    image.save(inputs / "rotated.jpg", exif=exif)
    output = tmp_path / "intake"
    data.intake(argparse.Namespace(source=source, mapping=None, coco=[], images=inputs, archive=None,
                                  output=output))
    item = data.read_json(output / "review.json")["images"][0]
    assert (item["width"], item["height"]) == (42, 21)
    with Image.open(output / item["image"]) as normalized:
        assert normalized.getexif().get(274) is None


def test_prepare_groups_deduplicates_and_rejects_mutation(tmp_path, monkeypatch):
    inputs = tmp_path / "images"
    inputs.mkdir()
    rng = np.random.default_rng(42)
    for index in range(7):
        image = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        Image.fromarray(image).save(inputs / f"{index}.png")
    (inputs / "duplicate.png").write_bytes((inputs / "1.png").read_bytes())
    shape = [[10, 10], [28, 10], [28, 24], [10, 24]]
    source = tmp_path / "source.json"
    data.write_json(source, dict(id="fixture", attribution="Fixture", url="urn:fixture", license="CC0"))
    intake = tmp_path / "candidate"
    data.intake(argparse.Namespace(source=source, mapping=None, coco=[], images=inputs, archive=None,
                                  output=intake))
    review = data.read_json(intake / "review.json")
    for i, row in enumerate(review["images"]):
        row.update(reviewer="Test fixture", reviewed=True, group=str(i // 2),
                   links=[dict(fruit="f", pedicel="p", calyx=None, visibility="visible")],
                   objects=[dict(id="f", label="fruit", points=shape),
                            dict(id="p", label="pedicel", points=[[18, 4], [21, 4], [20, 11]])])
    review_path = intake / "reviewed.json"
    data.write_json(review_path, review)
    path = tmp_path / "prepared"
    monkeypatch.setattr(data, "official_exclusions", lambda: ({"0.png"}, []))
    opts = argparse.Namespace(review=[review_path], output=path, seed=42, allow_unknown_groups=False,
                              reviewed_only=False)
    data.prepare(opts)
    manifest = data.load_dataset(path)
    assert len(manifest["images"]) == 6
    assert {r["split"] for r in manifest["images"]} == set(data.SPLITS)
    assert {r["reason"] for r in data.read_json(path / "annotation_audit.json")["rejected"]} == {
        "Duplicate candidate", "Laboro official test exclusion"}
    groups = {}
    for row in manifest["images"]:
        assert groups.setdefault(row["group"], row["split"]) == row["split"]
    with pytest.raises(ValueError, match="already exists"):
        data.prepare(opts)
    (path / manifest["images"][0]["label"]).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        data.load_dataset(path)


def test_pedicel_mask_and_centerline():
    a = binary_mask([[2, 2], [2, 15], [4, 15], [4, 2]], 40, 40)
    b = binary_mask([[20, 2], [20, 15], [22, 15], [22, 2]], 40, 40)
    assert scores(a, a) == (1.0, 1.0)
    assert centerline_f1(a, a) == 1.0
    assert centerline_f1(a, b) == 0.0
    assert sorted(match([a, b], [b, a])) == [(0, 1), (1, 0)]
