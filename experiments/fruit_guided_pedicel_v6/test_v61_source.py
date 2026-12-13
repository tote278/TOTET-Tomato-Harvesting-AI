import numpy as np
from source_v61 import group_key, decode_rle, split_conflicts, crop_window


def test_filename_family_and_sealed_split():
    assert group_key("IMG_1231.JPG") == group_key("IMG_1232.JPG")
    rows = [dict(group="g", split=s) for s in ("train", "val", "test")]
    assert split_conflicts(rows) == {"g": "test"}


def test_coco_column_major():
    mask = decode_rle(dict(size=[2, 3], counts="114"))
    assert mask.tolist() == [[0, 0, 0], [1, 0, 0]]
    mask = decode_rle(dict(size=[2, 3], counts="123"))
    assert mask.tolist() == [[0, 1, 0], [1, 0, 0]]


def test_context_around_rotated_fruit():
    points = np.array([[40, 40], [44, 60], [50, 48]])
    x, y, right, bottom = crop_window(points, 100, 100)
    assert x < 40 and y < 40 and right > 50 and bottom > 60
