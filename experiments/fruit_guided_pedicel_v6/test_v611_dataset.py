from argparse import Namespace

import pytest

from active_learning_v611 import train_candidates
from data_v6 import sha
from data_v611 import allocate_groups
from pipeline_v6 import RUNS, full_run
from data_v611 import dataset_location


def test_group_allocation_is_deterministic():
    rows = [dict(group=group, review_image_id=f"{group}-{i}")
            for group in ("first", "second", "third", "fourth") for i in range(5)]
    screened = {row["review_image_id"] for row in rows if row["review_image_id"].endswith("-0")}
    allocation = allocate_groups(rows, screened)
    assert allocation == allocate_groups(list(reversed(rows)), screened)
    assert set(allocation.values()) == {"train", "val"}


def test_active_learning_reads_only_train_paths(tmp_path):
    def record(name, split, source_split, group):
        return dict(review_image_id=name, split=split, source_split=source_split, group=group,
                    image=f"images/{split}/{name}.png", label=f"labels/{split}/{name}.txt", reviewed=False)

    train = record("development", "train", "val", "a")
    manifest = dict(images=[train, record("validation", "val", "train", "b"),
                            record("test", "test", "test", "c")])
    source = {"development": {"split": "val"}}
    for kind in ("image", "label"):
        path = tmp_path / train[kind]
        path.parent.mkdir(parents=True)
        path.write_text("fixture")
        train[f"{kind}_sha256"] = sha(path)
    assert [row["review_image_id"] for row, _, _ in train_candidates(tmp_path, manifest, source, {})] == ["development"]
    assert not list(train_candidates(tmp_path, manifest, source, {"development"}))
    train["group"] = "c"
    with pytest.raises(ValueError, match="Holdout"):
        list(train_candidates(tmp_path, manifest, source, {}))
    train["group"] = "a"
    train["image"] = "images/test/test.png"
    with pytest.raises(ValueError, match="path/digest mismatch"):
        list(train_candidates(tmp_path, manifest, source, {}))


def test_experiment_switch_and_full_run_revision_are_bound():
    dataset = dataset_location("auto", "roi", "r2")
    manifest = dict(annotation_mode="AUTO_ASSISTED", variant="roi", v611_gate="PASS", v611_revision="r2")
    args = Namespace(experimental_source=False, experimental_auto_assisted=True)
    assert full_run(args, dataset, manifest) == RUNS / "v611-auto-roi-r2"
    args.experimental_auto_assisted = False
    with pytest.raises(ValueError, match="experimental-auto-assisted"):
        full_run(args, dataset, manifest)
