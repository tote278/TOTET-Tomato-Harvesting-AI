import pytest

import active_learning_v62
from active_learning_v62 import development_windows, select_review_queue


@pytest.mark.parametrize("collision", ("source_split", "group", "original_sha256"))
def test_training_pool_refuses_cross_variant_holdout_before_reading_candidate_files(monkeypatch, collision):
    parent = dict(key="parent", split="train", source_split="train", group="dev", original_sha256="dev-sha")
    held_out = dict(key="holdout", split="test", source_split="test", group="held", original_sha256="held-sha")
    parent[collision] = held_out[collision]
    def unexpected_files(*args):
        pytest.fail("Should detect cross-variant holdout membership before reading candidate files")
    monkeypatch.setattr(active_learning_v62, "train_candidates", unexpected_files)
    with pytest.raises(ValueError, match="Holdout membership"):
        list(development_windows({"images": [parent]}, {"images": [held_out]}, None, {}, {}, None))


def test_queue_prioritizes_geometry_and_unresolved_links_across_distinct_groups():
    def item(key, score, group, link=None, flags=()):
        return dict(id=key, ranking_score=score, group=group, source_link=link, flags=flags), None

    entries = [
        item("framing-only", 8, "g1", "proposed"),
        item("unresolved-same-group", 7, "g2"),
        item("unresolved-distinct", 6, "g3"),
        item("curved", 1, "g2", "proposed", ("CURVED_PEDICEL_OUTLINE",)),
    ]
    assert [row["id"] for row, _ in select_review_queue(entries, 2)] == ["curved", "unresolved-distinct"]
    assert len(select_review_queue(entries, 4)) == 4
