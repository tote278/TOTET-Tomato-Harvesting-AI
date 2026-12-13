import copy

from association_v611 import propose, association_metrics


def rect(identifier, label, left, top, right, bottom):
    return dict(id=identifier, label=label, points=[[left, top], [right, top], [right, bottom], [left, bottom]])


def row(*objects):
    return dict(id="fixture", width=100, height=100, image_sha256="f" * 64, objects=list(objects), links=[])


def test_association_follows_sideways_attachment_and_keeps_source():
    sample = row(rect("f", "fruit", 40, 40, 60, 60), rect("c", "calyx", 35, 46, 41, 54),
                 rect("p", "pedicel", 7, 49, 35, 51))
    original = copy.deepcopy(sample)
    proposal, = propose(sample)["proposals"]
    assert (proposal["fruit"], proposal["calyx"], proposal["pedicel"]) == ("f", "c", "p")
    assert proposal["status"] == "AUTO_PROPOSED"
    assert proposal["chain"][-1][0] < proposal["chain"][0][0]
    assert sample == original


def test_refuses_gap_crossing_or_shared_pedicel():
    fruit = rect("f", "fruit", 40, 40, 60, 60)
    calyx = rect("c", "calyx", 35, 46, 41, 54)
    stem = rect("p", "pedicel", 7, 49, 35, 51)
    assert not propose(row(fruit, calyx, rect("p", "pedicel", 7, 49, 29, 51)))["proposals"]
    assert not propose(row(fruit, calyx, stem, rect("x", "pedicel", 15, 30, 17, 70)))["proposals"]
    assert not propose(row(fruit, calyx, stem, rect("other", "fruit", 9, 46, 18, 59)))["proposals"]


def test_skip_written_relationship_and_flag_missing_parts():
    sample = row(rect("f", "fruit", 40, 40, 60, 60), rect("c", "calyx", 35, 46, 41, 54))
    sample["links"] = [dict(fruit="f", calyx="c", pedicel=None, visibility="occluded")]
    report = propose(sample)
    assert not report["proposals"] and not report["training_candidate"]
    assert "MISSING_PEDICEL" in report["flags"]


def test_independent_metrics_include_abstention_and_wrong_link():
    labels = [dict(fruit="a", calyx="ca", pedicel="pa", visibility="visible"),
              dict(fruit="b", calyx="cb", pedicel="pb", visibility="visible"),
              dict(fruit="c", calyx="cc", pedicel="pc", visibility="visible"),
              dict(fruit="d", calyx=None, pedicel=None, visibility="occluded")]
    values = association_metrics([(labels, [labels[0], dict(labels[1], pedicel="wrong")])])
    assert values["precision"] == .5
    assert values["coverage"] == 2 / 3
    assert values["wrong_pair_rate"] == .5
    assert values["refusal_rate"] == .5
