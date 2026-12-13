from copy import deepcopy
import pytest
from refinement_v64 import completion_errors, yolo_row, proposals_2d, split_outline, fragment_groups
from data_v6 import read_json, sha
from refinement_v64 import ROOT, BACKUP, BACKUP_SHA
from smoke_v64 import check_dataset


def example():
    objects = []
    for i, (label, box) in enumerate([("fruit",(2,10,18,29)), ("calyx",(5,7,13,11)), ("pedicel",(7,1,11,7))]):
        a,b,c,d = box
        objects.append(dict(id=str(i), label=label, points=[[a,b],[c,b],[c,d],[a,d]],
                            review_decision="accepted", reviewed_by="TOTET"))
    return dict(id="f", width=32, height=32, image_sha256="sha", tags=[], reviewer="TOTET",
                objects=objects, reviewed=True, links=[dict(fruit="0", calyx="1", pedicel="2",
                visibility="visible", status="HUMAN_VERIFIED", verified_by="TOTET")])


def test_multipart_quarantine_and_roundtrip():
    row = example()
    assert yolo_row(row["objects"][0],32,32).startswith("0 ")
    row["objects"][0]["parts"] = [row["objects"][0]["points"], [[0,0],[1,0],[1,1]]]
    with pytest.raises(ValueError, match="MULTIPART"):
        yolo_row(row["objects"][0],32,32)


def test_completion_preserves_human_decisions():
    row = example()
    before = deepcopy(row)
    assert completion_errors(row) == []
    assert before == row
    row["links"].clear()
    assert completion_errors(row)
    row = example()
    del row["objects"][0]["review_decision"]
    assert completion_errors(row)
    row = example()
    row["links"][0]["pedicel_completeness"] = "visible_unannotated"
    assert completion_errors(row)


def test_association_suggestion_has_no_geometry_authority():
    row = example()
    assert not proposals_2d(row)["proposals"]
    row["links"] = []
    result = proposals_2d(row)
    p, = result["proposals"]
    assert p["status"] == "AUTO_PROPOSED" and p["cut_geometry_validity"] == "UNVERIFIED"
    assert row["links"] == []


def test_split_at_vertices_preserves_outline_and_rejects_degenerate_split():
    r=example()
    parts=split_outline(r,"0",[0,2])
    assert len(parts)==2 and all(len(p)==3 for p in parts)
    with pytest.raises(ValueError):
        split_outline(r,"0",[0,1])


def test_operator_missing_pedicel_cannot_turn_into_a_negative():
    row=example()
    row["objects"]=row["objects"][:2]
    row["links"][0].update(pedicel=None,visibility="absent")
    row["tags"]=["no_visible_pedicel"]
    row["coverage_rechecked_by"]="TOTET"
    row["notes"]="Không sử dụng làm mẫu âm cho lớp cuống."
    assert "VISIBLE_PEDICEL_UNANNOTATED" in completion_errors(row)


def test_real_snapshot_split_and_verification_gates():
    revision=ROOT/"dataset_v64_r3"
    m=read_json(revision/"manifest.json")
    assert m["source_review_sha256"]==sha(BACKUP)==BACKUP_SHA
    assert len(m["heldout_24_reviewed"])==4 and not m["touched_sealed"]
    assert len(m["seed_rows_identical"])==10
    assert not m["leakage"]["parent_conflicts"]
    assert not m["leakage"]["cross_split_conflicts"]
    source={r["id"]:r for r in read_json(BACKUP)["images"]}
    eligible=read_json(revision/"human_verified.json")["images"]
    assert len(eligible)==8 and all(source[r["id"]]==r for r in eligible)
    assert fragment_groups(source["img-00336"])==[["a-87","a-88","a-89","a-90"]]
    assert m["selected"]==[]
    with pytest.raises(ValueError,match="BLOCKED"): check_dataset(revision)


