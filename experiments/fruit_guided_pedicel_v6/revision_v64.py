"""Build a new, immutable native annotation revision from a TOTET review export."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from html import escape
from itertools import combinations
from pathlib import Path
import shutil
import yaml

from PIL import Image, ImageDraw
from association_v611 import BASELINE, REVIEW, propose
from checkpoints_v62 import CHECKPOINTS
from data_v6 import check_review, fingerprints, is_near, polygon, publish, read_json, rgb, sha, write_json
from refinement_v64 import BACKUP, BACKUP_SHA, PROGRESS, ROOT, completion_errors, fragment_groups, protected, proposals_2d, rings, yolo_row

EVID = ROOT / "evidence"
IDENTITY = ("image","original_name","original_sha256","image_sha256","width","height")
MISSING = ("MISSING_CALYX","MISSING_PEDICEL","POSSIBLE_INCOMPLETE_COVERAGE")


def r2_membership():
    split_by_id, parents, manifests = defaultdict(dict), defaultdict(set), {}
    collisions = []
    for file in sorted(ROOT.glob("dataset_v611_*_r2/manifest.json")):
        manifests[file.parent.name] = sha(file)
        rows = read_json(file)["images"]
        for r in rows:
            split_by_id[r["review_image_id"]][file.parent.name] = r["split"]
            parents[r.get("parent_key",r["key"])].add(r["split"])
        for a,b in combinations(rows,2):
            if a["split"] == b["split"]:
                continue
            reasons = [k for k in ("image_sha256","original_sha256","pixel_sha256","group") if a[k]==b[k]]
            if (int(a["phash"],16)^int(b["phash"],16)).bit_count()<=6:
                reasons.append("pHash<=6")
            if reasons:
                collisions.append([file.parent.name,a["key"],b["key"],reasons])
    return split_by_id,dict(manifests=manifests,cross_split_conflicts=collisions,
        parent_conflicts={k:sorted(v) for k,v in parents.items() if len(v)>1})


def reviewed_flags(row):
    notes=row["notes"].lower()
    flags=[]
    if any(word in notes for word in ("thiếu nhãn","thiếu polygon","chưa được gán","thiếu annotation","chưa gán nhãn")):
        flags.append("OPERATOR_MISSING_LABEL")
    if any(word in notes for word in ("chia mảnh","chia thành","cùng một quả","gộp instance")):
        flags.append("POSSIBLE_FRAGMENTS")
    if "che khuất" in notes or "che ngang" in notes: flags.append("OCCLUSION")
    if "vượt biên" in notes or "ngoài khung" in notes: flags.append("FRAME_EDGE")
    return flags


def compare(row,source,old,refs,issues):
    raw = dict(source,links=[])
    replay = propose(raw,issues)
    fresh = proposals_2d(raw,issues)
    result=[]
    for ref in refs:
        item=dict(fruit=ref["fruit"],reference=ref)
        for key,data in (("archived",old),("old",replay),("new",fresh)):
            candidate=next((p for p in data["proposals"] if p["fruit"]==ref["fruit"]),None)
            item[key] = "refused" if candidate is None else ("correct" if ref["visibility"]=="visible" and
                       all(candidate[p]==ref.get(p) for p in ("calyx","pedicel")) else "wrong")
        result.append(item)
    return result


def preview(stage,row,groups):
    image=rgb(REVIEW/row["image"]).resize((360,360))
    tiles=[]
    for after in (False,True):
        tile=image.copy()
        draw=ImageDraw.Draw(tile)
        for j,o in enumerate([o for o in row["objects"] if o["id"] in groups]):
            points=[(x*360/row["width"],y*360/row["height"]) for x,y in o["points"]]
            draw.line(points+[points[0]],fill="#00eac9" if after else ["yellow","orange","red","cyan"][j%4],width=3)
        tiles.append(tile)
    image=Image.new("RGB",(720,360));image.paste(tiles[0]);image.paste(tiles[1],(360,0))
    image.save(stage/(row["id"]+".jpg"),quality=86)


def build(stage,path):
    base,review=read_json(BASELINE),read_json(path)
    src={r["id"]:r for r in base["images"]}
    if review["version"]!=1 or review["source"]!=base["source"] or len(review["images"])!=len(src) or {r["id"] for r in review["images"]}!=set(src):
        raise ValueError("Review schema, source or image membership mismatch")
    audits=read_json(EVID/"v61_source_audit.json")["images"]
    old=read_json(EVID/"v611_association.json")["images"]
    plan=read_json(EVID/"v611_training_datasets_r2.json")
    seed=read_json(EVID/"v611_seed10_operator_completion.json")
    seeds={r["id"]:r for r in seed["images"]}
    memberships,leak=r2_membership()
    frozen={k:spec.sha256 for k,spec in CHECKPOINTS.items() if spec.validate()}
    counts=Counter(); evidence=[]; native=[]; admitted=[]; held=[]; cards=[]
    seed_rows={r["id"]:r for r in read_json(REVIEW/"reviewed_seed10.json")["images"]}
    missing_counts=Counter(); seed_unchanged=[]
    sessions=defaultdict(set)
    for row in review["images"]:
        if row.get("group"):
            sessions[row["group"]].add(audits[src[row["id"]]["original_name"]]["split"])
    historical={row["id"] for row in read_json(BACKUP)["images"] if row.get("reviewer")}
    for r in review["images"]:
        key=r["id"]; source=src[key]; audit=audits[r["original_name"]]
        if any(r[k]!=source[k] for k in IDENTITY): raise ValueError("Identity mismatch "+key)
        split=audit["split"]
        touched=r!=source
        counts.update({k:int(r.get(k) is True) for k in (*PROGRESS,"reviewed")})
        if split=="test":
            if touched: held.append(key)
            continue
        missing_counts.update(f for f in old[key]["flags"] if f in MISSING)
        if not touched: continue
        if key in seeds and r==seed_rows[key]: seed_unchanged.append(key)
        counts["touched"]+=1
        file=REVIEW/r["image"]
        fp=fingerprints(rgb(file))
        if sha(file)!=r["image_sha256"] or tuple(audit["fingerprint"])!=fp: raise ValueError("RGB or file SHA mismatch "+key)
        geom=[]
        seen=set()
        for obj in r["objects"]:
            if obj["id"] in seen: geom.append("DUPLICATE_INSTANCE")
            seen.add(obj["id"])
            for ring in rings(obj):
                try: polygon(ring,r["width"],r["height"])
                except ValueError as exc: geom.append(f"{obj['id']} {exc}")
        labels={o["id"]:o["label"] for o in r["objects"]}
        for link in r["links"]:
            if any(labels.get(link[k])!=k for k in ("fruit","calyx","pedicel") if link.get(k)): geom.append("INVALID_LINK_ID")
        op=reviewed_flags(r); flags=old[key]["flags"]
        row_errors=completion_errors(r)
        schema=not row_errors and all(r.get(k) is True for k in PROGRESS) and r["reviewed"]
        legacy=False
        try: check_review(deepcopy(r));legacy=True
        except ValueError: pass
        reasons=list(geom)
        if not schema: reasons.append("INCOMPLETE_VERIFICATION")
        # Missing coverage is resolved only by an explicit re-check after editing labels.
        if ("OPERATOR_MISSING_LABEL" in op or any(f in flags for f in MISSING)) and not r.get("coverage_rechecked_by"):
            reasons.append("COVERAGE_REVIEW_REQUIRED")
        notes=r["notes"].lower()
        conflict=any(l.get("status")=="HUMAN_VERIFIED" and l["visibility"]=="visible" for l in r["links"]) and any(
            s in notes for s in ("không gán cuống riêng","chưa xác nhận được đường nối liên tục"))
        if conflict: reasons.append("OPERATOR_NOTE_LINK_DISAGREEMENT")
        if audit.get("issues") and not r.get("coverage_rechecked_by"): reasons.append("SOURCE_OBJECTS_OMITTED")
        if not reasons: native.append(r)
        yolo=[]
        if schema:
            for obj in r["objects"]:
                try: yolo.append(yolo_row(obj,r["width"],r["height"]))
                except ValueError as exc: reasons.append(str(exc))
        usable=not reasons
        groups=fragment_groups(source) if key not in protected() else []
        split_reasons=[]
        if key in protected(): split_reasons.append("INDEPENDENT_COHORT")
        if r.get("group") and len(sessions[r["group"]])>1: split_reasons.append("PLANT_SESSION_OVERLAP")
        if split=="val" and key in historical and key not in protected(): split_reasons.append("VALIDATION_USED_FOR_DEVELOPMENT")
        if audit["group"] in plan["protected_test_groups"]: split_reasons.append("SEALED_TEST_GROUP")
        allocation=plan["development_groups"].get(audit["group"])
        if allocation!=split or any(s!=split for s in memberships[key].values()): split_reasons.append("SOURCE_R2_SPLIT_INCOMPATIBLE_OR_UNASSIGNED")
        split_reasons.extend(audit["exclude"])
        duplicate=[]
        for other in audits.values():
            if other["split"]==split: continue
            if (r["original_sha256"]==other["sha256"] or is_near(fp,other["fingerprint"])
                    or (r.get("group") and r["group"]==other.get("group"))):
                duplicate.append(other["export_name"])
        if duplicate: split_reasons.append("CROSS_SPLIT_FINGERPRINT_OR_GROUP")
        if usable and not split_reasons:
            dest=stage/"labels"/split;dest.mkdir(parents=True,exist_ok=True)
            image=stage/"images"/split/(key+".png");image.parent.mkdir(parents=True,exist_ok=True)
            label=dest/(key+".txt")
            label.write_text("\n".join(yolo)+"\n",encoding="utf-8");shutil.copyfile(file,image)
            admitted.append(dict(id=key,split=split,image=image.relative_to(stage).as_posix(),
                                 label=label.relative_to(stage).as_posix(),image_sha256=sha(image),label_sha256=sha(label),
                                 classes=sorted(set(labels.values())),group=audit["group"]))
        comparisons=[]
        if key in historical and key not in protected() and not conflict:
            refs=[l for l in r["links"] if l.get("status")=="HUMAN_VERIFIED" and l.get("verified_by") and l["visibility"]!="ambiguous"]
            if key in seeds:
                refs=[d["recorded"] for d in seeds[key]["decisions"] if d["reference_kind"]=="RECORDED_TRIPLE_WITH_ACCEPTED_POLYGONS"]
            comparisons=compare(r,source,old[key],refs,audit.get("issues",[]))
        evidence.append(dict(id=key,name=audit["original"],source_split=split,r2=memberships[key],group=audit["group"],
             independent=key in protected(),progress={k:r.get(k) for k in PROGRESS},legacy_schema=legacy,
             verified_schema=bool(schema),native_yolo_eligible=usable,errors=row_errors,quarantine=reasons,
             partition_exclusions=split_reasons,duplicate_candidates=duplicate,source_flags=flags,operator_flags=op,
             notes=r["notes"],links=r["links"],accepted_polygons=sum(o.get("review_decision")=="accepted" for o in r["objects"]),
             fragment_candidates=groups,note_link_conflict=conflict,comparisons=comparisons))
        # A development preview of a proposed merge only. Never alter the verified export.
        if audit["original"]=="IMG_2264.JPG" and key not in protected():
            preview(stage,r,{"a-87","a-88","a-89","a-90"});cards.append(f'<h2>{escape(audit["original"])}</h2><img width="720" src="{key}.jpg"><p>Trái: bốn ID nguồn. Phải: đề xuất một ID, bốn mảnh quan sát. Chờ TOTET quyết định.</p>')
    write_json(stage/"human_verified.json",dict(version=1,source=review["source"],images=native))
    stats={mode:dict(Counter(d[mode] for e in evidence for d in e["comparisons"])) for mode in ("archived","old","new")}
    for e in evidence:
        if e["comparisons"] and not e["independent"]:
            cards.append(f'<p><a href="http://127.0.0.1:8798/review-v64?image={e["id"]}">{escape(e["name"])}</a> · '+", ".join(d["fruit"]+" "+d["old"]+" → "+d["new"] for d in e["comparisons"])+"</p>")
    (stage/"gallery.html").write_text('<!doctype html><meta charset="utf-8"><title>V6.4</title><h1>Đối chiếu phiên duyệt</h1>'+"".join(cards),encoding="utf-8")
    ready=all({"fruit","calyx","pedicel"} <= {c for r in admitted if r["split"]==s for c in r["classes"]} for s in ("train","val"))
    status="PASS" if ready and not leak["cross_split_conflicts"] and not leak["parent_conflicts"] and not held else "BLOCKED"
    if status=="PASS":
        names=["fruit","calyx","pedicel"]
        if any("supporting_branch" in r["classes"] for r in admitted): names.append("supporting_branch")
        config=dict(train="images/train",val="images/val",names=names)
        (stage/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")
    write_json(stage/"manifest.json",dict(revision="v6.4",status=status,source_review_sha256=sha(path),baseline_sha256=sha(BASELINE),
      source_annotated=dict(review=str(BASELINE.relative_to(ROOT)),sha256=sha(BASELINE)),
      auto_proposed=dict(audit="evidence/v611_association.json",sha256=sha(EVID/"v611_association.json"),training_labels=0),
      human_verified=dict(file="human_verified.json",sha256=sha(stage/"human_verified.json"),images=len(native)),
      source_members=len(src),raw_counts=counts,selected=admitted,comparisons=stats,review_rows=evidence,
      development_missing_flags=missing_counts,seed_rows_identical=seed_unchanged,source_audit_sha256=sha(EVID/"v61_source_audit.json"),
      heldout_24_reviewed=[e["id"] for e in evidence if e["independent"]],touched_sealed=held,
      sealed_roboflow=plan["sealed_roboflow_test_source_members"],sealed_laboro=plan["sealed_laboro_official_test_source_members"],
      leakage=leak,checkpoint_sha256=frozen,scene_independence="UNKNOWN",independent_accuracy="NOT_EVALUATED",
      data_sha256=sha(stage/"data.yaml") if status=="PASS" else None,
      manual_time_reduction=None,PROTOCOL_PENDING=True,READY_FOR_CUT=False,execution_authorized=False))
    print(status,dict(counts),"native",len(native),"admitted",admitted,stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review",type=Path,default=BACKUP)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if sha(BACKUP)!=BACKUP_SHA: raise ValueError("Backup hash changed")
    publish(args.output.resolve(),lambda stage:build(stage,args.review))

