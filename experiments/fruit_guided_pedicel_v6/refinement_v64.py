"""Annotation-only anatomy suggestions and lossless export checks."""
from itertools import pairwise
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from association_v611 import contacts, propose, render
from data_v6 import CLASSES, check_review, polygon, read_json, sha

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "evidence/reviewed-2026-12-12.json"
BACKUP_SHA = "085454865da193ffcd04c8e873365c81b4080d6a15719c69dcdac75ba3939977"
PROGRESS = ("viewed", "polygons_reviewed", "links_verified", "whole_image_reviewed")


def rings(obj):
    return obj["parts"] if "parts" in obj else [obj["points"]]


def completion_errors(row):
    errors = []
    copy = deepcopy(row)
    copy["reviewed"] = True
    try:
        for obj in copy["objects"]:
            outlines = rings(obj)
            for ring in outlines:
                polygon(ring, row["width"], row["height"])
            obj["points"] = outlines[0]
        check_review(copy)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(str(exc))
    if not row["objects"] or any(o.get("review_decision") != "accepted" or not o.get("reviewed_by") for o in row["objects"]):
        errors.append("POLYGONS_PENDING")
    if any(l.get("status") != "HUMAN_VERIFIED" or not l.get("verified_by") or l["visibility"] == "ambiguous"
           or (l["visibility"] == "visible" and not l.get("calyx")) for l in row["links"]):
        errors.append("ASSOCIATION_PENDING")
    if any(l.get("pedicel_completeness") == "visible_unannotated" for l in row["links"]):
        errors.append("VISIBLE_PEDICEL_UNANNOTATED")
    notes = row.get("notes","").lower()
    if ("không sử dụng" in notes and "mẫu âm" in notes and not any(o["label"]=="pedicel" for o in row["objects"])):
        errors.append("VISIBLE_PEDICEL_UNANNOTATED")
    if any(l.get("status")=="HUMAN_VERIFIED" and l["visibility"]=="visible" for l in row["links"]) and any(
            phrase in notes for phrase in ("không gán cuống riêng","chưa xác nhận được đường nối liên tục")):
        errors.append("OPERATOR_NOTE_LINK_DISAGREEMENT")
    return list(dict.fromkeys(errors))


def yolo_row(obj, width, height):
    parts = rings(obj)
    if len(parts) != 1 or obj.get("holes"):
        raise ValueError("MULTIPART_OR_HOLES_QUARANTINE")
    points, _ = polygon(parts[0], width, height)
    original = np.array(points, dtype=np.float32)
    size = np.array([width,height], np.float32)
    fields = [format(float(v), ".10g") for v in (original / size).ravel()]
    decoded = np.array(fields, np.float32).reshape(-1, 2) * size
    def raster(vertices):
        plane = np.zeros((height,width),np.uint8)
        cv2.fillPoly(plane, [vertices.astype(np.int32)], 1)
        return plane
    if not np.array_equal(raster(original), raster(decoded)):
        raise ValueError("YOLO_PIXEL_ROUNDTRIP_MISMATCH")
    return " ".join([str(CLASSES.index(obj["label"])), *fields])


def proposals_2d(row, issues=()):
    # Keep existing suggestions. Add an anatomy-only option for a unique
    # physical contact triple when only the distal endpoint test abstained.
    if any("parts" in o or o.get("holes") for o in row["objects"]):
        return dict(id=row["id"],image_sha256=row["image_sha256"],proposals=[],outcomes=[],
                    flags=["MULTIPART_MANUAL_ASSOCIATION"])
    result = propose(row, issues)
    result["method"] = "v64-observed-contact"
    groups = {k:[o for o in row["objects"] if o["label"] == k] for k in CLASSES}
    if (not issues and [len(groups[k]) for k in CLASSES] == [1,1,1,0] and not row.get("links")
            and result["flags"] == ["STEM_CONTACT_NOT_UNIQUE_ENDPOINT"]):
        f,c,p = [groups[k][0] for k in CLASSES[:3]]
        masks = [render(o["points"], row["width"], row["height"]) for o in (f,c,p)]
        if all((contact := contacts(a,b)) and contact[2] > 0 for a,b in pairwise(masks)):
            suggestion = dict(fruit=f["id"],calyx=c["id"],pedicel=p["id"],visibility="visible",
                              status="AUTO_PROPOSED",reason_codes=["UNIQUE_2D_CONTACT","DISTAL_UNVERIFIED"],chain=[])
            result["proposals"].append(suggestion)
            result["outcomes"] = [dict(fruit=f["id"],status="AUTO_PROPOSED",reason_codes=suggestion["reason_codes"])]
    for p in result["proposals"]:
        p.update(association_status="AUTO_PROPOSED", attachment_visibility="candidate",
                 pedicel_completeness="unknown", skeleton_validity="UNVERIFIED",cut_geometry_validity="UNVERIFIED")
    return result


def fragment_groups(row):
    # Shared calyx is a review cue. Adjacent distinct fruit can also satisfy it.
    masks={o["id"]:render(o["points"],row["width"],row["height"]) for o in row["objects"]
           if o["label"] in {"fruit","calyx"} and "parts" not in o}
    groups=[]
    for c in row["objects"]:
        if c["label"]!="calyx" or c["id"] not in masks: continue
        ids=[o["id"] for o in row["objects"] if o["label"]=="fruit" and o["id"] in masks and contacts(masks[c["id"]],masks[o["id"]])]
        if len(ids)>1 and ids not in groups: groups.append(ids)
    return groups


def split_outline(row, oid, indices):
    obj=next((o for o in row["objects"] if o["id"]==oid),None)
    if obj is None or len(rings(obj))!=1 or obj.get("holes"): raise ValueError("Chọn một polygon đơn.")
    pts=rings(obj)[0]
    if len(indices)!=2 or any(type(i) is not int or not 0<=i<len(pts) for i in indices):
        raise ValueError("Chọn hai đỉnh trên đường biên.")
    i,j=sorted(indices)
    parts=[pts[i:j+1],pts[j:]+pts[:i+1]]
    for p in parts: polygon(p,row["width"],row["height"])
    def mask(paths):
        plane=np.zeros((row["height"],row["width"]),np.uint8)
        for p in paths: cv2.fillPoly(plane,[np.rint(p).astype(np.int32)],1)
        return plane
    if not np.array_equal(mask(parts),mask([pts])):
        raise ValueError("Đường tách làm đổi pixel nhìn thấy.")
    return parts


@lru_cache(maxsize=1)
def protected():
    rows = read_json(ROOT/"evidence/v611_association_independent.json")["selection"]
    return {r["id"] for r in rows}


def assist(work, key, payload):
    from annotation_assist_v611 import contours
    from checkpoints_v62 import CHECKPOINTS
    from ultralytics.models.sam.predict import SAM2Predictor
    row = work.review_rows[key]
    if (key in protected() or work.audit_rows.get(row["original_name"],{}).get("split") not in ("train","val")
            or payload.get("image_sha256") != row["image_sha256"] or sha(work.review_image(key)) != row["image_sha256"]):
        raise ValueError("Ảnh được bảo vệ hoặc SHA ảnh không khớp.")
    frame = work.frame(key)
    h,w = frame.rgb.shape[:2]
    mode = payload.get("mode")
    if mode == "attachment":
        objects=payload["objects"]
        anchor=next((o for o in objects if o["id"]==payload.get("anchor")),None)
        if not anchor or anchor["label"] not in {"fruit","calyx"} or "parts" in anchor:
            raise ValueError("Chọn quả hoặc đài đơn đã quan sát.")
        a=render(anchor["points"],w,h)
        hits=[]
        for o in objects:
            if o["label"] != {"fruit":"calyx","calyx":"fruit"}[anchor["label"]] or "parts" in o: continue
            b=render(o["points"],w,h)
            contact=contacts(a,b)
            if contact and contact[2]>0:
                hits.append((o["id"],contact[0]))
        if len(hits)!=1: raise ValueError("Tiếp giáp không duy nhất. Khoanh vùng bằng hai góc.")
        other,pixels=hits[0]
        pad=max(12,round(max(a.box[2]-a.box[0],a.box[3]-a.box[1])*.15))
        x,y,r,d=int(pixels[:,0].min()),int(pixels[:,1].min()),int(pixels[:,0].max()),int(pixels[:,1].max())
        return dict(id=key,image_sha256=row["image_sha256"],observed_pair=[anchor["id"],other],
                    box=[max(0,x-pad),max(0,y-pad),min(w,r+pad+1),min(h,d+pad+1)])
    if mode == "fragments":
        return dict(id=key,image_sha256=row["image_sha256"],groups=fragment_groups(dict(row,objects=payload["objects"])))
    if mode == "association":
        return proposals_2d(dict(row,objects=payload["objects"],links=payload["links"]),
                            work.audit_rows[row["original_name"]].get("issues",[]))
    box = payload.get("box")
    if (not isinstance(box,list) or len(box)!=4 or any(type(v) is not int for v in box)
            or not (0 <= box[0]<box[2]<=w and 0<=box[1]<box[3]<=h)):
        raise ValueError("Chọn vùng ảnh hợp lệ bằng hai góc.")
    if mode == "models":
        records = []
        for name,rect in (("a_full",[0,0,w,h]),("a_roi",box)):
            masks,_ = work.segment(frame, rect, name)
            for label, instances in masks.items():
                for oid, mask in instances.items():
                    parts, holes = contours(mask.astype(np.uint8))
                    if parts:
                        records.append(dict(method=name,class_name=label,polygons=parts,holes=holes,
                                            bbox=list(cv2.boundingRect(mask.astype(np.uint8))),source_id=oid,
                                            checkpoint_sha256=CHECKPOINTS[name].sha256))
    elif mode == "sam":
        points, labels = payload.get("points",[]), payload.get("labels",[])
        if len(points)!=len(labels) or len(points)>64 or any(l not in (0,1) for l in labels) or any(
                len(p)!=2 or not all(type(n) is int for n in p) or not (0<=p[0]<w and 0<=p[1]<h) for p in points):
            raise ValueError("Điểm prompt không hợp lệ.")
        path = ROOT/"weights/v611-annotation/sam2.1_t.pt"
        if not path.is_file():
            raise ValueError("Thiếu SAM 2.1 Tiny.")
        if not hasattr(work,"annotation_sam"):
            work.annotation_sam_sha = sha(path)
            if work.annotation_sam_sha != "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3":
                raise ValueError("Sai SHA256 SAM 2.1 Tiny.")
            work.annotation_sam = SAM2Predictor(overrides=dict(model=str(path),device=work.device if work.device!="auto" else None,imgsz=1024))
        predictor = work.annotation_sam
        predictor.set_image(cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR))
        try:
            masks,_ = predictor.inference_features(predictor.features,(h,w),bboxes=[box],
                      points=[points] if points else None, labels=[labels] if labels else None)
            mask = masks[0].cpu().numpy().astype(np.uint8)
            parts,holes = contours(mask)
            # Contours can discard tiny islands or holes. Gate adoption on exact reconstruction.
            rebuilt = np.zeros_like(mask)
            if parts:
                cv2.drawContours(rebuilt,[np.array(p,np.int32) for p in parts+holes],-1,1,cv2.FILLED)
            records = [dict(method="sam2.1_t",polygons=parts,holes=holes,checkpoint_sha256=work.annotation_sam_sha,
                            exact_pixels=bool(parts and np.array_equal(mask,rebuilt)),prompt=dict(box=box,points=points,labels=labels))]
        finally:
            predictor.reset_image()
    else:
        raise ValueError("Unknown annotation mode")
    return dict(id=key,image_sha256=row["image_sha256"],status="AUTO_PROPOSED",proposals=records)

