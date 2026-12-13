"""Read-only V6 workbench for still RGB images and recorded, hash-checked V5 samples."""
import argparse
import base64
from html import escape
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sys
from threading import RLock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT))
from harvest_ai.v5_rgbd.engine import Detector, DIGEST
from harvest_ai.v5_rgbd.geometry import bind_frame, inspect_pixel, Intrinsics
from harvest_ai.v5_rgbd.harvest import research_roi, RIPE, thin
from harvest_ai.v5_rgbd.harvest_models import HarvestVision
from harvest_ai.v5_rgbd.image_dir import EXTENSIONS, LABELS, png_bytes
from harvest_ai.v5_rgbd.samples import RUNTIME, load_sample
from harvest_ai.v5_rgbd.server import Handler, WEB, image_bytes
from checkpoints_v62 import CHECKPOINTS
from adaptive_v63 import adaptive_search
from fusion_v6 import Binding, FLAGS, ModelEvidence, Transform, fuse

REVIEW = ROOT / "review_ripeness0429_v7"
SOURCE_AUDIT = ROOT / "evidence/v61_source_audit.json"
ASSOCIATION_AUDIT = ROOT / "evidence/v611_association.json"
INDEPENDENT_REVIEW = ROOT / "evidence/v611_association_independent.json"
SEED_AUDIT = ROOT / "evidence/v611_seed10_audit.json"
MASK_ASSISTANCE = ROOT / "evidence/v611_mask_benchmark/mask_proposals.json"
SEED_BACKUP = ROOT / "evidence/reviewed_seed10-backup-10add690f365.json"
SEED_DIGEST = "10add690f3654b79dfee766be544cec1fe6dc31e84b386ffa7d8598817b7d13f"
QUEUE_V63 = ROOT / "evidence/v62_active_learning"
TRAINING_MANIFESTS = {
    "SOURCE_ANNOTATED": ROOT / "dataset_v611_source_full_frame_r2/manifest.json",
    "AUTO_ASSISTED": ROOT / "dataset_v611_auto_full_frame_r2/manifest.json",
}
LAB = "laboro"
SEG = "v6_seg"
WUR = "wur_detect"
SEGMENT_CLASSES = {"fruit", "calyx", "pedicel", "supporting_branch"}
MAX_EPISODES = 32
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_UPLOADS = 12


def read_seed_backup():
    seed = SEED_BACKUP.read_bytes()
    if sha256(seed).hexdigest() != SEED_DIGEST:
        raise ValueError("Seed backup digest mismatch")
    return seed


@dataclass
class Still:
    rgb: np.ndarray
    digest: str
    session: str
    capture_timestamp: str | None = None
    zed: object = None


class Workbench:
    def __init__(self, images, samples, review, device, dataset=None):
        self.device, self.review, self.dataset = device, review, dataset
        self.session = "v6-stills-" + uuid4().hex
        self.lock = RLock()
        self.detector = self.wur = self.seg = None
        self.segmenters = {}
        self.episodes = OrderedDict()
        self.uploads = {}
        self.review_rows = {}
        self.doc = None
        if (review / "review.json").is_file():
            self.doc = (review / "review.json").read_bytes()
            self.review_rows = {r["id"]:r for r in json.loads(self.doc)["images"]}
        self.audit_rows = (json.loads(SOURCE_AUDIT.read_bytes())["images"]
                           if review.resolve() == REVIEW.resolve() and SOURCE_AUDIT.is_file() else {})
        self.paths = {}
        self.names = {}
        if images is not None:
            paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            for i, path in enumerate(paths, 1):
                if not path.resolve().is_relative_to(images.resolve()):
                    raise ValueError("Image path leaves the source directory")
                key = f"rgb-{i:05}"
                self.paths[key], self.names[key] = path, path.name
        else:
            for key, row in self.review_rows.items():
                if self.audit_rows.get(row["original_name"], {}).get("split") == "test":
                    continue
                self.paths[key], self.names[key] = self.review_image(key), row["original_name"]
        for path in samples:
            sample_id = path.name
            if sample_id in self.paths:
                raise ValueError("Duplicate frame ID")
            self.paths[sample_id], self.names[sample_id] = path, sample_id + " · ZED 2"
        if not self.paths:
            raise ValueError("No research images or saved ZED samples")
        self.frame = lru_cache(maxsize=3)(self._frame)
        self.detections = lru_cache(maxsize=12)(self._detect)

    def review_image(self, key):
        path = (self.review / self.review_rows[key]["image"]).resolve()
        if path.parent != (self.review / "images").resolve():
            raise ValueError("Invalid review image path")
        return path

    def audit(self):
        invalid = json.loads((self.review / "intake_audit.json").read_bytes())["invalid_objects"]
        flags = {name: row["flags"] for name, row in self.audit_rows.items()}
        splits = {name: row["split"] for name, row in self.audit_rows.items()}
        return dict(invalid_objects=invalid, flags=flags, splits=splits,
                    assistance_available=self.review.resolve() == REVIEW.resolve(),
                    seed_available=self.review.resolve() == REVIEW.resolve() and SEED_BACKUP.is_file())

    def review_assistance(self):
        if self.review.resolve() != REVIEW.resolve():
            raise ValueError("V6.1.1 audit is bound to the Roboflow v7 review")
        report_bytes = ASSOCIATION_AUDIT.read_bytes()
        report = json.loads(report_bytes)
        if report["source_sha256"] != sha256(self.doc).hexdigest():
            raise ValueError("V6.1.1 audit source digest mismatch")
        training = {}
        for tier, path in TRAINING_MANIFESTS.items():
            if path.is_file():
                for row in json.loads(path.read_bytes())["images"]:
                    key = row.get("review_image_id")
                    baseline = self.review_rows.get(key)
                    if row["split"] == "train" and baseline and row["original_sha256"] == baseline["original_sha256"]:
                        training.setdefault(key, []).append(tier)
        report["published_training"] = training
        if INDEPENDENT_REVIEW.is_file():
            independent = json.loads(INDEPENDENT_REVIEW.read_bytes())
            if independent["association_sha256"] == sha256(report_bytes).hexdigest():
                report["independent_ids"] = [r["id"] for r in independent["selection"] if r["id"] in self.review_rows]
        if SEED_AUDIT.is_file():
            seed = json.loads(SEED_AUDIT.read_bytes())
            if seed["sha256"] == SEED_DIGEST:
                report["seed_audit"] = [{key: row[key] for key in ("id", "schema_complete", "issue")} for row in seed["images"]]
        if MASK_ASSISTANCE.is_file():
            masks = json.loads(MASK_ASSISTANCE.read_bytes())
            report["mask_counts"] = {key: sum(row["state"] == "AUTO_PROPOSED" for row in rows)
                                     for key, rows in masks["by_image"].items() if key in self.review_rows}
        return report

    def review_masks(self, key):
        baseline = self.review_rows[key]
        if self.review.resolve() != REVIEW.resolve() or not MASK_ASSISTANCE.is_file():
            return {"proposals": []}
        from annotation_assist_v611 import load_mask_proposals, mask_geometry_sha256
        candidates = load_mask_proposals(MASK_ASSISTANCE, key, baseline["image_sha256"])
        known = {(obj["id"], mask_geometry_sha256(obj)): (obj, "source") for obj in baseline["objects"]}
        if any((p["source_id"], p["source_geometry_sha256"]) not in known for p in candidates):
            seed = next((row for row in json.loads(read_seed_backup())["images"]
                         if row["id"] == key and row["image_sha256"] == baseline["image_sha256"]), None)
            if seed:
                for obj in seed["objects"]:
                    known.setdefault((obj["id"], mask_geometry_sha256(obj)), (obj, "seed"))
        verified = []
        for proposal in candidates:
            match = known.get((proposal["source_id"], proposal["source_geometry_sha256"]))
            if match:
                obj, source = match
                verified.append(dict(proposal, prompt_origin=source, prompt_polygon=obj["points"]))
        return {"proposals": verified}

    def suggest_association(self, key, submitted):
        from association_v611 import propose
        from data_v6 import CLASSES
        baseline = self.review_rows[key]
        if not isinstance(submitted, dict) or submitted.get("image_sha256") != baseline["image_sha256"]:
            raise ValueError("Review image SHA mismatch")
        objects = submitted.get("objects")
        if not isinstance(objects, list) or len(objects) > 250:
            raise ValueError("Expected up to 250 review objects")
        shapes, labels = [], {}
        for obj in objects:
            if not isinstance(obj, dict):
                raise ValueError("Invalid review object")
            oid, label, points = obj.get("id"), obj.get("label"), obj.get("points")
            if not isinstance(oid, str) or not oid or len(oid) > 100 or oid in labels or label not in CLASSES:
                raise ValueError("Invalid review object ID or class")
            if not isinstance(points, list) or not 3 <= len(points) <= 4_096:
                raise ValueError("Invalid review polygon vertex count")
            if any(not isinstance(point, list) or len(point) != 2
                   or any(type(value) not in (int, float) for value in point) for point in points):
                raise ValueError("Invalid review polygon coordinate")
            shapes.append(dict(id=oid, label=label, points=points))
            labels[oid] = label
        links = submitted.get("links", [])
        if not isinstance(links, list) or len(links) > len(shapes):
            raise ValueError("Invalid recorded links")
        for link in links:
            if not isinstance(link, dict) or any(
                not isinstance(oid, str) or labels.get(oid) != part
                for part in ("fruit", "calyx", "pedicel")
                if (oid := link.get(part)) is not None or part == "fruit"
            ):
                raise ValueError("Invalid recorded link ID")
        source = self.audit_rows.get(baseline["original_name"], {})
        return propose(dict(baseline, objects=shapes, links=links), source.get("issues", ()))

    def _frame(self, key):
        path = self.paths[key]
        if path is not None and path.is_dir():
            path, m, _, _ = load_sample(path)
            ts = int(m["timestamp_ns"])
            if (key != m["frame_id"] or m["camera"]["reference_frame"] != "LEFT_RECTIFIED_CAMERA"
                    or m["camera"]["rgb_view"] != "LEFT_RECTIFIED" or not m["camera"]["serial_number"]
                    or not all(str(t) == str(ts) for t in m["mat_timestamps_ns"])):
                raise ValueError("Missing aligned RGB-D capture metadata")
            with Image.open(path / "left.png") as im:
                rgb = np.array(im.convert("RGB"))
            if sha256(rgb.tobytes()).hexdigest() != m["rectified_rgb_pixels_sha256"]:
                raise ValueError("Rectified RGB digest mismatch")
            depth = np.load(path / "depth_m.npy", allow_pickle=False)
            if "xyz_m.npy" in m["files"]:
                xyz = np.load(path / "xyz_m.npy", allow_pickle=False)
            else:
                xyz = np.full((*depth.shape, 3), np.nan, np.float32)
            frame = bind_frame(key, ts, 0, (ts,ts,ts), Intrinsics(**m["camera"]["intrinsics"]),
                               rgb, depth, xyz, unit="m")
            return Still(frame.rgb, m["files"]["left.png"]["sha256"], m["camera"]["session_id"], str(ts), frame)
        data = self.uploads[key] if path is None else path.read_bytes()
        digest = sha256(data).hexdigest()
        if key in self.review_rows and digest != self.review_rows[key]["image_sha256"]:
            raise ValueError("Source image SHA mismatch")
        with Image.open(BytesIO(data)) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        return Still(rgb, digest, self.session)

    def upload_observation(self, name, data):
        if len(self.uploads) >= MAX_UPLOADS:
            raise ValueError("This research service has reached its temporary observation limit")
        with Image.open(BytesIO(data)) as photo:
            if photo.format not in ("JPEG", "PNG") or photo.width * photo.height > 20_000_000:
                raise ValueError("Use a JPEG or PNG observation up to 20 megapixels")
            photo.verify()
        key = "observation-" + uuid4().hex
        self.uploads[key] = data
        self.paths[key] = None
        self.names[key] = Path(name).name[:160] or "Observation"
        return dict(id=key, name=self.names[key])

    def _detect(self, key, digest, role):
        src = self.frame(key)
        if digest != src.digest:
            raise ValueError("Image changed while reading")
        if role == LAB:
            if self.detector is None:
                self.detector = Detector(self.device)
            return self.detector.predict_rgb(src.rgb, key), DIGEST
        if self.wur is None:
            device = self.device
            if device == "auto":
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            self.wur = HarvestVision(device)
        boxes = self.wur.models.detect(Image.fromarray(src.rgb))
        classes = ("tomato","main_stem","peduncle","petiole")
        return [dict(b, class_name=classes[b["class_id"]]) for b in boxes], self.wur.inventory["models"]["detect"]["sha256"]

    @staticmethod
    def checkpoint_catalog():
        catalog = {}
        for key, spec in CHECKPOINTS.items():
            try:
                spec.validate()
                catalog[key] = dict(spec.metadata(), status="SHA256_VERIFIED")
            except (OSError, ValueError, AttributeError) as exc:
                logging.warning("Checkpoint %s unavailable: %s", key, exc)
                catalog[key] = dict(spec.metadata(), status="MODEL_NOT_AVAILABLE")
        return catalog

    def segment(self, src, roi, model_id=None):
        from pipeline_v6 import INFERENCE, final_checkpoint, sha
        if model_id is None:
            model = self.seg
        else:
            model = self.segmenters.get(model_id)
        if model is None:
            from ultralytics import YOLO
            path = CHECKPOINTS[model_id].validate() if model_id else final_checkpoint(self.dataset.resolve())
            model = YOLO(str(path))
            names = set(model.names.values())
            if not {"fruit", "pedicel"} <= names or names - SEGMENT_CLASSES or model.task != "segment":
                raise ValueError("Expected V6 anatomy segmentation classes")
            if model_id:
                self.segmenters[model_id] = model
            else:
                self.seg, self.seg_sha = model, sha(path)
        l, t, r, b = roi
        crop = src.rgb[t:b,l:r]
        device = self.detector.device if self.detector else (None if self.device == "auto" else self.device)
        result, = model.predict(Image.fromarray(crop), device=device, save=False, **INFERENCE)
        if tuple(result.orig_shape) != crop.shape[:2]:
            raise ValueError("Segmentation source image shape differs from the inference input")
        masks = {k:{} for k in ("fruit", "calyx", "pedicel", "supporting_branch")}
        layers = []
        if result.masks is not None:
            planes = result.masks.data.cpu().numpy()
            if planes.shape[1:] != crop.shape[:2] or len(result.boxes) != len(planes):
                raise ValueError("Expected retina masks aligned to native ROI pixels")
            for i, (plane, box) in enumerate(zip(planes, result.boxes)):
                label, oid = model.names[int(box.cls.item())], f"seg-{i}"
                tile = Image.fromarray(((plane > .5)*110).astype("uint8"))
                tile_box = tile.getbbox()
                if tile_box is None:
                    continue
                shape = np.zeros(src.rgb.shape[:2], np.uint8)
                shape[t:b,l:r] = plane > .5
                masks[label][oid] = shape
                tile = tile.crop(tile_box)
                pigment = {"fruit":"#f05d59","calyx":"#68cad4","pedicel":"#3bff70","supporting_branch":"#a4a8aa"}[label]
                overlay = Image.new("RGBA",tile.size,pigment)
                overlay.putalpha(tile)
                x, y, right, bottom = tile_box
                layer = dict(id=oid,label=label,confidence=float(box.conf.item()), roi=[l+x, t+y, l+right, t+bottom],
                             png=base64.b64encode(png_bytes(overlay)).decode("ascii"))
                if label == "pedicel":
                    skeleton = thin(shape[t+y:t+bottom, l+x:l+right])
                    layer["skeleton_xy"] = ([] if skeleton is None else
                                            (np.argwhere(skeleton)[:, ::-1] + [l+x, t+y]).tolist())
                layers.append(layer)
        return masks, layers

    def report(self, key, roles, target, model_ids=()):
        if roles - {LAB, WUR, SEG}:
            raise ValueError("Unsupported inference role")
        if len(model_ids) > len(CHECKPOINTS) or set(model_ids) - CHECKPOINTS.keys() or len(set(model_ids)) != len(model_ids):
            raise ValueError("Select each named V6.2 checkpoint at most once")
        if model_ids and SEG not in roles:
            raise ValueError("V6 segmentation role required for checkpoint selection")
        src = self.frame(key)
        size = tuple(reversed(src.rgb.shape[:2]))
        raw, evidence, digests = {}, [], {}
        statuses = {LAB:"INFERENCE_OFF", WUR:"INFERENCE_OFF", SEG:"INFERENCE_OFF",
                    "v6_pose":"MODEL_NOT_AVAILABLE"}
        for role in (LAB, WUR):
            if role in roles:
                raw[role], digests[role] = self.detections(key, src.digest, role)
                statuses[role] = "VALID"
        match = None
        if target:
            match = next((p for p in raw.get(LAB,[]) if p["prediction_id"] == target and p["class_name"] == RIPE),None)
            if match is None:
                raise ValueError("Select a ripe Laboro prediction belonging to the current frame")
        fusion = roi = None
        comparisons = {}
        full = Transform.identity(size)
        for role, rows in raw.items():
            for n, box in enumerate(rows):
                ident = box["prediction_id"] if role == LAB else f"{key}-wur-{n}"
                bind = Binding(src.session, 0, key, src.capture_timestamp, ident, size)
                env = ModelEvidence(role,digests[role],bind,full,box["confidence"],"VALID").payload()
                evidence.append(dict(env,raw=box))
        if match:
            binding = Binding(src.session, 0, key, src.capture_timestamp, target, size)
            laboro = ModelEvidence(LAB,DIGEST,binding,full,match["confidence"],"VALID")
            roi = research_roi(match["bbox_xyxy"],*size)
            masks = segmentation = None
            if SEG in roles and self.dataset and not model_ids:
                masks, raw[SEG] = self.segment(src,roi)
                l,t,r,b = roi
                native = (r-l,b-t)
                transform = Transform(size,tuple(roi),native,native,(0,0))
                segmentation = ModelEvidence(SEG,self.seg_sha,binding,transform,None,"VALID")
                statuses[SEG] = "VALID"
            support = ()
            if WUR in raw:
                support = (ModelEvidence(WUR,digests[WUR],binding,full,None,"VALID",("CONTEXT_ONLY",)),)
            fusion = fuse(laboro,match["class_name"],match["bbox_xyxy"],segmentation=segmentation,masks=masks,supporting=support)
            for model_id in model_ids:
                spec = CHECKPOINTS[model_id]
                bounds = roi if spec.variant == "roi" else [0, 0, *size]
                variant = "DIGITAL_ROI" if spec.variant == "roi" else "SOURCE_FULL_FRAME"
                context = dict(spec.metadata(), input_kind=variant, input_xyxy=bounds)
                try:
                    model_masks, overlays = self.segment(src, bounds, model_id)
                    l, t, r, b = bounds
                    native = (r-l, b-t)
                    transform = Transform(size, tuple(bounds), native, native, (0, 0))
                    proof = ModelEvidence(SEG, spec.sha256, binding, transform, None, "VALID")
                    diagnostic = fuse(laboro, match["class_name"], match["bbox_xyxy"], segmentation=proof,
                                      masks=model_masks, supporting=support)
                    comparisons[model_id] = dict(context, status="VALID", overlays=overlays, fusion=diagnostic)
                    del model_masks
                except (FileNotFoundError, ValueError, RuntimeError) as exc:
                    logging.warning("V6.2 checkpoint %s failed for %s: %s", model_id, key, exc)
                    comparisons[model_id] = dict(context, status="INFERENCE_UNAVAILABLE", overlays=[],
                                                 fusion=None, reason_codes=[str(exc)])
            if comparisons:
                statuses[SEG] = "VALID" if any(row["status"] == "VALID" for row in comparisons.values()) else "INFERENCE_UNAVAILABLE"
        elif SEG in roles and (self.dataset or model_ids):
            statuses[SEG] = "SELECT_TARGET_FIRST"
        return dict(frame_id=key, name=self.names[key], source_sha256=src.digest, source_resolution=size,
                    session_id=src.session, capture_timestamp=src.capture_timestamp, scene_revision=0,
                    labels=["RESEARCH_ONLY","RECORDED_RGBD"] if src.zed else list(LABELS),
                    coordinate_space="LEFT_RECTIFIED_NATIVE_PIXELS" if src.zed else "EXIF_ORIENTED_NATIVE_PIXELS",
                    roi=roi, raw=raw, evidence=evidence, target=match, model_status=statuses, fusion=fusion,
                    comparisons=comparisons,
                    depth_limits_m=[src.zed.k.minimum_m,src.zed.k.maximum_m] if src.zed else None,
                    cut_xyz_m=None, **FLAGS)

    def adaptive_report(self, key, digest, episode_id, include_full):
        source = self.frame(key)
        if source.digest != digest or episode_id not in self.episodes:
            raise ValueError("V6.3 requires a source-bound episode")
        episode = self.episodes[episode_id].snapshot()
        view = next((view for view in episode["view_history"] if view["frame_id"] == key
                     and view["source_sha256"] == digest and view["status"] in
                     ("TARGET_LOCKED", "REVIEWED_REACQUISITION")), None)
        if view is None or episode["stage"] in ("STOP", "MANUAL_REMOVAL_RECORDED"):
            raise ValueError("V6.3 requires the locked or reviewed same-fruit view")
        rows, _ = self.detections(key, digest, LAB)
        target = next((row for row in rows if row["prediction_id"] == view["detection_id"]
                       and row["class_name"] == RIPE), None)
        if target is None:
            raise ValueError("Locked ripe detection is unavailable")
        overlays = {}

        def predict(model, rgb, rect):
            masks, layers = self.segment(source, rect, model)
            overlays[model] = dict(label=CHECKPOINTS[model].label, sha256=CHECKPOINTS[model].sha256, layers=layers)
            return masks, {}

        report, _ = adaptive_search(target["bbox_xyxy"], source.rgb, predict, fallback=include_full)
        return dict(report, frame_id=key, source_sha256=digest, session_id=source.session,
                    capture_timestamp=source.capture_timestamp, prediction_id=target["prediction_id"],
                    target_id=episode["target_id"], bbox_xyxy=target["bbox_xyxy"],
                    model_overlays=overlays, episode_id=episode_id)

    def episode_action(self, action, payload):
        from active_v62 import ReviewEpisode

        def detection():
            key, digest = payload.get("frame_id"), payload.get("source_sha256")
            if not isinstance(key, str) or key not in self.paths:
                raise ValueError("Unknown episode frame")
            frame = self.frame(key)
            if digest != frame.digest:
                raise ValueError("Episode frame SHA-256 mismatch")
            target = payload.get("prediction_id")
            match = None
            if target is not None:
                rows, _ = self.detections(key, frame.digest, LAB)
                match = next((row for row in rows if row["prediction_id"] == target), None)
                if match is None:
                    raise ValueError("Prediction does not belong to this frame")
            return key, frame, match

        if not isinstance(payload, dict):
            raise ValueError("Expected episode JSON object")
        if action == "start":
            key, frame, match = detection()
            if match is None or match["class_name"] != RIPE:
                raise ValueError("Lock a ripe Laboro prediction")
            episode = ReviewEpisode(frame_id=key, target_id=match["prediction_id"],
                                    source_sha256=frame.digest, detection=match)
            snapshot = episode.snapshot()
            self.episodes[snapshot["episode_id"]] = episode
            if len(self.episodes) > MAX_EPISODES:
                self.episodes.popitem(last=False)
            return snapshot
        episode_id = payload.get("episode_id")
        if not isinstance(episode_id, str) or episode_id not in self.episodes:
            raise ValueError("Episode not found in this research session")
        episode = self.episodes[episode_id]
        self.episodes.move_to_end(episode_id)
        if action == "poll":
            episode.poll()
            return episode.snapshot()
        if action == "request":
            episode.request()
            return episode.snapshot()
        if action == "manual-removal":
            key = payload.get("rescan_frame_id")
            if not isinstance(key, str) or key not in self.paths:
                raise ValueError("Select a post-removal source image for the rescan")
            frame = self.frame(key)
            if any(view["frame_id"] == key or view["source_sha256"] == frame.digest
                   for view in episode.snapshot()["view_history"]):
                raise ValueError("The rescan requires a new source image")
            reviewer, note = payload.get("reviewer"), payload.get("note")
            if not all(isinstance(value, str) and len(value) <= limit for value, limit in ((reviewer, 120), (note, 1000))):
                raise ValueError("Invalid manual removal review text")
            snapshot = episode.confirm_manual_removal(confirmed=payload.get("confirmed"), reviewer=reviewer, note=note)
            snapshot["rescan_source"] = dict(frame_id=key, source_sha256=frame.digest)
            return snapshot
        if action == "observe":
            key, frame, match = detection()
            identity_status = payload.get("identity_status")
            reviewer, note = payload.get("reviewer", ""), payload.get("identity_note", "")
            view_kind = payload.get("view_kind")
            model_id = payload.get("model_id")
            if identity_status not in ("REVIEWED_SAME_FRUIT", "UNKNOWN", "DIFFERENT"):
                raise ValueError("Select an identity review result")
            if view_kind not in ("NATIVE_NEW_VIEW", "DIGITAL_ROI"):
                raise ValueError("Select the observation image type")
            if not all(isinstance(value, str) and len(value) <= limit for value, limit in ((reviewer, 120), (note, 1000))):
                raise ValueError("Invalid identity review text")
            if model_id is not None and (not isinstance(model_id, str) or model_id not in CHECKPOINTS):
                raise ValueError("Select a named V6.2 checkpoint")
            state = episode.snapshot()
            if state["request_id"] is None or payload.get("request_id") != state["request_id"]:
                raise ValueError("Submit the current pending observation request")
            research = view_report = None
            if (model_id and match and match["class_name"] == RIPE and identity_status == "REVIEWED_SAME_FRUIT"
                    and reviewer.strip() and note.strip() and view_kind == "NATIVE_NEW_VIEW"
                    and all(view["frame_id"] != key and view["source_sha256"] != frame.digest for view in state["view_history"])):
                view_report = self.report(key, {LAB, SEG}, match["prediction_id"], (model_id,))
                comparison = view_report["comparisons"][model_id]
                if comparison["fusion"]:
                    research = dict(comparison["fusion"], checkpoint_id=model_id, checkpoint_sha256=comparison["sha256"],
                                    input_kind=comparison["input_kind"], mask_ids=[row["id"] for row in comparison["overlays"]])
            snapshot = episode.observe(request_id=payload.get("request_id"), frame_id=key, source_sha256=frame.digest,
                                       detection=match, identity_status=identity_status, reviewer=reviewer, identity_note=note,
                                       view_kind=view_kind, capture_timestamp=frame.capture_timestamp, research=research)
            if view_report is not None and snapshot["view_history"][-1]["status"] == "REVIEWED_REACQUISITION":
                snapshot["view_report"] = view_report
            return snapshot
        raise ValueError("Unknown episode action")


ASSETS = {"/":(ROOT/"research_dashboard.html","text/html"),"/review":(ROOT/"annotate_v6.html","text/html"),
          "/style.css":(WEB/"style.css","text/css"),
          "/adaptive-overlay.js":(WEB/"adaptive-overlay.js","text/javascript")}
for name in ("research_dashboard","annotate_v6"):
    for ext, mime in (("js","text/javascript"),("css","text/css")):
        ASSETS[f"/{name}.{ext}"] = (ROOT/f"{name}.{ext}",mime)


ASSETS["/review-v64"] = ASSETS["/review"]
ASSETS["/review-v64.js"] = (ROOT/"review-v64.js","text/javascript")


def priority_review():
    document = json.loads((QUEUE_V63 / "review_queue.json").read_bytes())
    return sorted((row for row in document["rows"] if row["split"] == "train"),
                  key=lambda row: (not ("PEDICEL_TOUCHES_CROP_EDGE" in row["flags"] or
                                        "FRUIT_PEDICEL_LINK_UNRESOLVED" in row["flags"]), row["queue_position"]))


def priority_page(rows):
    cards = []
    reasons = {"PEDICEL_TOUCHES_CROP_EDGE": "Cuống chạm biên crop",
               "FRUIT_PEDICEL_LINK_UNRESOLVED": "Liên kết quả–cuống chưa rõ",
               "CURVED_PEDICEL_OUTLINE": "Đường bao cuống cong",
               "ELONGATED_FRUIT_OUTLINE": "Đường bao quả thuôn",
               "LARGE_FRUIT_IN_SOURCE_FRAME": "Quả lớn trong ảnh nguồn"}
    for row in rows:
        key = escape(row["id"], quote=True)
        signals = " · ".join(reasons.get(flag, flag) for flag in row["flags"])
        cards.append(f'<article><h2>{escape(row["original_name"])}</h2>'
                     f'<p>{escape(signals)} · {escape(row["source_association"])}</p>'
                     f'<img src="/v63-preview/{key}" alt="Mask nguồn, A Full và A ROI" loading="lazy">'
                     f'<p><a href="/review?image={key}">Mở ca trong công cụ duyệt</a></p></article>')
    return ('<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>V6.3 · Hàng duyệt cuống</title>'
            '<link rel="stylesheet" href="/style.css"><link rel="stylesheet" href="/research_dashboard.css">'
            '<main class="priority-v63"><a href="/">Quay lại nghiên cứu</a><h1>20 ca ưu tiên duyệt cuống</h1>'
            '<p>Đề xuất AI phục vụ đối chiếu. Quyết định nhãn được lưu qua công cụ duyệt hiện có.</p>'
            + ''.join(cards) + '</main></html>').encode("utf-8")


class ResearchHandler(Handler):
    def do_GET(self):
        try:
            self.check_host()
            route = urlsplit(self.path)
            url, src = route.path, self.server.workbench
            if url in ASSETS:
                file, mime = ASSETS[url]
                return self.reply(200,file.read_bytes(),mime+"; charset=utf-8")
            if url == "/review-v64-snapshot" and src.review.resolve() == REVIEW.resolve():
                from refinement_v64 import BACKUP, BACKUP_SHA
                data = BACKUP.read_bytes()
                if sha256(data).hexdigest() != BACKUP_SHA:
                    raise ValueError("Review backup SHA mismatch")
                return self.reply(200,data)
            if url == "/review-doc" and src.doc:
                return self.reply(200,src.doc)
            if url == "/review-audit":
                return self.reply(200,src.audit())
            if url == "/v63-review":
                return self.reply(200, priority_page(priority_review()), "text/html; charset=utf-8")
            if url.startswith("/v63-preview/"):
                key = url.rsplit("/", 1)[-1]
                row = next((row for row in priority_review() if row["id"] == key), None)
                if row is None:
                    return self.reply(404, {"error":"Unknown development preview"})
                path = (QUEUE_V63 / row["preview"]).resolve()
                if path.parent != (QUEUE_V63/"review").resolve():
                    raise ValueError("Unexpected preview path")
                return self.reply(200, path.read_bytes(), "image/jpeg")
            if url == "/review-assistance":
                return self.reply(200,src.review_assistance())
            if url == "/review-seed" and src.review.resolve() == REVIEW.resolve():
                return self.reply(200,read_seed_backup())
            if url.startswith("/review-masks/"):
                return self.reply(200,src.review_masks(url.rsplit("/", 1)[-1]))
            if url.startswith("/v64-review-image/"):
                key=url.rsplit("/",1)[-1]
                row=src.review_rows[key]
                if src.audit_rows.get(row["original_name"],{}).get("split") not in {"train","val"}:
                    return self.reply(403,{"error":"Sealed image"})
                return self.reply(200,src.review_image(key).read_bytes(),"image/png")
            if url.startswith("/review-image/"):
                return self.reply(200,src.review_image(url.split("/")[-1]).read_bytes(),"image/png")
            if url == "/catalog":
                with src.lock:
                    result = dict(images=[dict(id=k,name=v) for k,v in src.names.items()],
                                  seg=bool(src.dataset), checkpoints=src.checkpoint_catalog())
                return self.reply(200, result)
            parts = url.strip("/").split("/")
            if len(parts) != 3 or parts[0] != "frame" or parts[1] not in src.paths:
                return self.reply(404,{"error":"Unknown asset"})
            _, key, action = parts
            args = parse_qs(route.query,strict_parsing=True)
            with src.lock:
                if action == "report":
                    roles = {v for v in args.get("roles",[""])[0].split(",") if v}
                    model_ids = tuple(filter(None, args.get("models", [""])[0].split(",")))
                    result, mime = src.report(key, roles, args.get("target", [None])[0], model_ids), "application/json"
                elif action == "adaptive":
                    result = src.adaptive_report(key, args.get("hash",[None])[0],
                                                 args.get("episode",[None])[0], args.get("fallback",["0"])[0] == "1")
                    mime = "application/json"
                else:
                    frame = src.frame(key)
                    if args.get("hash",[None])[0] != frame.digest:
                        raise ValueError("Frame image digest mismatch")
                    if action == "rgb":
                        result, mime = png_bytes(Image.fromarray(frame.rgb)), "image/png"
                    elif frame.zed and action == "depth":
                        result, mime = image_bytes(frame.zed, "depth.png"), "image/png"
                    elif frame.zed and action == "pixel":
                        result = inspect_pixel(frame.zed,int(args["x"][0]),int(args["y"][0]))
                        mime = "application/json"
                    else:
                        return self.reply(404,{"error":"Unavailable frame asset"})
            return self.reply(200,result,mime,frame_id=key)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (ValueError, FileNotFoundError, KeyError, PermissionError) as e:
            self.reply(400,{"error":str(e)})
        except Exception:
            logging.exception("V6 research request failed")
            self.reply(500,{"error":"Research request failed. See local console."})

    def do_POST(self):
        try:
            self.check_host()
            route = urlsplit(self.path)
            url = route.path
            association = url.startswith("/review-suggest/")
            episode = url in {"/episode/start", "/episode/request", "/episode/observe", "/episode/poll", "/episode/manual-removal"}
            upload = url == "/episode/upload"
            refinement = url.startswith(("/v64-assist/","/v64-check/"))
            if not association and not episode and not upload and not refinement:
                return self.reply(405,{"error":"Read-only research server"})
            if self.headers.get("Origin") != self.origin:
                raise PermissionError("Local browser origin required")
            if self.headers.get_content_type() != ("application/octet-stream" if upload else "application/json"):
                raise ValueError("Unexpected request content type")
            length = int(self.headers.get("Content-Length", "0"))
            limit = MAX_UPLOAD_BYTES if upload else 2 * 1024 * 1024 if association or refinement else 16 * 1024
            if not 0 < length <= limit:
                return self.reply(413,{"error":"Request payload exceeds its size limit"})
            src = self.server.workbench
            contents = self.rfile.read(length)
            if upload:
                query = parse_qs(route.query, strict_parsing=True)
                with src.lock:
                    if query.get("episode_id", [None])[0] not in src.episodes:
                        raise ValueError("Lock a target before adding an observation")
                    result = src.upload_observation(query.get("name", [""])[0], contents)
                return self.reply(200, result)
            request = json.loads(contents)
            action = url.rsplit("/", 1)[-1]
            if url.startswith("/v64-check/"):
                from refinement_v64 import completion_errors
                baseline=src.review_rows[action]
                if (request.get("id")!=action or any(request.get(k)!=baseline[k] for k in ("image_sha256","width","height"))
                        or src.audit_rows.get(baseline["original_name"],{}).get("split") not in {"train","val"}):
                    raise ValueError("Review identity mismatch")
                if "split_vertices" in request:
                    from refinement_v64 import split_outline
                    parts=split_outline(request,request["object_id"],request["split_vertices"])
                    return self.reply(200,{"id":action,"parts":parts})
                return self.reply(200,{"errors":completion_errors(request)})
            if refinement:
                from refinement_v64 import assist
                with src.lock:
                    result = assist(src,action,request)
            elif association:
                result = src.suggest_association(action, request)
            else:
                with src.lock:
                    result = src.episode_action(action, request)
            return self.reply(200, result)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (ValueError, OSError, KeyError) as e:
            self.reply(400,{"error":str(e)})
        except Exception:
            logging.exception("V6 association request failed")
            self.reply(500,{"error":"Association request failed. See local console."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8798)
    parser.add_argument("--images",type=Path,help="JPG/PNG directory. Defaults to imported V6 images.")
    parser.add_argument("--review",type=Path,default=REVIEW)
    parser.add_argument("--sample",action="append",type=Path,default=[])
    parser.add_argument("--device",default="auto",choices=["auto","cpu","0"])
    parser.add_argument("--seg-dataset",type=Path,help="Dataset associated with the existing validation-locked V6 checkpoint")
    args = parser.parse_args()
    if args.port in (8765,8796,8797) or not 1 <= args.port <= 65535:
        parser.error("Choose a separate research port, e.g. 8798.")
    os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"runtime/settings"))
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    samples = args.sample or sorted((RUNTIME/"smoke/integration-01/samples").glob("zed-*"))
    work = Workbench(args.images,samples,args.review,args.device,args.seg_dataset)
    with ThreadingHTTPServer(("127.0.0.1",args.port),ResearchHandler) as server:
        server.workbench = work
        print(f"Research http://127.0.0.1:{args.port}/    Review http://127.0.0.1:{args.port}/review",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
