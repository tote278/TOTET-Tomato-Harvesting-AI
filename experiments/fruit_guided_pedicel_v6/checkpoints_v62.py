"""Allowlisted V6.1.1 segmentation checkpoints for V6.2 inference."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Checkpoint:
    label: str
    run_name: str
    annotation_mode: str
    variant: str
    sha256: str

    @property
    def path(self):
        return ROOT / "runs" / self.run_name / "weights/best.pt"

    def validate(self):
        receipt = json.loads((self.path.parents[1] / "completed.json").read_bytes())
        if (receipt.get("status") != "PASS" or receipt.get("variant") != self.variant
                or receipt.get("annotation_mode") != self.annotation_mode
                or receipt.get("weights", {}).get("best.pt") != self.sha256):
            raise ValueError(f"{self.label} completion receipt mismatch")
        with self.path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"{self.label} checkpoint SHA-256 mismatch")
        return self.path

    def metadata(self):
        return dict(label=self.label, annotation_mode=self.annotation_mode, variant=self.variant,
                    path=self.path.relative_to(ROOT).as_posix(), sha256=self.sha256)


CHECKPOINTS = {
    "a_full": Checkpoint("A Full-frame", "v611-source-full_frame-r2", "SOURCE_ANNOTATED", "full_frame",
                         "e9f4cfa9e9c14122ae44a95472fb56204e1231b145782a63fab0127ef6c038ee"),
    "a_roi": Checkpoint("A ROI", "v611-source-roi-r2", "SOURCE_ANNOTATED", "roi",
                        "c38772bd045c63ffd5f084731551129bb067ee9a26e018b033189f641c03bd67"),
    "b_full": Checkpoint("B Full-frame", "v611-auto-full_frame-r2", "AUTO_ASSISTED", "full_frame",
                         "ef94d51aa2d05fe152c008b93934d49480fe307708c48fe081dd2136fecc8679"),
    "b_roi": Checkpoint("B ROI", "v611-auto-roi-r2", "AUTO_ASSISTED", "roi",
                        "b621c707bfb13c5e234c7157465446a13a45f44250a2cba79609eb93d5943752"),
}
