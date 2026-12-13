"""Validated depth configuration shared by the dashboard and the ZED worker."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

DEPTH_MODES = ('NEURAL_LIGHT', 'NEURAL', 'NEURAL_PLUS', 'NEURAL_MAX')
PRECISIONS = ('FP16', 'INT8')
INIT_FIELDS = ('mode', 'precision', 'minimum_m', 'maximum_m', 'stabilization')


@dataclass(frozen=True)
class DepthSettings:
    mode: str = 'NEURAL_LIGHT'
    precision: str = 'FP16'
    minimum_m: float = .5
    maximum_m: float = 10.
    stabilization: int = 0
    remove_saturated: bool = True
    confidence: int = 95
    texture_confidence: int = 100

    def __post_init__(self):
        if self.mode not in DEPTH_MODES or self.precision not in PRECISIONS:
            raise ValueError('Chọn depth mode và precision hợp lệ')
        if (any(type(v) not in (int, float) or not 0 < v < 3.4e38
                for v in (self.minimum_m, self.maximum_m))
                or not 0 < self.minimum_m < self.maximum_m):
            raise ValueError('Khoảng depth cần có 0 < min < max, tính bằng mét')
        if any(type(v) is not int or not 0 <= v <= 100
               for v in (self.stabilization, self.confidence, self.texture_confidence)):
            raise ValueError('Stabilization, confidence và texture confidence phải là số nguyên 0–100')
        if type(self.remove_saturated) is not bool:
            raise ValueError('Remove saturated phải ở trạng thái bật hoặc tắt')

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or data.keys() != cls.__dataclass_fields__.keys():
            raise ValueError('Thiếu trường hoặc có trường depth không được hỗ trợ')
        return cls(**data)

    def payload(self):
        return asdict(self)

    def init_fields(self):
        return tuple(getattr(self, key) for key in INIT_FIELDS)

    def runtime_fields(self):
        return {'confidence_threshold': self.confidence, 'texture_confidence_threshold': self.texture_confidence,
                'remove_saturated_areas': self.remove_saturated}

    def runtime_token(self, revision):
        # The aligned uint32 mailbox carries the three settings and application generation together.
        return ((revision & 0x1ffff) << 15) | (self.remove_saturated << 14) | (self.texture_confidence << 7) | self.confidence

    def with_runtime_token(self, token):
        return replace(self, confidence=token & 127, texture_confidence=(token >> 7) & 127,
                       remove_saturated=bool(token & (1 << 14)))


BASELINE_DEPTH = DepthSettings()
NEAR_DEPTH = DepthSettings(mode='NEURAL', minimum_m=.01, maximum_m=3., stabilization=30, remove_saturated=False)


class DepthStore:
    def __init__(self, path):
        self.path = Path(path)

    def load(self, fallback):
        try:
            return DepthSettings.parse(json.loads(self.path.read_bytes()))
        except (OSError, ValueError):
            return fallback

    def save(self, settings):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, suffix='.tmp', delete=False) as file:
            temp = Path(file.name)
            try:
                json.dump(settings.payload(), file, indent=2, allow_nan=False)
                file.write('\n')
                file.close()
                temp.replace(self.path)
            finally:
                file.close()
                temp.unlink(missing_ok=True)
