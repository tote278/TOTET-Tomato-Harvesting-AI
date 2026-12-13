"""Read-only Ultralytics detection adapter; fruit shape remains unknown."""
from dataclasses import dataclass
from pathlib import Path

LABORO_RIPENESS = {
    "l_fully_ripened": "ripe",
    "l_half_ripened": "partially_ripe",
    "l_green": "unripe",
}
GRAPE_RIPENESS = {
    "ripe_grape_tomato": "ripe",
    "partially_ripe_grape_tomato": "partially_ripe",
    "unripe_grape_tomato": "unripe",
}


@dataclass(frozen=True)
class FruitDetection:
    xyxy_px: tuple[float, float, float, float]
    class_id: int
    class_name: str
    ripeness: str
    shape: str
    confidence: float


def map_ripeness(label: str) -> str:
    if label in LABORO_RIPENESS:
        return LABORO_RIPENESS[label]
    if label in GRAPE_RIPENESS:
        return GRAPE_RIPENESS[label]
    raise ValueError(f"Unsupported source model class; refuse semantic guess: {label}")


class FruitDetector:
    def __init__(self, weights: str | Path, device: str = "0"):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(path)
        from ultralytics import YOLO
        self.model = YOLO(str(path))
        self.device = device
        self.names = {int(key): str(value) for key, value in self.model.names.items()}
        for name in self.names.values():
            map_ripeness(name)

    def predict(self, image, confidence: float = .25) -> list[FruitDetection]:
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between zero and one")
        result = self.model.predict(source=image, conf=confidence, device=self.device,
                                   save=False, verbose=False)[0]
        if result.boxes is None:
            return []
        output = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = self.names[class_id]
            output.append(FruitDetection(tuple(float(value) for value in box.xyxy[0].tolist()),
                class_id, class_name, map_ripeness(class_name), "unknown", float(box.conf.item())))
        return output
