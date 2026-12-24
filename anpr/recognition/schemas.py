from dataclasses import dataclass, field, asdict
from typing import Protocol
import numpy as np

@dataclass
class OCRResult:
    engine: str
    text: str
    confidence: float | None = None
    character_confidences: list[float] = field(default_factory=list)
    processing_time_ms: float = 0.
    image_variant: str = 'original'
    frame_id: str = 'still'
    corrections: list[dict] = field(default_factory=list)
    quality_score: float | None = None

class OCREngine(Protocol):
    def recognize(self, image: np.ndarray) -> OCRResult: ...

@dataclass
class RecognitionResult:
    raw_text: str = ''
    normalized_text: str = ''
    registration_number: str | None = None
    registration_crop_read: dict | None = None
    preprocessing: dict | None = None
    region_code: str | None = None
    region_name: str | None = None
    vehicle_category: str | None = None
    category_code: str | None = None
    ethiopic_text: str | None = None
    plate_format: str | None = None
    format_valid: bool | None = None
    overall_confidence: float | None = None
    ranking_score: float = 0.
    score_kind: str = 'uncalibrated_heuristic'
    requires_review: bool = True
    status: str = 'UNREADABLE'
    quality: dict = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    processing_time_ms: float = 0.
    supporting_frames: int = 0
    selected_frame_id: str | None = None
    budget_exceeded: bool = False

    def to_dict(self):
        return asdict(self)
