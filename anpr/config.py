from dataclasses import dataclass, field, fields, replace
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

@dataclass(frozen=True)
class Config:
    mode: str = 'balanced'
    device: str = 'cpu'
    inference_threads: int = 1
    max_queue_size: int = 20
    max_processing_time_ms: int = 1000
    max_variants: int = 3
    max_crop_pixels: int = 1024 * 512
    padding: float = .08
    clahe_clip: float = 2.
    primary_model: str = 'fastplate'
    upload_engine: str = 'legacy'
    upload_yolo_review_threshold: float = .75
    preprocessing_enabled: bool = True
    preprocessing_options: dict = field(default_factory=dict)
    secondary_enabled: bool = True
    ethiopian_characters_enabled: bool = False
    amharic_enabled: bool = False
    super_resolution_enabled: bool = False
    super_resolution_scale: int = 2
    model_manifest: str = 'models/manifest.json'
    formats_file: str = 'anpr/plate_formats.json'
    calibration_file: str | None = None
    acceptance_threshold: float = .95
    review_threshold: float = .75
    queue_max_age_seconds: float = 3.
    sharpness_reference: float = 250.
    best_frames: int = 3
    max_buffer_size: int = 10
    observation_window_ms: int = 800
    max_tracks: int = 32

    def __post_init__(self):
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda')
        if not isinstance(self.preprocessing_options, dict):
            raise ValueError('preprocessing_options must be an object')
        if self.preprocessing_options:
            from .preprocessing import PreprocessingConfig
            PreprocessingConfig(**self.preprocessing_options)
        if self.upload_engine not in ('legacy', 'ethiopian-yolo'):
            raise ValueError('upload_engine must be legacy or ethiopian-yolo')
        threshold = self.upload_yolo_review_threshold
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise ValueError('upload_yolo_review_threshold must be between 0 and 1')
        if self.mode not in ('fast', 'balanced', 'accuracy'):
            raise ValueError('mode must be fast, balanced or accuracy')
        for key, low, high in [('inference_threads',1,2),('max_queue_size',1,100),
                              ('max_processing_time_ms',50,10000),('max_variants',1,4),
                              ('max_crop_pixels',1024,2097152),('max_buffer_size',1,10),
                              ('best_frames',1,5),('max_tracks',1,100),
                              ('observation_window_ms',1,5000)]:
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{key} must be an integer in [{low}, {high}]')
        if not 0 <= self.padding <= .2 or not 0 < self.clahe_clip <= 4:
            raise ValueError('Invalid preprocessing settings')
        if not 0 <= self.review_threshold <= self.acceptance_threshold <= 1:
            raise ValueError('Invalid recognition thresholds')
        if not 0 < self.queue_max_age_seconds <= 30 or not 0 < self.sharpness_reference <= 10000:
            raise ValueError('Invalid queue/quality setting')
        if self.super_resolution_scale not in (2, 3):
            raise ValueError('FSRCNN scale must be 2 or 3')
        for f in fields(self):
            if isinstance(f.default, bool) and type(getattr(self, f.name)) is not bool:
                raise ValueError(f'{f.name} must be boolean')

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


def load_config(camera_id=None):
    path = Path(os.getenv('ANPR_CONFIG', str(ROOT / 'anpr.json')))
    data = json.loads(path.read_text()) if path.exists() else {}
    overrides = data.pop('cameras', {})
    if camera_id:
        data.update(overrides.get(camera_id, {}))
    data.pop('enabled', None)  # Allow existing configuration files during migration.
    return Config(**data)


def camera_config(base, camera_id):
    if not camera_id:
        return base
    path = Path(os.getenv('ANPR_CONFIG', str(ROOT / 'anpr.json')))
    data = json.loads(path.read_text()) if path.exists() else {}
    override = data.get('cameras', {}).get(camera_id, {})
    shared = {'enabled', 'device', 'primary_model', 'model_manifest', 'inference_threads', 'max_queue_size'}
    return replace(base, **{key: value for key, value in override.items() if key not in shared})
