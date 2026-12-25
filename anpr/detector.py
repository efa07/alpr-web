import threading

from .config import load_config
from .recognition.model_manager import ModelManager

def local_detector():
    import onnxruntime as ort
    from .recognition.engines import check_session, onnx_providers
    from open_image_models.detection.factory import create_detector
    config=load_config(); entry=ModelManager(config).entry('detector')
    options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    providers = onnx_providers(config.device)
    detector = create_detector(config.path(entry['model']),backend='yolo_v9',class_labels=['license_plate'],
                               conf_thresh=.4,providers=providers,sess_options=options)
    check_session(detector.model, providers)
    return detector


_detector = None
_detector_lock = threading.Lock()


def detect_plates(image):
    """Share one detector across uploaded scenes and gate snapshots."""
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = local_detector()
        return _detector.predict(image)


def crop_single_plate_jpeg(snapshot):
    """Detect one unambiguous plate in a regular camera JPEG."""
    detected = locate_single_plate_jpeg(snapshot)
    return detected[0] if detected else None


def locate_single_plate_jpeg(snapshot):
    """Return the crop and its bounds in the original scene."""
    from io import BytesIO

    import cv2
    import numpy as np
    from PIL import Image

    from .recognition.imaging import crop_plate, valid_image

    try:
        with Image.open(BytesIO(snapshot), formats=['JPEG']) as header:
            if header.width * header.height > 12_000_000:
                return None
    except (OSError, ValueError, Image.DecompressionBombError):
        return None

    frame = cv2.imdecode(np.frombuffer(snapshot, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    detections = detect_plates(frame)
    if len(detections) != 1:
        return None
    box = detections[0].bounding_box
    config = load_config()
    try:
        crop, _ = crop_plate(frame, (box.x1, box.y1, box.x2, box.y2), config.padding)
        valid_image(crop, config.max_crop_pixels)
    except ValueError:
        return None
    ok, encoded = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return (encoded.tobytes(), box) if ok else None
