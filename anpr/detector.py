from .config import load_config
from .recognition.model_manager import ModelManager

def local_detector():
    import onnxruntime as ort
    from open_image_models.detection.factory import create_detector
    config=load_config(); entry=ModelManager(config).entry('detector')
    options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    return create_detector(config.path(entry['model']),backend='yolo_v9',class_labels=['license_plate'],
                           conf_thresh=.4,providers=['CPUExecutionProvider'],sess_options=options)
