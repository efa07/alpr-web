import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from anpr.config import Config
from anpr.integration import local_read
from anpr.preprocessing import PreprocessingResult, _without_region
from anpr.preprocessing.layout import Component, Row
from anpr.recognition.consensus import FrameObservation, MultiFrameConsensus, character_majority
from anpr.recognition.engines import PaddleEngine, check_session, onnx_providers
from anpr.recognition.pipeline import RecognitionPipeline
from anpr.recognition.schemas import OCRResult, RecognitionResult
from tests.test_recognition import plate


class SerialTests(unittest.TestCase):
    def setUp(self):
        self.pipe = RecognitionPipeline(Config(mode='accuracy', preprocessing_options={'max_alternatives': 4}))
        self.gray = np.full((40, 110), 190, np.uint8)
        self.processed = PreprocessingResult(plate(), serial_crop=self.gray, ocr_ready_image=self.gray,
                                             segmentation_confidence=.91, glyph_count=6)

    def read(self, *values):
        reads = [OCRResult('paddleocr', text, score) for text, score in values]
        self.pipe.secondary.recognize_batch = Mock(return_value=reads)
        result = self.pipe._read_registration(self.processed, time.perf_counter()+2)
        self.pipe.secondary.recognize_batch.assert_called_once()
        return result

    def test_compact_padding_recovers_prefix_despite_high_score_on_shorter_crop(self):
        self.processed.detected_layout = 'compact_two_row'
        self.processed.alternative_crop = self.gray[:, 15:]
        result = self.read(('B11186', .937), ('B11186', .962), ('11186', .9996),
                           ('811186', .932), ('811186', .925))
        self.assertEqual(result['text'], 'B11186')
        self.assertEqual(result['variant'], 'padded_serial')
        self.assertEqual(result['variant_support'], 2)
        images = self.pipe.secondary.recognize_batch.call_args.args[0]
        self.assertGreater(images[1].shape[1], images[0].shape[1])

    def test_region_requires_visible_overlap_and_an_actual_re_read(self):
        glyphs = [Component(x, 5, 12, 30, .5, 1) for x in range(5, 80, 15)]
        row = Row(glyphs, (5, 5, 103, 35), .95, 0)
        mark = Component(93, 19, 10, 14, .5, 1)
        self.assertIsNone(_without_region(self.gray, row, [], 30))
        self.assertIsNone(_without_region(self.gray, row, [Component(100, 19, 8, 14, .5, 1)], 30))
        crop = _without_region(self.gray, row, [mark], 30)
        self.assertLess(crop.shape[1], 100)
        self.processed.region_excluded_crop = crop
        self.processed.touching_possible = True
        result = self.read(('A19603A', .986), ('A19603', .995), ('A19603A', .981),
                           ('A19603A', .990), ('A19603A', .976))
        self.assertEqual(result['text'], 'A19603')
        self.assertEqual(result['confidence'], .995)
        self.assertIsNone(self.pipe.validator.validate(result['text'])['format_valid'])

    def test_overlapping_crops_require_observed_combined_read(self):
        self.processed.combined_crop = self.gray
        self.processed.alternative_crop = self.gray[:, :-10]
        result = self.read(('AL3304', .998), ('AAL3304', .998), ('AAL330', .996),
                           ('AL3304', .998), ('AL3304', .999))
        self.assertEqual(result['text'], 'AAL3304')
        self.assertEqual(result['variant'], 'combined_bounds')

    def test_mismatch_retries_even_with_high_segmentation_and_ocr_scores(self):
        pipe = RecognitionPipeline(Config(), secondary=Mock())
        pipe.secondary.recognize.side_effect = [OCRResult('paddleocr', t, .99)
                                                 for t in ('A12345A', 'A12345', 'A12345')]
        result = pipe._read_registration(self.processed, time.perf_counter()+2)
        self.assertEqual(result['text'], 'A12345')
        self.assertEqual(pipe.secondary.recognize.call_count, 3)

    def test_expired_budget_does_not_run_batch(self):
        with patch.object(self.pipe.secondary, 'recognize_batch') as run:
            self.assertIsNone(self.pipe._read_registration(self.processed, 0))
            run.assert_not_called()


class CharacterVoteTests(unittest.TestCase):
    @staticmethod
    def result(text, confidence):
        return RecognitionResult(registration_crop_read={'text': text, 'confidence': confidence},
                                 preprocessing={'segmentation_confidence': .9})

    def test_no_synthetic_serial_or_alignment_across_lengths(self):
        for texts in [('B123', 'A223', 'A133'), ('A123', 'A1234', 'A123')]:
            reads = [(i, self.result(t, .99)) for i, t in enumerate(texts)]
            self.assertIsNone(character_majority(reads, .75))

    def test_split_vote_needs_two_reads_and_no_strong_conflict(self):
        pipeline = RecognitionPipeline(Config(best_frames=5))
        frames = [FrameObservation(str(i), 0, plate(), {}) for i in range(5)]
        for confidence, eligible in [(.85, True), (.98, False)]:
            results = [self.result('B10829', .99), self.result('B10829', .94),
                       self.result('810829', confidence), self.result('B1O829', .86),
                       self.result('B10B29', .8)]
            with patch.object(pipeline, 'recognize', side_effect=results):
                result = MultiFrameConsensus(pipeline).recognize(frames)
            self.assertEqual(local_read(result.to_dict()), ('B10829', eligible))
            self.assertTrue(result.registration_crop_read['character_agreement'])
            self.assertFalse(result.registration_crop_read['early_agreement'])


class DeviceTests(unittest.TestCase):
    def test_provider_fallback_is_detected(self):
        with self.assertRaises(ValueError):
            Config(device='other')
        with patch.dict(sys.modules, onnxruntime=Mock(get_available_providers=lambda: ['CPUExecutionProvider'])):
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                onnx_providers('cuda')
        session = Mock()
        session.get_providers.return_value = ['CPUExecutionProvider']
        with self.assertRaisesRegex(RuntimeError, 'CUDA'):
            check_session(session, ['CUDAExecutionProvider'])
        session.get_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        check_session(session, ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        session.disable_fallback.assert_called_once()

    def test_paddle_gpu_requires_runtime_and_visible_device(self):
        engine = PaddleEngine(SimpleNamespace(config=Config(device='cuda')))
        paddle, ocr = Mock(), Mock()
        with patch.dict(sys.modules, paddle=paddle, paddleocr=ocr):
            paddle.is_compiled_with_cuda.return_value = True
            paddle.device.cuda.device_count.return_value = 0
            with self.assertRaisesRegex(RuntimeError, 'GPU'):
                engine._load({'directory': 'models/paddle'})
            paddle.device.cuda.device_count.return_value = 1
            engine._load({'directory': 'models/paddle'})
            self.assertEqual(ocr.TextRecognition.call_args.kwargs['device'], 'gpu:0')
