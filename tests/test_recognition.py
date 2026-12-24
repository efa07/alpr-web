import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from anpr.config import Config
from anpr.recognition.imaging import crop_plate,ImageQualityAnalyzer,AdaptiveImageEnhancer
from anpr.recognition.schemas import OCRResult, RecognitionResult
from anpr.recognition.validation import EthiopianValidator,normalize
from anpr.recognition.pipeline import RecognitionPipeline
from anpr.recognition.consensus import FrameSelector,FrameObservation,MultiFrameConsensus
from anpr.recognition.model_manager import ModelManager
from anpr.recognition.fusion import RecognitionFusionEngine


def plate():
    image=np.full((60,200,3),215,np.uint8)
    cv2.putText(image,'A105B',(10,43),cv2.FONT_HERSHEY_SIMPLEX,1.1,(25,25,25),2)
    return image

class Fake:
    def __init__(self,text='A105B',conf=.99): self.text=text;self.conf=conf;self.calls=0
    def recognize(self,image):
        self.calls+=1
        return OCRResult('fake',self.text,self.conf,[self.conf]*len(self.text))

class Failing:
    def recognize(self,image): raise RuntimeError('missing model')


def test_format():
    # Artificial constraint fixture, explicitly NOT an Ethiopian production format.
    return dict(id='synthetic-test',source='unit-test-only',verified=True,region=None,category=None,
        layout='single-line',positions=['A','0123456789','0123456789','0123456789'],
        pattern=r'A(?P<registration_number>\d{3})',required_fields=['registration_number'],optional_fields=[])


class QualityTests(unittest.TestCase):
    def setUp(self): self.q=ImageQualityAnalyzer(Config())
    def test_blank_and_empty(self):
        for value in (0,127,255):
            self.assertLessEqual(self.q.analyze(np.full((60,200,3),value,np.uint8))['quality_score'],.1)
        with self.assertRaises(ValueError): self.q.analyze(np.zeros((0,0,3),np.uint8))
    def test_crop_clip_and_no_distortion(self):
        im=plate(); crop,complete=crop_plate(im,(-4,1,100,50),.08)
        self.assertFalse(complete);self.assertEqual(crop.shape[2],3)
        for box in ((4,4,1,1),(float('nan'),0,10,10),(300,0,400,10)):
            with self.assertRaises(ValueError): crop_plate(im,box)
    def test_blur_changes_sharpness(self):
        self.assertGreater(self.q.analyze(plate())['laplacian_variance'],
                           self.q.analyze(cv2.GaussianBlur(plate(),(15,15),5))['laplacian_variance'])
    def test_variants_original_immutable_and_bounded(self):
        im=plate();old=im.copy()
        variants=list(AdaptiveImageEnhancer(Config()).variants(im,self.q.analyze(im)))
        self.assertLessEqual(len(variants),3);self.assertIs(variants[0][1],im)
        np.testing.assert_array_equal(im,old)
        self.assertTrue(all(v.dtype==np.uint8 for _,v in variants))
    def test_pixel_budget(self):
        with self.assertRaises(ValueError): self.q.analyze(np.zeros((1000,1000,3),np.uint8))


class ValidationTests(unittest.TestCase):
    def setUp(self): self.v=EthiopianValidator(formats=[test_format()])
    def test_unicode_and_unknown(self):
        self.assertEqual(normalize(' አ a 12\n'), 'አA12')
        self.assertIsNone(self.v.validate('አA12')['format_valid'])
        self.assertIsNone(self.v.validate('A12')['format_valid'])
        self.assertIsNone(self.v.validate('A1234')['format_valid'])
        self.assertTrue(self.v.validate('A123')['format_valid'])
    def test_corrections_are_position_and_confidence_limited(self):
        for char,digit in [('O','0'),('S','5'),('B','8')]:
            raw=OCRResult('test','A1'+char+'3',.7,[.99,.99,.4,.99])
            alternative=self.v.alternatives(raw)[0]
            self.assertEqual(alternative['text'],'A1'+digit+'3')
            self.assertEqual(raw.text,'A1'+char+'3')
            raw.character_confidences[2]=.99
            self.assertEqual(self.v.alternatives(raw),[])
        self.assertEqual(self.v.alternatives(OCRResult('test','A1O3')),[])
    def test_unverified_definition_rejected(self):
        with self.assertRaises(ValueError): EthiopianValidator(formats=[{**test_format(),'verified':False}])


class PipelineTests(unittest.TestCase):
    def test_blank_never_calls_ocr(self):
        engine=Fake()
        p=RecognitionPipeline(Config(),primary=engine,secondary=engine)
        result=p.recognize(np.zeros((60,200,3),np.uint8))
        self.assertEqual(result.status,'UNREADABLE');self.assertEqual(engine.calls,0)
    def test_primary_failure_uses_secondary(self):
        result=RecognitionPipeline(Config(),primary=Failing(),secondary=Fake()).recognize(plate())
        self.assertEqual(result.normalized_text,'A105B')
        self.assertEqual(result.status,'NEEDS_REVIEW');self.assertTrue(result.errors)
    def test_missing_all_models(self):
        result=RecognitionPipeline(Config(),primary=Failing(),secondary=Failing()).recognize(plate())
        self.assertEqual(result.status,'UNREADABLE')
    def test_noise_and_arbitrary_image_never_accepted(self):
        rng=np.random.default_rng(42)
        for im in [rng.integers(0,256,(60,200,3),dtype=np.uint8),plate()]:
            r=RecognitionPipeline(Config(),primary=Fake(),secondary=Fake()).recognize(im)
            self.assertNotEqual(r.status,'ACCEPTED');self.assertIsNone(r.overall_confidence)
    def test_budget(self):
        import time
        class Slow(Fake):
            def recognize(self,image): time.sleep(.06);return super().recognize(image)
        slow=Slow()
        r=RecognitionPipeline(Config(max_processing_time_ms=50),primary=slow,secondary=slow).recognize(plate())
        self.assertEqual(slow.calls,1);self.assertTrue(r.budget_exceeded)
    def test_fusion_does_not_count_variants_as_frames(self):
        v=EthiopianValidator(formats=[]);fusion=RecognitionFusionEngine(Config(),v)
        obs=[OCRResult('a','A123',.99,image_variant=v,frame_id='1') for v in ['original','adaptive','threshold']]
        result=fusion.fuse(obs,{'quality_score':.9})
        self.assertEqual(result.supporting_frames,1);self.assertEqual(result.status,'NEEDS_REVIEW')
    def test_config_rejects_invalid(self):
        for kwargs in [dict(mode='gpu'),dict(inference_threads=100),dict(max_variants=-1),dict(preprocessing_enabled='false')]:
            with self.assertRaises(ValueError): Config(**kwargs)
    def test_manifest_tampering_and_failure_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'manifest.json';p.write_text(json.dumps({'models':{'fastplate':{'files':[{'path':'missing','sha256':'0'*64}]}}}))
            manager=ModelManager(Config(model_manifest=str(p)))
            for _ in range(2):
                with self.assertRaises((ValueError,RuntimeError)): manager.get('fastplate',lambda e:object())
            self.assertIn('fastplate',manager.status()['unavailable'])


class RegistrationCropTests(unittest.TestCase):
    def test_keeps_tall_registration_and_excludes_small_markings(self):
        from anpr.recognition.imaging import registration_crop
        image = np.full((58, 230, 3), 230, np.uint8)
        for text, origin, scale, thickness in (
            ('2', (7, 31), .6, 1), ('10591', (62, 46), 1.6, 3),
            ('O', (205, 26), .6, 1), ('R', (205, 48), .6, 1)
        ):
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (15,)*3, thickness)
        crop, count = registration_crop(image)
        self.assertEqual(count, 5)
        self.assertLess(crop.shape[1], 170)
        self.assertIsNone(registration_crop(np.full_like(image, 230)))

    def test_registration_read_is_separate_from_full_plate(self):
        pipeline = RecognitionPipeline(Config(max_variants=1))
        from unittest.mock import Mock
        pipeline.primary = Mock()
        pipeline.primary.recognize.return_value = OCRResult('fastplateocr', '6105919')
        pipeline.secondary = Mock()
        pipeline.secondary.recognize.side_effect = [
            OCRResult('paddleocr', '10591', .99), OCRResult('paddleocr', '6105919', .85)
        ]
        from anpr.preprocessing import PreprocessingResult
        gray = cv2.cvtColor(plate(), cv2.COLOR_BGR2GRAY)
        processed = PreprocessingResult(plate(), serial_crop=gray, ocr_ready_image=gray, glyph_count=5)
        with patch.object(pipeline.preprocessor, 'process', return_value=processed), \
                patch('anpr.recognition.pipeline.text_lines', side_effect=lambda image: [image]):
            result = pipeline.recognize(plate())
        self.assertEqual(result.registration_crop_read['text'], '10591')
        self.assertEqual(result.normalized_text, '6105919')


class ConsensusTests(unittest.TestCase):
    def test_fused_read_selects_the_clearer_supporting_frame(self):
        pipeline = RecognitionPipeline(Config(), primary=Fake(), secondary=Fake())
        frames = [FrameObservation(frame_id, 0, plate(), {}) for frame_id in ('blurred', 'clear')]
        with patch.object(pipeline, 'recognize', side_effect=[
            RecognitionResult(
                registration_crop_read={'text': 'A17313', 'confidence': confidence},
                preprocessing={'segmentation_confidence': .91},
                quality={'quality_score': clarity},
            )
            for confidence, clarity in [(0.999, 0.52), (0.98, 0.83)]
        ]):
            result = MultiFrameConsensus(pipeline).recognize(frames)
        self.assertEqual(result.selected_frame_id, 'clear')
        self.assertTrue(result.registration_crop_read['frame_agreement'])
        self.assertTrue(result.registration_crop_read['early_agreement'])

    def test_repeated_serial_wins_over_a_single_extra_edge_glyph(self):
        from anpr.integration import local_read

        pipeline = RecognitionPipeline(Config(), primary=Fake(), secondary=Fake())
        frames = [FrameObservation(str(i), 0, plate(), {}) for i in range(3)]
        for glyphs, eligible in ((5, True), (7, False)):
            with self.subTest(glyphs=glyphs), patch.object(pipeline, 'recognize', side_effect=[
                RecognitionResult(
                    registration_crop_read={'text': text, 'confidence': .99, 'glyph_count': count},
                    preprocessing={'segmentation_confidence': .90},
                )
                for text, count in [('2A17313', glyphs), ('A17313', 4), ('A17313', 5)]
            ]):
                result = MultiFrameConsensus(pipeline).recognize(frames)
                self.assertEqual(local_read(result.to_dict()), ('A17313', eligible))
                self.assertNotEqual(result.selected_frame_id, '0')
            self.assertFalse(result.registration_crop_read['early_agreement'])

    def test_majority_ignores_repeated_trailing_digit_and_uses_clearest_winner(self):
        from anpr.integration import local_read
        pipeline = RecognitionPipeline(Config(), primary=Fake(), secondary=Fake())
        frames = [FrameObservation(str(i), 0, plate(), {}) for i in range(3)]
        with patch.object(pipeline, 'recognize', side_effect=[
            RecognitionResult(registration_crop_read={'text': text, 'confidence': .99},
                              preprocessing={'segmentation_confidence': .9}, quality={'quality_score': clarity})
            for text, clarity in [('C2121', .7), ('C21211', .99), ('C2121', .88)]
        ]):
            result = MultiFrameConsensus(pipeline).recognize(frames)
        self.assertEqual(local_read(result.to_dict()), ('C2121', True))
        self.assertEqual(result.selected_frame_id, '2')

    def test_gate_serial_requires_agreement_and_rejects_a_strong_conflict(self):
        from anpr.integration import local_read

        pipeline = RecognitionPipeline(Config(), primary=Fake(), secondary=Fake())
        frames = [FrameObservation(str(i), 0, plate(), {}) for i in range(3)]
        for readings, eligible in [
            ([('B80829', .98), ('B80829', .85), ('B80822', .83)], True),
            ([('B80829', .98), ('B80829', .85), ('B80822', .97)], False),
            ([('B80829', .98), ('BB0829', .82), ('B80822', .83)], False),
        ]:
            with self.subTest(readings=readings), patch.object(pipeline, 'recognize', side_effect=[
                RecognitionResult(registration_crop_read={'text': text, 'confidence': confidence},
                                  preprocessing={'segmentation_confidence': .9})
                for text, confidence in readings
            ]):
                result = MultiFrameConsensus(pipeline).recognize(frames)
                self.assertEqual(local_read(result.to_dict()), ('B80829', eligible))

    def test_camera_vehicle_and_frame_isolation(self):
        selector=FrameSelector(Config(max_tracks=2))
        q={'quality_score':.8}
        for cam,track in [('c1','v1'),('c1','v2')]:
            for _ in range(3): selector.add(cam,track,FrameObservation('1',10,plate(),q))
        self.assertEqual(len(selector.take('c1','v1',10)),1)
        self.assertEqual(len(selector.take('c1','v2',10)),1)
        self.assertEqual(selector.take('c2','v1',10),[])
    def test_expiration_and_bounds(self):
        selector=FrameSelector(Config(max_tracks=2,max_buffer_size=3))
        for i in range(20): selector.add('c','v',FrameObservation(str(i),10,plate(),{'quality_score':i/20}))
        self.assertEqual(len(selector.tracks[('c','v')]),3)
        self.assertEqual(selector.take('c','v',12),[])
    def test_independent_agreement(self):
        f=RecognitionFusionEngine(Config(),EthiopianValidator(formats=[]))
        obs=[OCRResult('engine',text,frame_id=str(i)) for i,text in enumerate(['A12345','A1234S','A12345','A12345','A12348'])]
        r=f.fuse(obs,{'quality_score':.8})
        self.assertEqual(r.normalized_text,'A12345');self.assertEqual(r.supporting_frames,3)

if __name__=='__main__': unittest.main()
