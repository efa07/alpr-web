import time
import cv2
from anpr.preprocessing import PlatePreprocessor, PreprocessingConfig
from dataclasses import replace
from .imaging import ImageQualityAnalyzer, AdaptiveImageEnhancer, text_lines
from .engines import FastPlateEngine,PaddleEngine,AmharicEngine,SuperResolution
from .model_manager import ModelManager
from .ethiopian_characters import EthiopianCharacterEngine
from .schemas import RecognitionResult
from .validation import EthiopianValidator
from .fusion import RecognitionFusionEngine


class RecognitionPipeline:
    def __init__(self,config,primary=None,secondary=None,manager=None):
        self.config=config
        self.manager=manager or ModelManager(config)
        self.primary=primary or FastPlateEngine(self.manager)
        self.secondary=secondary or PaddleEngine(self.manager)
        self.ethiopian = EthiopianCharacterEngine(self.manager) if config.ethiopian_characters_enabled else None
        self.quality=ImageQualityAnalyzer(config)
        self.enhancer=AdaptiveImageEnhancer(config)
        self.validator=EthiopianValidator(config.path(config.formats_file))
        self.fusion=RecognitionFusionEngine(config,self.validator)
        self.sr=SuperResolution(self.manager)
        self.preprocessor = PlatePreprocessor(PreprocessingConfig(**config.preprocessing_options))

    def recognize(self,image,frame_id='still',complete=None,detection_confidence=None):
        start=time.perf_counter(); deadline=start+self.config.max_processing_time_ms/1000
        errors=[]; observations=[]; ethiopic=None
        registration_read = None
        try: quality=self.quality.analyze(image,complete,detection_confidence)
        except (ValueError,TypeError) as exc: return RecognitionResult(errors=[str(exc)])
        if quality['quality_score']<=.1:
            return RecognitionResult(quality=quality,processing_time_ms=(time.perf_counter()-start)*1000)

        processed = None
        if self.config.preprocessing_enabled and self.config.mode != 'fast':
            try:
                processed = self.preprocessor.process(image)
            except (ValueError, cv2.error) as exc:
                errors.append(f'Plate preprocessing failed: {exc}')

        def attempt(engine,variant,crop):
            if time.perf_counter()>=deadline: return None
            try:
                result=engine.recognize(crop)
                result.image_variant=variant; result.frame_id=frame_id; result.quality_score=quality['quality_score']
                observations.append(result)
                for alt in self.validator.alternatives(result):
                    observations.append(replace(result,text=alt['text'],corrections=alt['corrections'],image_variant=variant+':correction'))
                return result
            except Exception as exc:
                error=f'{type(engine).__name__}: {type(exc).__name__}: {exc}'
                if error not in errors: errors.append(error)
                return None

        try:
            for name,variant in self.enhancer.variants(
                image, quality, corrected=processed.rectified_plate if processed else None,
                geometry_checked=processed is not None
            ):
                if time.perf_counter()>=deadline: break
                primary=attempt(self.primary,name,variant)
                # A confident primary can skip extra processing, but remains review-only.
                if (primary and primary.confidence is not None and primary.confidence>=.98
                    and quality['quality_score']>=.7 and self.validator.validate(primary.text)['format_valid']):
                    break
        except Exception as exc:
            errors.append(f'Enhancement: {type(exc).__name__}: {exc}')
        if self.ethiopian is not None and self.config.mode != 'fast':
            attempt(self.ethiopian, 'original', image)
        preliminary=self.fusion.fuse(observations,quality)
        needs_secondary=(processed is not None and processed.ocr_ready_image is not None
                         or preliminary.ranking_score<self.config.review_threshold or preliminary.format_valid is not True
                         or len(preliminary.candidates)>1 or not observations)
        if (self.config.secondary_enabled and (self.config.mode!='fast' or not observations)
            and needs_secondary and time.perf_counter()<deadline):
            if processed and processed.ocr_ready_image is not None:
                try:
                    registration_read = self._read_registration(processed, deadline)
                except Exception as exc:
                    errors.append(f'Registration crop OCR: {type(exc).__name__}: {exc}')
            secondary_image = processed.rectified_plate if processed and processed.rectified_plate is not None else image
            lines = text_lines(secondary_image)
            if len(lines)==1:
                whole_read = attempt(self.secondary, 'original' if secondary_image is image else 'rectified', secondary_image)
                if secondary_image is not image and (not whole_read or not whole_read.text.strip()):
                    attempt(self.secondary, 'original', image)
            else:
                parts=[]
                for line in lines:
                    # Partial lines are not complete plate identity candidates.
                    try:
                        if time.perf_counter()>=deadline: break
                        parts.append(self.secondary.recognize(line))
                    except Exception as exc: errors.append(f'Paddle layout: {type(exc).__name__}: {exc}')
                if len(parts)==len(lines):
                    combined=replace(parts[0],text='\n'.join(p.text for p in parts),confidence=None,
                                     character_confidences=[],image_variant='segmented',frame_id=frame_id,quality_score=quality['quality_score'])
                    observations.append(combined)
        if (self.config.super_resolution_enabled and min(image.shape[:2])<48
            and time.perf_counter()<deadline):
            try: attempt(self.primary,'fsrcnn',self.sr.upscale(image))
            except Exception as exc: errors.append(f'FSRCNN: {type(exc).__name__}: {exc}')
        if self.config.amharic_enabled and self.config.mode=='accuracy' and time.perf_counter()<deadline:
            try:
                amh=AmharicEngine().recognize(image,timeout=max(.01,deadline-time.perf_counter()))
                # Preserve raw script output separately; never turn it into a region guess.
                if any('\u1200'<=c<='\u137f' or '\u1380'<=c<='\u139f' for c in amh.text):
                    ethiopic=amh.text
            except Exception as exc: errors.append(f'Amharic: {type(exc).__name__}: {exc}')
        result=self.fusion.fuse(observations,quality)
        result.ethiopic_text=ethiopic
        result.registration_crop_read = registration_read
        result.preprocessing = processed.metadata() if processed else None
        if registration_read and not result.normalized_text:
            result.status = 'NEEDS_REVIEW'
        result.errors=errors
        result.processing_time_ms=(time.perf_counter()-start)*1000
        result.budget_exceeded=time.perf_counter()>deadline
        return result

    def _read_registration(self, processed, deadline):
        """Rank reads from the same engine without mixing serials with full plates."""
        if time.perf_counter() >= deadline:
            return None

        def candidate(response, variant):
            text = response.text.strip().upper()
            if not (text.isascii() and text.isalnum() and any(c.isdigit() for c in text)):
                return None
            count_difference = len(text)-processed.glyph_count
            if not (-1 <= count_difference <= (2 if processed.touching_possible else 1)):
                return None
            return {'text': text, 'engine': response.engine, 'confidence': response.confidence,
                    'glyph_count': processed.glyph_count, 'variant': variant}

        def variants():
            yield 'ocr_ready', processed.ocr_ready_image
            yield from self.preprocessor.alternative_candidates(processed)

        def responses():
            if self.config.mode == 'accuracy' and isinstance(self.secondary, PaddleEngine):
                names, crops = zip(*variants())
                if time.perf_counter() < deadline:
                    images = [cv2.cvtColor(c, cv2.COLOR_GRAY2BGR) for c in crops]
                    yield from zip(names, self.secondary.recognize_batch(images), strict=True)
                return
            for name, crop in variants():
                if time.perf_counter() >= deadline:
                    return
                yield name, self.secondary.recognize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))

        candidates = []
        for variant, response in responses():
            read = candidate(response, variant)
            if read is None:
                continue
            if (variant == 'ocr_ready' and self.config.mode != 'accuracy'
                    and (read['confidence'] or 0) >= .95
                    and len(read['text']) == processed.glyph_count
                    and processed.region_excluded_crop is None
                    and processed.combined_crop is None
                    and self.validator.matches_serial_shape(read['text'])):
                return read
            candidates.append(read)
        if not candidates:
            return None

        by_text = {}
        for read in candidates:
            by_text.setdefault(read['text'], []).append(read)

        def confidence(read):
            return read['confidence'] or 0

        def score(text):
            reads = by_text[text]
            variants = {r['variant'] for r in reads}
            difference = len(text) - processed.glyph_count
            # Reward a wider read only if both narrower crops
            # show its opposite ends. The wider text must itself be seen by OCR.
            joined = ('combined_bounds' in variants and difference == 1
                      and text[1:] in by_text and text[:-1] in by_text)
            removed_mark = ('without_region' in variants and difference == -1
                            and any(t[:-1] == text and t[-1].isalpha() for t in by_text))
            if joined or removed_mark:
                difference = 0
            # Touching letters may share a component. A narrower alternative
            # losing one of the observed glyphs is less persuasive.
            penalty = .025 if difference > 0 and processed.touching_possible else .055
            return (max(map(confidence, reads))
                    + .035 * joined
                    + .015 * ('ocr_ready' in variants)
                    + .025 * min(2, len(variants) - 1)
                    + .065 * self.validator.matches_serial_shape(text)
                    - penalty * abs(difference))

        matching = by_text[max(by_text, key=score)]
        winner = max(matching, key=confidence)
        return {**winner, 'variant_support': len(matching), 'variants_read': len(candidates)}
