import time
from dataclasses import replace
from .imaging import ImageQualityAnalyzer,AdaptiveImageEnhancer,text_lines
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

    def recognize(self,image,frame_id='still',complete=None,detection_confidence=None):
        start=time.perf_counter(); deadline=start+self.config.max_processing_time_ms/1000
        errors=[]; observations=[]; ethiopic=None
        try: quality=self.quality.analyze(image,complete,detection_confidence)
        except (ValueError,TypeError) as exc: return RecognitionResult(errors=[str(exc)])
        if quality['quality_score']<=.1:
            return RecognitionResult(quality=quality,processing_time_ms=(time.perf_counter()-start)*1000)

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
            for name,variant in self.enhancer.variants(image,quality):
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
        needs_secondary=(preliminary.ranking_score<self.config.review_threshold or preliminary.format_valid is not True
                         or len(preliminary.candidates)>1 or not observations)
        if (self.config.secondary_enabled and (self.config.mode!='fast' or not observations)
            and needs_secondary and time.perf_counter()<deadline):
            lines=text_lines(image)
            if len(lines)==1:
                attempt(self.secondary,'original',image)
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
        result.errors=errors
        result.processing_time_ms=(time.perf_counter()-start)*1000
        result.budget_exceeded=time.perf_counter()>deadline
        return result
