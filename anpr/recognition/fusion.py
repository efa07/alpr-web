from dataclasses import asdict
from .schemas import RecognitionResult
from .validation import normalize


class RecognitionFusionEngine:
    def __init__(self,config,validator):
        self.config,self.validator=config,validator
        from .calibration import ConfidenceCalibrator
        self.calibrator=ConfidenceCalibrator(config)

    def fuse(self,observations,quality):
        result=RecognitionResult(quality=quality)
        groups={}
        for candidate in observations:
            text=normalize(candidate.text)
            if not text: continue
            groups.setdefault(text,[]).append(candidate)
        ranked=[]
        for text,items in groups.items():
            # Raw engine confidences are intentionally NOT compared across engines.
            # Repeated variants from one engine/frame contribute no extra votes.
            evidence={(o.engine,o.frame_id) for o in items}
            frames={o.frame_id for o in items}
            engines={o.engine for o in items}
            frame_weight=sum(max(o.quality_score if o.quality_score is not None else quality['quality_score']
                                 for o in items if o.frame_id==fid) for fid in frames)
            validation=self.validator.validate(text)
            original=any(o.image_variant=='original' for o in items)
            score=.35*quality['quality_score']+.2*bool(original)+.15*min(1,len(engines)/2)+.2*min(1,frame_weight/3)+.1*(validation['format_valid'] is True)
            exemplar=next((o for o in items if o.image_variant=='original'),items[0])
            ranked.append(dict(text=text,ranking_score=score,validation=validation,
                               supporting_frames=len(frames),engines=sorted(engines),
                               original_supported=original,observations=[asdict(o) for o in items],
                               raw_text=exemplar.text))
        ranked.sort(key=lambda x:(-x['ranking_score'],x['text']))
        result.candidates=ranked[:5]
        if not ranked: return result
        best=ranked[0]
        result.normalized_text=best['text']; result.raw_text=best['raw_text']
        result.ranking_score=best['ranking_score']
        result.supporting_frames=best['supporting_frames']
        for key,value in best['validation'].items(): setattr(result,key,value)
        # A heuristic must never enable acceptance, even with a valid regex.
        # Calibration requires a held-out deployment dataset; none is supplied.
        result.status='NEEDS_REVIEW'
        calibrated=self.calibrator.predict(result.ranking_score)
        if calibrated is not None:
            result.overall_confidence=calibrated
            result.score_kind='held_out_isotonic'
            margin=best['ranking_score']-ranked[1]['ranking_score'] if len(ranked)>1 else 1.
            corrected=any(o['corrections'] for o in best['observations'])
            if (calibrated>=self.config.acceptance_threshold and best['original_supported']
                and result.format_valid is True and quality.get('plate_complete') is True
                and (best['supporting_frames']>=3 or len(best['engines'])>=2)
                and margin>=.1 and not corrected
                and 'ethiopian-characters' not in best['engines']):
                result.status='ACCEPTED';result.requires_review=False
        return result
