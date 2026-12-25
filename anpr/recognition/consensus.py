"""Bounded per-vehicle observations. Identity must come from a tracker, not OCR text."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
import time
from .schemas import OCRResult


def same_plate_track(a, b):
    intersection = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    overlap = intersection / max(1, area_a + area_b - intersection)
    return overlap > .5 and min(area_a, area_b) / max(1, area_a, area_b) > .6

@dataclass
class FrameObservation:
    frame_id: str
    timestamp: float
    crop: object
    quality: dict


class FrameSelector:
    def __init__(self,config):
        self.config=config
        self.tracks=OrderedDict()

    def expire(self,now=None):
        now=time.monotonic() if now is None else now
        ttl=self.config.observation_window_ms/1000
        for key,items in list(self.tracks.items()):
            items[:]=[o for o in items if 0<=now-o.timestamp<=ttl]
            if not items: del self.tracks[key]

    def add(self,camera_id,track_id,observation):
        if not camera_id or not track_id: raise ValueError('Camera and vehicle track identities required')
        self.expire(observation.timestamp)
        key=(camera_id,track_id)
        if key not in self.tracks and len(self.tracks)>=self.config.max_tracks:
            self.tracks.popitem(last=False)
        items=self.tracks.setdefault(key,[])
        if any(o.frame_id==observation.frame_id for o in items): return
        items.append(observation)
        items.sort(key=lambda o:o.quality['quality_score'],reverse=True)
        del items[self.config.max_buffer_size:]
        self.tracks.move_to_end(key)

    def take(self,camera_id,track_id,now=None):
        self.expire(now)
        return self.tracks.pop((camera_id,track_id),[])[:self.config.best_frames]


def character_majority(registration, threshold):
    """Return an observed serial with a strict majority at every position."""
    texts = [r.registration_crop_read['text'] for _, r in registration
             if (r.registration_crop_read.get('confidence') or 0) >= threshold
             and (r.preprocessing.get('segmentation_confidence') or 0) >= .80]
    if len(texts) < 3 or len({len(text) for text in texts}) != 1:
        return None
    letters = []
    for column in zip(*texts):
        char, count = Counter(column).most_common(1)[0]
        if count <= len(texts) / 2:
            return None
        letters.append(char)
    text = ''.join(letters)
    return text if text in texts else None


class MultiFrameConsensus:
    def __init__(self,pipeline): self.pipeline=pipeline
    def recognize(self,frames):
        start=time.perf_counter(); observations=[]; results=[]
        seen=set()
        for frame in frames[:self.pipeline.config.best_frames]:
            if frame.frame_id in seen: continue
            if (time.perf_counter()-start)*1000>=self.pipeline.config.max_processing_time_ms*len(frames): break
            seen.add(frame.frame_id)
            result=self.pipeline.recognize(frame.crop,frame_id=frame.frame_id,
                                           complete=frame.quality.get('plate_complete'))
            results.append((frame.frame_id, result))
            for candidate in result.candidates:
                for raw in candidate['observations']: observations.append(OCRResult(**raw))
        if not results:
            from .schemas import RecognitionResult
            return RecognitionResult()
        best_frame, best = max(results, key=lambda item: item[1].quality.get('quality_score', 0))
        fused=self.pipeline.fusion.fuse(observations,best.quality)
        fused.selected_frame_id = best_frame
        fused.processing_time_ms=(time.perf_counter()-start)*1000
        registration = [(frame_id, r) for frame_id, r in results if r.registration_crop_read and r.preprocessing]
        votes = Counter(r.registration_crop_read['text'] for _, r in registration)
        if votes:
            majority = character_majority(registration, self.pipeline.config.review_threshold)
            strongest_frame, strongest = max(registration, key=lambda item: (
                votes[item[1].registration_crop_read['text']],
                item[1].registration_crop_read['text'] == majority,
                *registration_quality(item[1]),
            ))
            text = strongest.registration_crop_read['text']
            support = votes[text]
            agreeing = [r for _, r in registration if r.registration_crop_read['text'] == text]
            fused.selected_frame_id = strongest_frame
            strong_reads = [
                r.registration_crop_read for _, r in registration
                if (r.registration_crop_read.get('confidence') or 0) >= .95
                and (r.preprocessing.get('segmentation_confidence') or 0) >= .80
            ]
            strong_votes = {
                read['text'] for read in strong_reads if not extra_edge_glyph(read, text)
            }
            usable_support = sum(
                (r.registration_crop_read.get('confidence') or 0) >= self.pipeline.config.review_threshold
                and (r.preprocessing.get('segmentation_confidence') or 0) >= .80
                for r in agreeing
            )
            # A repeated complete read can win a split vote only when all
            # usable frames align and each character has independent support.
            split_vote = (text == majority and usable_support >= 2
                          and support > max((n for other, n in votes.items() if other != text), default=0))
            agreed = (support > len(registration) / 2 or split_vote) and strong_votes <= {text}
            sole_clear_read = (
                len(registration) == 1
                and len(results) == len(frames)
                and (strongest.registration_crop_read.get('confidence') or 0) >= .98
                and (strongest.preprocessing.get('segmentation_confidence') or 0) >= .87
            )
            fused.registration_crop_read = {
                **strongest.registration_crop_read,
                'supporting_frames': support,
                'character_agreement': text == majority,
                'frame_agreement': agreed and (len(frames) == 1 or usable_support >= 2 or sole_clear_read),
                'early_agreement': len(results) == len(frames) and len(strong_reads) >= 2
                and all(read['text'] == text for read in strong_reads),
            }
            fused.preprocessing = strongest.preprocessing
            fused.quality = strongest.quality
            if not fused.normalized_text:
                fused.status = 'NEEDS_REVIEW'
        elif best.preprocessing:
            fused.preprocessing = best.preprocessing
        if not registration and fused.candidates:
            winner = fused.candidates[0]
            matching_frames = {item['frame_id'] for item in winner['observations']}
            supporting = [(frame_id, r) for frame_id, r in results if frame_id in matching_frames]
            if supporting:
                fused.selected_frame_id, _ = max(supporting, key=lambda item: item[1].quality.get('quality_score', 0))
        fused.errors=list(dict.fromkeys(e for _, r in results for e in r.errors))
        fused.budget_exceeded=fused.processing_time_ms>self.pipeline.config.max_processing_time_ms*len(frames)
        return fused


def registration_quality(result):
    geometry = result.preprocessing.get('segmentation_confidence') or 0
    confidence = result.registration_crop_read.get('confidence') or 0
    clarity = result.quality.get('quality_score', 0)
    return (
        geometry >= .80 and confidence >= .95,
        clarity,
        confidence,
        geometry,
    )


def extra_edge_glyph(read, agreed_text):
    """Keep a repeated serial when a dissenting crop overreads one edge glyph."""
    text = read['text']
    if len(text) == len(agreed_text) + 1 and (
        (text[:-1] == agreed_text and text[-1].isdigit() and text[-1] == agreed_text[-1])
        or (text[1:] == agreed_text and text[0].isdigit() and text[0] == agreed_text[0])
    ):
        return True
    glyph_count = read.get('glyph_count')
    return (
        isinstance(glyph_count, int)
        and len(text) == len(agreed_text) + 1
        and len(text) - glyph_count >= 2
        and (text[1:] == agreed_text or text[:-1] == agreed_text)
    )
