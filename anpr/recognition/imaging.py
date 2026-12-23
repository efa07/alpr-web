"""Bounded image measurements; all image arrays at this boundary are uint8 BGR."""
import cv2
import numpy as np
from PIL import Image
from plate_image import _plate_quad


def valid_image(image, max_pixels=524288):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError('Expected uint8 image')
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError('Expected BGR crop at least 8 pixels per side')
    if image.shape[0] * image.shape[1] > max_pixels:
        raise ValueError('Plate crop exceeds pixel budget; supply a plate crop')


def crop_plate(frame, box, padding=.08):
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError('Invalid bounding box')
    x1,y1,x2,y2 = values
    if x2 <= x1 or y2 <= y1 or not 0 <= padding <= .2:
        raise ValueError('Invalid bounding box or padding')
    h,w = frame.shape[:2]
    px,py = (x2-x1)*padding,(y2-y1)*padding
    a,b,c,d = int(np.floor(x1-px)),int(np.floor(y1-py)),int(np.ceil(x2+px)),int(np.ceil(y2+py))
    complete = x1 > 0 and y1 > 0 and x2 < w and y2 < h
    a,b,c,d = max(0,a),max(0,b),min(w,c),min(h,d)
    if a >= c or b >= d:
        raise ValueError('Bounding box outside image')
    return frame[b:d,a:c].copy(), bool(complete)


class ImageQualityAnalyzer:
    def __init__(self, config): self.config = config

    def analyze(self, image, complete=None, detection_confidence=None):
        valid_image(image, self.config.max_crop_pixels)
        h,w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Common measurement width only; this thumbnail never replaces OCR input.
        probe = cv2.resize(gray, (160,min(512,max(8,round(h*160/w)))), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(probe, cv2.CV_32F).var())
        contrast = float(gray.std())
        local = float(np.std(probe.astype(np.float32)-cv2.GaussianBlur(probe,(0,0),3)))
        residual = gray.astype(np.float32)-cv2.medianBlur(gray,3)
        noise = float(np.clip(np.median(np.abs(residual))/20,0,1))
        gx = cv2.Sobel(probe, cv2.CV_32F,1,0)
        gy = cv2.Sobel(probe, cv2.CV_32F,0,1)
        ex,ey = float(np.mean(gx*gx)),float(np.mean(gy*gy))
        anisotropy = abs(ex-ey)/(ex+ey+1e-6)
        sharpness = float(np.clip(sharp/self.config.sharpness_reference,0,1))
        bright = float(gray.mean()/255)
        under,over = float(np.mean(gray<15)),float(np.mean(gray>245))
        edges = float(np.mean(cv2.Canny(probe,60,150)>0))
        resolution = float(min(1,w/160)*min(1,h/48))
        exposure = max(0,1-abs(bright-.5)*1.5)
        score = float(np.clip(.25*sharpness+.2*min(1,contrast/55)+.2*resolution+.2*exposure+.15*(1-noise),0,1))
        if complete is False: score *= .75
        if contrast < 5 or edges < .005 or (noise > .8 and edges > .28): score = min(score,.1)
        recommended=[]
        if bright < .3: recommended.append('gamma')
        if contrast < 45: recommended.append('clahe')
        if noise > .15: recommended.append('denoise')
        if sharpness < .6: recommended.append('mild_sharpening')
        return dict(quality_score=score, sharpness=sharpness, laplacian_variance=sharp,
                    brightness=bright, contrast=min(1,contrast/64), global_contrast=contrast,
                    local_contrast=local, noise=noise, glare=over, overexposure=over,
                    underexposure=under, motion_blur=(1-sharpness)*anisotropy,
                    motion_direction_hint='horizontal' if ex < ey else 'vertical',
                    resolution_score=resolution,width=w,height=h,edge_density=edges,
                    plate_complete=complete,detection_confidence=detection_confidence,
                    perspective_distortion=None,compression_artifacts=None,
                    effective_character_height=None,recommended_processing=recommended)


def rectify(image):
    """Reuse conservative camera border fit; uncertain corners leave input intact."""
    quad = _plate_quad(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
    if quad is None: return None
    pts = np.array(quad,np.float32).reshape(4,2)[[0,3,2,1]]
    w = round((np.linalg.norm(pts[1]-pts[0])+np.linalg.norm(pts[2]-pts[3]))/2)
    h = round((np.linalg.norm(pts[3]-pts[0])+np.linalg.norm(pts[2]-pts[1]))/2)
    if min(w,h)<12 or not cv2.isContourConvex(pts) or cv2.contourArea(pts)<image.shape[0]*image.shape[1]*.35:
        return None
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(pts,dst),(w,h),flags=cv2.INTER_CUBIC)


def text_lines(image):
    """Conservative two-row split on a wide internal whitespace band."""
    h,w=image.shape[:2]
    if h<40 or w/h>3.5: return [image]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,60,150)
    profile=(edges>0).mean(axis=1)
    lo,hi=round(h*.3),round(h*.7)
    cut=lo+int(np.argmin(profile[lo:hi]))
    if profile[cut]>.015: return [image]
    if min(profile[round(h*.1):cut].mean(),profile[cut:round(h*.9)].mean())<.04:
        return [image]
    return [image[:cut],image[cut:]]


class AdaptiveImageEnhancer:
    def __init__(self, config): self.config=config

    def variants(self,image,q, *, corrected=None, geometry_checked=False):
        yield 'original',image
        if self.config.mode=='fast': return
        limit=min(self.config.max_variants,1 if q['quality_score']>=.85 else 2 if q['quality_score']>=.7 else 3 if q['quality_score']>=.5 else 4)
        count=1
        if limit<=1: return
        if not geometry_checked:
            corrected=rectify(image)
        if corrected is not None and count<limit:
            yield 'rectified',corrected
            count+=1
        if count>=limit: return
        lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
        lab[:,:,0]=cv2.createCLAHE(self.config.clahe_clip,(8,8)).apply(lab[:,:,0])
        enhanced=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
        if q['brightness']<.3:
            lut=(np.power(np.arange(256)/255.,.65)*255).astype(np.uint8)
            enhanced=cv2.LUT(enhanced,lut)
        if q['noise']>.15: enhanced=cv2.bilateralFilter(enhanced,5,20,20)
        if q['sharpness']<.6:
            enhanced=cv2.addWeighted(enhanced,1.35,cv2.GaussianBlur(enhanced,(0,0),1),-.35,0)
        yield 'adaptive',enhanced
        count+=1
        if count<limit:
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,15,5)
            yield 'threshold',cv2.cvtColor(binary,cv2.COLOR_GRAY2BGR)



def registration_crop(image):
    """Compatibility interface for callers needing only the raw serial crop."""
    from anpr.preprocessing import PlatePreprocessor

    result = PlatePreprocessor().process(image)
    if result.serial_crop is None:
        return None
    return result.serial_crop, result.glyph_count
