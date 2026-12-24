"""Apply optional video repair to an existing tracked object."""
import cv2 as cv
import numpy as np

from layers import refine_masks
from pack import package, b64
from repair import encode_modes


def enhance(images, masks, seconds, manual, depth, ai, progress):
    target, wide, guard, diagnostic = refine_masks(images,masks,manual,depth,progress)
    progress('合成蒙版',0,1)
    result = package(images,target,seconds,wide,guard)
    result['layers'] = []
    for added,protected,z in zip(*np.moveaxis(diagnostic,-1,0)):
        # PNG RGB = residual, protection, quantized depth. No lossy compression for guards.
        planes = cv.merge([z & 248,protected,added])
        result['layers'].append(b64(cv.imencode('.png',planes,[cv.IMWRITE_PNG_COMPRESSION,3])[1]))
    result['depth'] = bool(depth)
    result['manual'] = bool(manual.any())
    result['repairs'] = encode_modes(images,target,progress,wide,guard,ai)
    return result
