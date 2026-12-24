"""Fast CPU regression checks without external models or downloads."""
import base64
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from enhance import enhance
from patchmatch import fill
from repair import encode_modes
from layers import refine_masks


def progress(*args):
    pass


class RepairTests(unittest.TestCase):
    def test_patchmatch_donors(self):
        image = np.tile(np.arange(80,dtype=np.uint8)[None,:,None]+50,(70,1,3))
        missing = np.zeros((70,80),np.uint8)
        missing[12:48,16:37]=1
        missing[12:48,68:]=1
        image[missing>0]=0
        out=fill(image,missing)
        np.testing.assert_array_equal(out[missing==0],image[missing==0])
        self.assertTrue((out[missing>0]>=50).all())
        np.testing.assert_array_equal(out,fill(image,missing))

    def test_protection_priority(self):
        frames=np.full((3,72,128,3),128,np.uint8)
        m=np.zeros(frames.shape[:-1],np.uint8)
        m[:,20:50,30:90]=255
        p=np.zeros_like(m)
        p[:,:,70:80]=255
        result=enhance(frames,m,0,p,False,False,progress)
        for key in ['masks','layers']:
            raw=np.frombuffer(base64.b64decode(result[key][1]),np.uint8)
            rgb=cv.imdecode(raw,cv.IMREAD_COLOR)
            if key=='masks':
                self.assertFalse(rgb[:,70:80].any())
            else:
                self.assertTrue((rgb[:,70:80,1]==255).all())
        self.assertEqual(set(result['repairs']),{'fast','fine'})

    def test_empty_and_no_features(self):
        images=np.zeros((3,64,64,3),np.uint8)
        mask=np.zeros(images.shape[:-1],np.uint8)
        modes=encode_modes(images,mask)
        self.assertTrue(all(not any(m['patches']) for m in modes.values()))
        mask[:,20:34,22:44]=255
        result=encode_modes(images,mask)
        self.assertTrue(all(result['fine']['patches']))

    def test_adaptive_radius(self):
        images=np.zeros((2,220,220,3),np.uint8)
        mask=np.zeros(images.shape[:-1],np.uint8)
        mask[0,100:120,100:120]=255
        mask[1,10:210,10:210]=255
        _,wide,_,_=refine_masks(images,mask,np.zeros_like(mask),False,progress)
        self.assertFalse(wide[0,95,110])
        self.assertTrue(wide[1,5,110])


if __name__=='__main__':
    unittest.main()
