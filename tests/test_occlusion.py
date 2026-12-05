"""Check that masking cannot erase most of the note or change its denomination label."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ultralytics.utils.instance import Instances
from scripts.train_banknotes import ObjectOcclusion


def main():
    random.seed(123)
    np.random.seed(123)
    for _ in range(50):
        image = np.full((200,400,3),255,np.uint8)
        boxes = np.array([[.5,.5,.5,.5]], dtype=np.float32)
        labels = dict(img=image,cls=np.array([[1.0]]),instances=Instances(boxes,bbox_format='xywh',normalized=True))
        result=ObjectOcclusion(probability=1, degrade=False)(labels)
        changed=np.any(result['img']!=255,axis=2)
        assert changed.any()
        assert not changed[:50].any() and not changed[150:].any()
        assert not changed[:,:100].any() and not changed[:,300:].any()
        assert changed.sum()/(200*100) <= .16
        assert result['cls'].tolist()==[[1.0]]
        np.testing.assert_allclose(result['instances'].bboxes,[[.25,.25,.75,.75]])
    print('PASS: 50 random masks preserve labels, stay inside the note, and cover at most 16%')


if __name__=='__main__':
    main()
