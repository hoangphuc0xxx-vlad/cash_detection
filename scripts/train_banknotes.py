"""GPU fine-tuning with box-aware occlusion. Originals and deployed weights are never overwritten."""
import argparse
import json
import os
import random
import shutil
import sys
import time
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.tools/ultralytics'))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model


class ObjectOcclusion:
    """Mask at most two small rectangles inside each box, only during training."""
    def __init__(self, probability=0.3, degrade=True):
        self.probability = probability
        self.degrade = degrade

    def __call__(self, labels):
        image = labels['img']
        height, width = image.shape[:2]
        instances = labels['instances']
        instances.convert_bbox('xyxy')
        boxes = instances.bboxes.copy()
        if instances.normalized:
            boxes *= np.array([width, height, width, height])
        for x1, y1, x2, y2 in boxes:
            if random.random() >= self.probability:
                continue
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(width, int(x2)), min(height, int(y2))
            bw, bh = x2-x1, y2-y1
            if min(bw, bh) < 16:
                continue
            for _ in range(random.randint(1, 2)):
                # Each hole covers 1.4-7.8% of the note box; total upper bound <16%.
                w, h = max(1, int(bw*random.uniform(.12,.28))), max(1,int(bh*random.uniform(.12,.28)))
                x, y = random.randint(x1,x2-w), random.randint(y1,y2-h)
                image[y:y+h,x:x+w] = np.random.randint(30, 226, (1,1,3), dtype=np.uint8)
        # Camera-like degradation, kept mild so denomination cues remain visible.
        if self.degrade and random.random() < .15:
            image = cv2.GaussianBlur(image, (3,3), 0)
        if self.degrade and random.random() < .20:
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, random.randint(60,90)])
            if ok:
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        labels['img'] = image
        return labels


class OcclusionDataset(YOLODataset):
    def build_transforms(self, hyp):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.transforms.insert(-1, ObjectOcclusion())
        return transforms


class OcclusionTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode='train', batch=None):
        if mode != 'train':
            return super().build_dataset(img_path, mode, batch)
        return OcclusionDataset(
            img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
            hyp=self.args, rect=self.args.rect, cache=False, single_cls=False,
            stride=max(int(unwrap_model(self.model).stride.max()),32), pad=0,
            prefix='train: ', task='detect', classes=self.args.classes, data=self.data,
            fraction=self.args.fraction,
        )


def metric_report(metrics):
    return dict(overall=metrics.results_dict,
                per_class=[dict(class_id=int(i), name=metrics.names[int(i)], precision=float(metrics.box.p[j]),
                                recall=float(metrics.box.r[j]), ap50=float(metrics.box.ap50[j]),
                                ap50_95=float(metrics.box.ap[j]))
                           for j,i in enumerate(metrics.box.ap_class_index)])


def old_model_eval_data(data_path, names, destination):
    """Use the same images with labels in the old model's class order for a fair comparison."""
    config=yaml.safe_load(data_path.read_text())
    old_names=[names[i] for i in range(len(names))]
    mapping={i:old_names.index(name) for i,name in enumerate(config['names'])}
    for split in ['val','test']:
        manifest=Path(config['path'])/config[split]
        for line in manifest.read_text(encoding='utf-8').splitlines():
            image=Path(line)
            idir,ldir=destination/split/'images',destination/split/'labels'
            idir.mkdir(parents=True,exist_ok=True)
            ldir.mkdir(parents=True,exist_ok=True)
            target=idir/image.name
            if not target.exists():
                try:
                    os.link(image,target)
                except OSError:
                    shutil.copy2(image,target)
            labels=[]
            for row in (image.parent.parent/'labels'/f'{image.stem}.txt').read_text().splitlines():
                fields=row.split()
                if fields:
                    fields[0]=str(mapping[int(fields[0])])
                    labels.append(' '.join(fields))
            (ldir/f'{image.stem}.txt').write_text('\n'.join(labels)+'\n')
    config.update(path=destination.as_posix(),train='val/images',val='val/images',test='test/images',names=old_names)
    result=destination/'data.yaml'
    result.write_text(yaml.safe_dump(config,sort_keys=False))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--name',default='banknotes_occlusion_v2')
    parser.add_argument('--fraction',type=float,default=1.0)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch required; training will not fall back to CPU')
    data=ROOT/'datasets/banknotes_grouped_v1/data.yaml'
    if not data.exists():
        raise RuntimeError('Run scripts/prepare_banknotes.py and scripts/group_banknotes.py first')
    project=ROOT/'runs/retrain'
    out=project/args.name
    if out.exists():
        raise RuntimeError(f'Run {out} already exists; select a new --name to preserve it')
    out.mkdir(parents=True)
    if args.smoke:
        smoke_config=yaml.safe_load(data.read_text())
        grouped=data.parent
        for split,limit in [('train',32),('val',16)]:
            files=(grouped/f'{split}.txt').read_text(encoding='utf-8').splitlines()
            manifest=out/f'smoke_{split}.txt'
            manifest.write_text('\n'.join(files[:limit])+'\n',encoding='utf-8')
            smoke_config[split]=manifest.as_posix()
        data=out/'smoke_data.yaml'
        data.write_text(yaml.safe_dump(smoke_config,sort_keys=False),encoding='utf-8')
    status=dict(state='starting',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                started_at=time.strftime('%Y-%m-%dT%H:%M:%S'),augmentation=dict(object_mask_probability=.3,
                max_masked_note_fraction=.1568,blur_probability=.15,jpeg_probability=.2),
                source_weights='models/yolo26n.pt',baseline_weights='models/best.pt',data=str(data),smoke=args.smoke)
    def save():
        (out/'job-status.json').write_text(json.dumps(status,indent=2,default=str))
    save()
    (out/'environment.json').write_text(json.dumps({d.metadata['Name']:d.version for d in distributions() if d.metadata['Name']},indent=2))
    try:
        if not args.smoke:
            status['state']='baseline_validation'; save()
            old=YOLO(ROOT/'models/best.pt')
            old_data=old_model_eval_data(data,old.names,out/'old_eval_dataset')
            baseline=old.val(data=str(old_data),split='val',device=0,batch=args.batch,
                     imgsz=640,workers=args.workers,project=str(out),name='baseline_val',plots=True)
            (out/'baseline_val.json').write_text(json.dumps(metric_report(baseline),indent=2,default=str))
        status['state']='training'; save()
        model=YOLO(ROOT/'models/yolo26n.pt')
        def epoch_complete(trainer):
            status.update(state='training',epoch=min(trainer.epoch+1,args.epochs),metrics=trainer.metrics)
            save()
        model.add_callback('on_fit_epoch_end',epoch_complete)
        counter={'batch':0}
        def epoch_started(trainer):
            counter['batch']=0
        def batch_progress(trainer):
            counter['batch']+=1
            if counter['batch'] == 1 or counter['batch'] % 50 == 0:
                status.update(state='training',epoch=trainer.epoch+1,batch=counter['batch'],
                              batches_per_epoch=len(trainer.train_loader),
                              gpu_memory_gb=round(torch.cuda.memory_allocated()/1e9,3))
                save()
        model.add_callback('on_train_batch_end',batch_progress)
        model.add_callback('on_train_epoch_start',epoch_started)
        model.train(trainer=OcclusionTrainer,data=str(data),device=0,imgsz=640,epochs=args.epochs,
                    batch=args.batch,workers=args.workers,project=str(project),name=args.name,exist_ok=True,
                    optimizer='AdamW',lr0=.001,lrf=.05,cos_lr=True,weight_decay=.0005,patience=12,
                    seed=42,deterministic=True,amp=False,cache=False,plots=True,save=True,save_period=5,
                    fraction=args.fraction,mosaic=.3,close_mosaic=min(10,args.epochs),mixup=0.0,
                    cutmix=0.0,degrees=15,translate=.1,scale=.25,perspective=.0003,
                    fliplr=0.0,flipud=0.0,hsv_h=.008,hsv_s=.25,hsv_v=.35,freeze=None)
        if not args.smoke:
            status['state']='final_evaluation'; save()
            # Test split is opened only after checkpoint selection using validation.
            for label,weights in [('new',out/'weights/best.pt'),('old',ROOT/'models/best.pt')]:
                eval_data=old_data if label=='old' else data
                metric=YOLO(weights).val(data=str(eval_data),split='test',device=0,imgsz=640,batch=args.batch,
                        workers=args.workers,project=str(out),name=f'{label}_test',plots=True)
                (out/f'{label}_test.json').write_text(json.dumps(metric_report(metric),indent=2,default=str))
            exported=YOLO(out/'weights/best.pt').export(format='onnx',imgsz=640,device=0,simplify=False,opset=20)
            status['exported_onnx']=str(exported)
        status['state']='completed'; save()
    except Exception as exc:
        status.update(state='failed',error=repr(exc)); save()
        raise


if __name__=='__main__':
    main()
