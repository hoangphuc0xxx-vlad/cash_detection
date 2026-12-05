"""CUDA inference for the fixed-size, non-end-to-end ONNX export in models/."""
import ast
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort


class OnnxGpuModel:
    device = 'cuda:0'

    def __init__(self, path):
        ort.preload_dlls(directory='')
        self.session = ort.InferenceSession(
            str(path), providers=[('CUDAExecutionProvider', {'device_id': 0})]
        )
        if self.session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('ONNX CUDA provider failed to initialize')
        self.session.disable_fallback()
        self.input = self.session.get_inputs()[0]
        self.height, self.width = self.input.shape[2:]
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        # Verify a CUDA kernel actually executes before reporting readiness.
        self.session.run(None, {self.input.name: np.zeros(self.input.shape, dtype=np.float32)})

    def predict(self, source, conf=0.25, iou=0.45, **kwargs):
        height, width = source.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized = cv2.resize(source, (round(width * scale), round(height * scale)))
        left = (self.width - resized.shape[1]) // 2
        top = (self.height - resized.shape[0]) // 2
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        predictions = self.session.run(None, {self.input.name: tensor})[0][0].T
        scores = predictions[:, 4:].max(axis=1)
        classes = predictions[:, 4:].argmax(axis=1)
        mask = scores >= conf
        predictions, scores, classes = predictions[mask], scores[mask], classes[mask]
        boxes = predictions[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2  # center xywh -> top-left xywh
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf, iou)
        detections = []
        for index in np.asarray(indices).reshape(-1):
            x, y, w, h = boxes[index]
            coords = np.array([x - left, y - top, x + w - left, y + h - top]) / scale
            coords[[0, 2]] = coords[[0, 2]].clip(0, width)
            coords[[1, 3]] = coords[[1, 3]].clip(0, height)
            detections.append(SimpleNamespace(
                cls=np.array([classes[index]]), conf=np.array([scores[index]]), xyxy=coords[None]
            ))
        return [SimpleNamespace(boxes=detections, names=self.names)]
