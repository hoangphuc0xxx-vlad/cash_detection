"""Run with .venv/Scripts/python.exe tests/test_local_api.py."""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ['RENDER_ONLY'] = '0'

import cv2
import httpx
import numpy as np
import app.main as server


async def main():
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
        health = await client.get('/health')
        assert health.status_code == 200, health.text
        assert health.json()['is_custom_model'], health.text
        if os.environ.get('YOLO_DEVICE') == '0':
            assert health.json()['device'] == 'cuda:0', health.text
        page = await client.get('/')
        assert page.status_code == 200
        assert '`${RENDER_CLOUD_URL}/api/' not in page.text
        assert '>Local</span>' in page.text
        _, encoded = cv2.imencode('.png', np.zeros((640, 640, 3), dtype=np.uint8))
        files = {'file': ('blank.png', encoded.tobytes(), 'image/png')}
        prediction = await client.post('/api/v1/predict', files=files)
        assert prediction.status_code == 200, prediction.text
        data = prediction.json()
        assert data['is_custom_model']
        assert data['total_amount_vnd'] == 0, data
        visual = await client.post('/api/v1/predict/visualize', files=files)
        assert visual.status_code == 200
        assert visual.headers['content-type'] == 'image/jpeg'
        assert cv2.imdecode(np.frombuffer(visual.content, np.uint8), cv2.IMREAD_COLOR) is not None
        invalid = await client.post('/api/v1/predict', files={'file': ('bad.png', b'bad', 'image/png')})
        assert invalid.status_code == 400
        detector = server.detector
        try:
            server.detector = None
            assert (await client.get('/health')).status_code == 503
            assert (await client.post('/api/v1/predict', files=files)).status_code == 503
        finally:
            server.detector = detector
    print('PASS: local model, HTML, prediction, JPEG, invalid image and unavailable model')


if __name__ == '__main__':
    asyncio.run(main())
