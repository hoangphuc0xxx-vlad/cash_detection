"""Audit the Roboflow export and build a canonical, deduplicated dataset without editing originals."""
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['1000', '2000', '5000', '10000', '20000', '50000', '100000', '200000', '500000']


def inspect(item):
    split, image, mapping = item
    result = dict(split=split, image=str(image.relative_to(ROOT)), source=image.name.split('.rf.')[0])
    im = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return dict(result, error='Unreadable image')
    result['pixel_hash'] = hashlib.sha256(im.tobytes()).hexdigest()
    thumb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16))
    result['dhash'] = np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes().hex()
    label = image.parent.parent / 'labels' / (image.stem + '.txt')
    if not label.exists():
        return dict(result, error='Missing label file; not silently treated as background')
    rows = []
    try:
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            values = [float(v) for v in line.split()]
            if len(values) != 5 or not np.isfinite(values).all():
                raise ValueError('Expected finite detection label: class x y w h')
            cls, x, y, w, h = values
            if cls != int(cls) or int(cls) not in mapping or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError('Invalid class or normalized box')
            if min(x-w/2, y-h/2) < -0.005 or max(x+w/2, y+h/2) > 1.005:
                raise ValueError('Bounding box outside image')
            rows.append([mapping[int(cls)], x, y, w, h])
    except ValueError as e:
        return dict(result, error=str(e))
    return dict(result, labels=rows, shape=list(im.shape[:2]))


def main():
    config = yaml.safe_load((ROOT / 'data.yaml').read_text())
    normalized = [str(int(float(n[:-1]) * 1000)) if n.endswith('k') else n for n in config['names']]
    mapping = {i: NAMES.index(n) for i, n in enumerate(normalized)}
    jobs = [(split, p, mapping) for split in ['test', 'valid', 'train']
            for p in sorted((ROOT / split / 'images').iterdir()) if p.suffix.lower() in {'.jpg', '.png', '.jpeg', '.webp'}]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(inspect, jobs))
    errors = [r for r in records if 'error' in r]
    if errors:
        (ROOT / '.tools/dataset-errors.json').write_text(json.dumps(errors, indent=2))
        raise RuntimeError(f'{len(errors)} invalid samples; inspect .tools/dataset-errors.json before training')
    (ROOT / '.tools/dataset-errors.json').write_text('[]')
    # Exact duplicates or reexports of the same source stay in a single split.
    # Preserve test first, then validation, removing their copies from training.
    hashes, sources, near = {}, {}, defaultdict(set)
    selected, removed, conflicts = [], [], []
    for r in records:
        near[r['dhash']].add(r['split'])
        previous = hashes.get(r['pixel_hash']) or sources.get(r['source'])
        if previous:
            removed.append(dict(image=r['image'], duplicate_of=previous['image']))
            if previous['pixel_hash'] == r['pixel_hash'] and previous['labels'] != r['labels']:
                conflicts.append([previous['image'], r['image']])
            continue
        hashes[r['pixel_hash']] = r
        sources[r['source']] = r
        selected.append(r)
    dest = ROOT / 'datasets/banknotes_v1'
    if dest.exists():
        raise RuntimeError(f'{dest} already exists; reuse it or explicitly choose a new preparation version')
    counts, instances, backgrounds = Counter(), defaultdict(Counter), Counter()
    for r in selected:
        split = {'valid': 'val'}.get(r['split'], r['split'])
        image = ROOT / r['image']
        idir, ldir = dest / split / 'images', dest / split / 'labels'
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        target = idir / image.name
        try:
            os.link(image, target)
        except OSError:
            shutil.copy2(image, target)
        (ldir / (image.stem + '.txt')).write_text('\n'.join(' '.join(map(str, row)) for row in r['labels']) + '\n')
        counts[split] += 1
        backgrounds[split] += not bool(r['labels'])
        instances[split].update(NAMES[row[0]] for row in r['labels'])
    prepared = dict(path=dest.as_posix(), train='train/images', val='val/images', test='test/images', names=NAMES, nc=9)
    (dest / 'data.yaml').write_text(yaml.safe_dump(prepared, sort_keys=False))
    report = dict(original_counts=dict(Counter(r['split'] for r in records)), prepared_counts=dict(counts),
                  instances={s: dict(v) for s,v in instances.items()}, backgrounds=dict(backgrounds),
                  class_mapping=mapping, removed_duplicates=removed, conflicting_duplicate_labels=conflicts,
                  cross_split_exact_dhash_groups=sum(len(v)>1 for v in near.values()),
                  caveats=['dHash equality is a screening signal, not proof of identical scenes.',
                           'Capture sessions are not identified: adjacent video frames may still cross splits.',
                           'Original held-out images were not collected independently for this project.'])
    (dest / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'removed_duplicates'}, indent=2), flush=True)
    print(f'Removed duplicates: {len(removed)}; data: {dest / "data.yaml"}', flush=True)


if __name__ == '__main__':
    main()
