"""Keep all images with the same capture date together; never augment validation/test."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'datasets/banknotes_v1'
    output=ROOT/'datasets/banknotes_grouped_v1'
    if output.exists():
        raise RuntimeError('Grouped dataset already exists; select a new version rather than overwrite splits')
    groups=defaultdict(list)
    records={}
    for path in sorted(source.glob('*/images/*')):
        match=re.match(r'IMG[_-]?(\d{8})[_-](\d{6})',path.name)
        group=match[1] if match else 'unknown_train_only'
        counts=np.zeros(9)
        for line in (path.parent.parent/'labels'/f'{path.stem}.txt').read_text().splitlines():
            if line.strip():
                counts[int(line.split()[0])]+=1
        groups[group].append(path)
        records[path]=counts
    keys=sorted(k for k in groups if k!='unknown_train_only')
    stats=np.array([np.concatenate(([len(groups[k])],sum((records[p] for p in groups[k]),np.zeros(9)))) for k in keys])
    target=np.array([.1,.2,.7])[:,None]*stats.sum(0)
    rng=np.random.default_rng(42)
    best=None
    for _ in range(10000):
        perm=rng.permutation(len(keys))
        cumulative=np.cumsum(stats[perm,0])
        end_test=int(np.abs(cumulative-target[0,0]).argmin())+1
        end_val=int(np.abs(cumulative-(target[0,0]+target[1,0])).argmin())+1
        sets=[perm[:end_test],perm[end_test:end_val],perm[end_val:]]
        values=np.array([stats[s].sum(0) for s in sets])
        if (values[:,1:]<40).any():
            continue
        score=float(np.mean(((values-target)/np.maximum(target,1))**2))
        if best is None or score<best[0]:
            best=(score,sets)
    if best is None:
        raise RuntimeError('Cannot construct grouped split with enough examples of every denomination')
    output.mkdir(parents=True)
    report={'grouping':'capture date inferred from filename; unknown filenames train only',
            'seed':42,'cross_split_capture_dates':0,'splits':{},
            'limitations':['Dates are a proxy for sessions, not verified camera/user identities.',
                           'Pretraining provenance of old best.pt is unknown; new model uses generic YOLO pretrained weights.']}
    config=yaml.safe_load((source/'data.yaml').read_text())
    for split,indices in zip(['test','val','train'],best[1]):
        dates=[keys[int(i)] for i in indices]
        files=[p for date in dates for p in groups[date]]
        if split=='train':
            files+=groups.get('unknown_train_only',[])
        counts=sum((records[p] for p in files),np.zeros(9))
        (output/f'{split}.txt').write_text('\n'.join(p.as_posix() for p in files)+'\n',encoding='utf-8')
        report['splits'][split]={'images':len(files),'capture_dates':dates,
                                 'instances':dict(zip(config['names'],map(int,counts)))}
    config.update(path=output.as_posix(),train='train.txt',val='val.txt',test='test.txt')
    (output/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    (output/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
