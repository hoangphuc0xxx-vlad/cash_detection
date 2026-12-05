"""Old/new model evaluation must compare denomination names, not unrelated class IDs."""
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from scripts.train_banknotes import old_model_eval_data


def main():
    canonical=['1000','2000','5000','10000','20000','50000','100000','200000','500000']
    old={i:name for i,name in enumerate(sorted(canonical))}
    with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
        root=Path(temp)
        images,labels=root/'images',root/'labels'
        images.mkdir();labels.mkdir()
        files=[]
        for i,name in enumerate(canonical):
            image=images/f'{name}.jpg'
            image.write_bytes(b'test-file')
            (labels/f'{name}.txt').write_text(f'{i} 0.5 0.5 0.6 0.4\n')
            files.append(image.as_posix())
        for split in ['val','test']:
            (root/f'{split}.txt').write_text('\n'.join(files))
        config=root/'data.yaml'
        config.write_text(yaml.safe_dump(dict(path=root.as_posix(),val='val.txt',test='test.txt',names=canonical)))
        result=old_model_eval_data(config,old,root/'old_eval')
        converted=yaml.safe_load(result.read_text())
        for split in ['val','test']:
            for name in canonical:
                values=(result.parent/split/'labels'/f'{name}.txt').read_text().split()
                assert converted['names'][int(values[0])]==name
                assert values[1:]==['0.5','0.5','0.6','0.4']
    print('PASS: all nine denominations retain identity and boxes across class-order conversion')


if __name__=='__main__':
    main()
