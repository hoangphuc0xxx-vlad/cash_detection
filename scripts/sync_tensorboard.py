"""Mirror a running Ultralytics results.csv to TensorBoard without restarting training."""
import argparse
import csv
import json
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]


def sync(run_dir: Path) -> int:
    csv_path = run_dir / 'results.csv'
    if not csv_path.exists():
        return 0
    log_dir = run_dir / 'tensorboard'
    state_path = log_dir / 'sync-state.json'
    log_dir.mkdir(exist_ok=True)
    last_epoch = json.loads(state_path.read_text()).get('last_epoch', 0) if state_path.exists() else 0
    with csv_path.open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    ready = []
    for row in rows:
        try:
            epoch = int(float(row['epoch']))
            scalars = {key.strip(): float(value) for key, value in row.items()
                       if key and key.strip() not in {'epoch', 'time'} and value and value.strip()}
        except (ValueError, TypeError, KeyError):
            continue  # The trainer may still be writing the final row.
        if epoch > last_epoch:
            ready.append((epoch, scalars))
    if not ready:
        return 0
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for epoch, scalars in ready:
            for name, value in scalars.items():
                writer.add_scalar(name, value, epoch)
        writer.flush()
    state_path.write_text(json.dumps({'last_epoch': ready[-1][0]}, indent=2))
    return len(ready)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='banknotes_occlusion_v2')
    parser.add_argument('--interval', type=int, default=10)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least 1')
    run_dir = ROOT / 'runs/retrain' / args.name
    if not run_dir.is_dir():
        parser.error(f'Run directory missing: {run_dir}')
    while True:
        count = sync(run_dir)
        if count:
            print(f'Synced {count} epoch(s) to {run_dir / "tensorboard"}', flush=True)
        if args.once:
            break
        status = run_dir / 'job-status.json'
        if status.exists() and json.loads(status.read_text()).get('state') in {'completed', 'failed', 'superseded'}:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
