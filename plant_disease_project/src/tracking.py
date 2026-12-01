import datetime
import json
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import WANDB_ENTITY, WANDB_MODE, WANDB_PROJECT

try:
    import wandb
    WANDB_OK = True
except ImportError:
    wandb = None
    WANDB_OK = False

METRIC_PREFIXES = [
    'train', 'val', 'lr', 'grad', 'weights', 'layers_grad', 'layers_weight', 'layers_ratio',
    'act', 'hist_weights', 'hist_grads', 'figures', 'time', 'gpu', 'best', 'perclass_f1', 'tables',
]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (datetime.datetime, datetime.date)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class ExperimentLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event, **fields):
        record = {'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'event': event}
        record.update(fields)
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, default=_json_default, ensure_ascii=False) + '\n')

    def read(self):
        if not self.path.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line.strip()]
        return pd.DataFrame(rows)

    def completed_run_ids(self):
        df = self.read()
        if df.empty or 'event' not in df:
            return set()
        return set(df.loc[df['event'] == 'run_completed', 'run_id'].dropna().tolist())


def init_run(name, group=None, job_type='training', config=None, tags=None, notes=None):
    if not WANDB_OK:
        return None
    try:
        run = wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=name, group=group, job_type=job_type,
            config=config or {}, tags=tags or [], notes=notes, reinit='finish_previous', mode=WANDB_MODE,
        )
        run.define_metric('epoch')
        run.define_metric('global_step')
        run.define_metric('batch/*', step_metric='global_step')
        for prefix in METRIC_PREFIXES:
            run.define_metric(f'{prefix}/*', step_metric='epoch')
        return run
    except Exception as e:
        print(f'[W&B] khởi tạo thất bại: {e}')
        return None


def finish_run(run, exit_code=0):
    if run is not None:
        try:
            run.finish(exit_code=exit_code)
        except Exception as e:
            print(f'[W&B] finish lỗi: {e}')


def log_fig(run, key, fig, epoch=None, path=None, close=True, dpi=130):
    if fig is None:
        return
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
    if run is not None:
        payload = {key: wandb.Image(fig)}
        if epoch is not None:
            payload['epoch'] = epoch
        run.log(payload)
    if close:
        plt.close(fig)


def log_df(run, key, df, epoch=None, path=None, max_rows=2000):
    if df is None or len(df) == 0:
        return
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    if run is not None:
        payload = {key: wandb.Table(dataframe=df.head(max_rows).reset_index(drop=True))}
        if epoch is not None:
            payload['epoch'] = epoch
        run.log(payload)


def log_scalars(run, payload):
    if run is not None:
        run.log(payload)


def log_artifact_files(run, name, kind, paths):
    if run is None:
        return
    art = wandb.Artifact(name, type=kind)
    added = 0
    for p in paths:
        p = Path(p)
        if p.exists():
            art.add_file(str(p))
            added += 1
    if added:
        run.log_artifact(art)


def set_summary(run, **kwargs):
    if run is None:
        return
    for k, v in kwargs.items():
        try:
            run.summary[k] = v
        except Exception:
            pass


def safe_call(label, fn, *args, logger=None, run_id=None, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print(f'[cảnh báo] {label} lỗi: {type(e).__name__}: {e}')
        if logger is not None:
            logger.log('viz_failed', run_id=run_id, label=label, error_type=type(e).__name__, error_message=str(e), traceback=traceback.format_exc())
        plt.close('all')
        return None
