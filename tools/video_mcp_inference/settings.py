from pathlib import Path
import yaml

import bootstrap
from storage import config as download_config


def config(path=None):
    path = Path(path or bootstrap.ROOT / 'scripts/evaluation/model_inference.yaml').resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError('Inference configuration must be a YAML mapping')
    def relative(value):
        p = Path(value).expanduser()
        return str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    def integer(section, name, default, minimum=1):
        value = data.get(section, {}).get(name, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f'{section}.{name} must be an integer >= {minimum}')
        return value
    queue = data.get('slurm', {}).get('queue_mode', 'triple')
    if queue not in {'pli', 'dual', 'triple'}:
        raise ValueError('slurm.queue_mode must be pli, dual, or triple')
    end = data.get('inference', {}).get('end_frame')
    if end is not None and (type(end) is not int or end < 0):
        raise ValueError('inference.end_frame must be null or a nonnegative integer')
    return dict(path=str(path), download=download_config(relative(data.get('download_config', 'model_downloads.yaml'))),
        dataset=relative(data.get('dataset', '../../datasets/fable_test_data')),
        workers=integer('agent', 'workers', 3), timeout=integer('agent', 'timeout_seconds', 14400),
        queue_mode=queue, job_root=relative(data.get('slurm', {}).get('job_directory', '../../tools/video_mcp_inference/jobs')),
        max_attempts=integer('slurm', 'max_attempts_per_model', 3),
        build_download_bytes=integer('slurm', 'source_download_gb', 20) * 1_000_000_000,
        start_frame=integer('inference', 'start_frame', 0, 0), end_frame=end,
        frame_step=integer('inference', 'frame_step', 1))
