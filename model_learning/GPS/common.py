"""Paths and helpers for one model folder."""
from pathlib import Path
import shutil
from model_learning.shared.dataset import (digest, read_json, write_json, new_folder, safe_replace, load_page,
                                           load_manifest, selected_ids, full_size)
from model_learning.shared.tasks import task_classes
from model_learning.shared.metrics import metrics, decode_predictions
from model_learning.shared.features import NODE_GROUPS, ABLATION_DEFAULTS, check_ablation, apply_ablation

HOME = Path(__file__).resolve().parent
MODEL_NAME = HOME.name
PROJECT = HOME.parents[1]
SHARED = PROJECT / 'model_learning' / 'shared'
ACTIVE_DATASET = PROJECT / 'model_learning' / 'datasets' / 'active_dataset.json'


def experiments(task):
    return HOME / 'experiments' / task


def plots_root(task):
    return HOME / 'plots' / task


def state_file(task):
    return experiments(task) / 'active_state.json'


def project_path(value):
    value = Path(value)
    return value if value.is_absolute() else PROJECT / value


def resolve_manifest(setting=None):
    """Explicit setting, else the shared split made with ACTION "prepare"."""
    if setting:
        return project_path(setting)
    if not ACTIVE_DATASET.is_file():
        raise FileNotFoundError('No dataset split yet: run this model\'s run.py with ACTION="prepare" once')
    return project_path(read_json(ACTIVE_DATASET)['manifest'])


def snapshot(out):
    """Copy this model's code + shared code into the run folder (full traceability)."""
    hashes = {}
    sources = [*HOME.glob('*.py'), *SHARED.glob('*.py'), PROJECT / 'core' / 'label_schema.py']
    for source in sources:
        if not source.is_file():
            continue
        rel = source.relative_to(PROJECT); target = Path(out) / 'source' / rel
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
        hashes[str(rel).replace('\\', '/')] = digest(source)
    write_json(Path(out) / 'source_hashes.json', hashes)


def new_run_folder(task, kind):
    return new_folder(experiments(task), kind)
