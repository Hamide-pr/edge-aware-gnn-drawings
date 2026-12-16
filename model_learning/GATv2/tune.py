"""Hyperparameter search with Optuna on the validation set."""
from pathlib import Path
import numpy as np
import optuna
from .common import MODEL_NAME, new_run_folder, snapshot, load_manifest, full_size, write_json, read_json, digest, experiments
from .train import train, DEFAULTS


def _unfinished_tuning(task, manifest_sha, size, seed, search, trials):
    """Latest tuning folder of this task with the same split/settings and no best_config.json yet."""
    for folder in sorted(experiments(task).glob('optuna_*'), key=lambda p: p.stat().st_mtime, reverse=True):
        if (folder / 'best_config.json').is_file() or not (folder / 'study.db').is_file():
            continue
        try:
            c = read_json(folder / 'study_config.json')
        except (OSError, ValueError):
            continue
        if (c.get('manifest_sha256'), c.get('size'), c.get('sampler_seed'), c.get('search'), c.get('trials')) == \
                (manifest_sha, size, seed, search, trials):
            return folder
    return None


def _fresh_run_folder(folder):
    """A run folder left by an interruption is renamed so that run can start again cleanly."""
    folder = Path(folder)
    if folder.exists():
        k = 1
        while folder.with_name(f'{folder.name}_interrupted{k}').exists():
            k += 1
        folder.rename(folder.with_name(f'{folder.name}_interrupted{k}'))
    return folder


def tune(manifest, task, size='full', trials=50, seed=42, device='cuda', finalists=3,
         confirm_seeds=(11, 22, 33), search=None, base_config=None, train_seed=11, subset_seed=0, resume=True):
    base = {**DEFAULTS, **(base_config or {})}
    if not search:
        raise ValueError('Provide TUNING search space in settings.py')
    if trials < 1 or finalists < 1 or not confirm_seeds or len(set(confirm_seeds)) != len(confirm_seeds):
        raise ValueError('Invalid tuning trial/finalist/seed settings')
    m = load_manifest(manifest); size = full_size(m) if size in ('full', None) else int(size)
    out = _unfinished_tuning(task, digest(manifest), size, seed, search, trials) if resume else None
    if out is not None:
        print('Resuming unfinished tuning:', out, flush=True)
    else:
        out = new_run_folder(task, 'optuna'); snapshot(out)
        write_json(out / 'study_config.json', dict(model=MODEL_NAME, task=task, manifest=str(Path(manifest).resolve()),
        manifest_sha256=digest(manifest), size=size, trials=trials, sampler_seed=seed, training_seed=train_seed,
        subset_seed=subset_seed, search=search, base_config=base, finalists=finalists,
        confirmation_seeds=list(confirm_seeds), objective='validation macro-F1, threshold 0.5'))
    storage = 'sqlite:///' + str((out / 'study.db').resolve()).replace('\\', '/')
    def open_study(sampler_seed):
        return optuna.create_study(direction='maximize', study_name=f'{MODEL_NAME}_{task}', storage=storage,
            sampler=optuna.samplers.TPESampler(seed=sampler_seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=20), load_if_exists=True)
    study = open_study(seed)
    if study.trials:
        study = open_study(seed + len(study.trials))
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
    done = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)))
    remaining = max(0, trials - done)
    print(f'Tuning {MODEL_NAME} / {task}: {done} trials already finished, {remaining} to go.', flush=True)

    def objective(trial):
        cfg = dict(base)
        for key, values in search.items():
            if key in ('lr', 'weight_decay'):
                cfg[key] = trial.suggest_float(key, *values, log=True)
            elif key == 'dropout':
                cfg[key] = trial.suggest_float(key, *values)
            else:
                cfg[key] = trial.suggest_categorical(key, values)
        folder = out / f'trial_{trial.number:03d}'; trial.set_user_attr('run', str(folder))
        try:
            _, score = train(manifest, task, size, train_seed, subset_seed, cfg, device, folder, trial)
            return score
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower():
                raise optuna.TrialPruned('GPU memory limit') from exc
            raise
    if remaining:
        study.optimize(objective, n_trials=remaining)
    complete = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value, reverse=True)
    if not complete:
        raise RuntimeError('No completed trials; inspect trial folders')
    confirmations = []
    for trial in complete[:finalists]:
        cfg = {**base, **trial.params}; scores = []; runs = []
        for model_seed in confirm_seeds:
            if model_seed == train_seed:
                score = float(trial.value); run = Path(trial.user_attrs['run'])
            else:
                folder = out / f'confirm_trial{trial.number}_seed{model_seed}'
                status = folder / 'status.json'
                if status.is_file() and read_json(status).get('status') == 'completed':
                    run = folder; score = float(read_json(status)['best_validation_macro_f1'])
                else:
                    run, score = train(manifest, task, size, model_seed, subset_seed, cfg, device, _fresh_run_folder(folder))
            scores.append(score); runs.append(str(run))
        confirmations.append(dict(trial=trial.number, config=cfg, runs=runs, mean=float(np.mean(scores)),
                                  std=float(np.std(scores)), scores=scores))
    winner = max(confirmations, key=lambda r: r['mean'])
    write_json(out / 'finalist_comparison.json', confirmations); write_json(out / 'best_config.json', winner['config'])
    print('Selected configuration:', out / 'best_config.json', flush=True)
    return out
