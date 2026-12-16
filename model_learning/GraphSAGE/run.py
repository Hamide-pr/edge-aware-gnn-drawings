"""Launcher for this model. Set ACTION in settings.py, then run from the project folder:
    python -m model_learning.GraphSAGE.run
"""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_learning.GraphSAGE import settings as S
from model_learning.GraphSAGE.common import (MODEL_NAME, PROJECT, ACTIVE_DATASET, experiments, state_file, project_path,
                                       resolve_manifest, read_json, write_json, digest)
from model_learning.shared.tasks import TASKS


def serial(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def tensorboard_server(task):
    import time
    from tensorboard import program
    server = program.TensorBoard()
    server.configure(argv=['tensorboard', '--logdir', str(experiments(task)), '--port', str(S.TENSORBOARD['port']),
                           '--host', S.TENSORBOARD['host']])
    print('TensorBoard:', server.launch(), '(Ctrl+C stops it)', flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def tuned_config(task, manifest):
    """The tuned configuration of a task (made on THIS split)."""
    state = read_json(state_file(task)) if state_file(task).exists() else {}
    if not state.get('best_config') or state.get('tuning_manifest_sha256') != digest(manifest):
        raise ValueError(f'No tuned configuration for task {task!r} on this dataset split. Tune it first.')
    return read_json(state['best_config'])


def _auto_groups():
    """Check AUTO and return the task groups (each group = one process; tasks in a group run in order)."""
    plan = {item['task']: item for item in S.AUTO['plan']}
    groups = S.AUTO.get('parallel_groups') or [[item['task'] for item in S.AUTO['plan']]]
    listed = [t for g in groups for t in g]
    if sorted(listed) != sorted(plan):
        raise ValueError('AUTO parallel_groups must list every plan task exactly once')
    for g in groups:
        for i, task in enumerate(g):
            if task not in TASKS:
                raise ValueError(f'Unknown task in AUTO plan: {task!r}')
            source = plan[task].get('config_from')
            if source and source not in g[:i]:
                raise ValueError(f'{task} uses the tuned config of {source}: put {source} BEFORE it in the same group')
    return plan, groups


def run_auto_group(index):
    """One worker: run the tasks of group `index` in order. Progress per task -> restart skips finished steps."""
    import time, traceback
    from datetime import datetime
    plan, groups = _auto_groups()
    manifest = resolve_manifest(S.MANIFEST); sha = digest(manifest)
    root = experiments('_auto').parent; root.mkdir(parents=True, exist_ok=True)
    log_file = root / f'auto_log_group{index + 1}.txt'
    def log(text):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  [group {index + 1}] {text}"
        print(line, flush=True)
        with log_file.open('a', encoding='utf-8') as f:
            f.write(line + '\n')
    saved = {k: serial(v) for k, v in vars(S).items() if k.isupper() and not k.startswith('_')}
    log(f'start | {MODEL_NAME} | tasks {groups[index]} | dataset {manifest}')
    failed = []
    for task in groups[index]:
        item = plan[task]; experiments(task).mkdir(parents=True, exist_ok=True)
        progress_file = experiments(task) / 'auto_progress.json'
        progress = read_json(progress_file) if progress_file.exists() else {}
        for step in item['steps']:
            key = f'{task}:{step}'; done = progress.get(key, {})
            if done.get('status') == 'completed' and done.get('manifest_sha256') == sha:
                log(f'skip (already finished): {key}'); continue
            log(f'START {key}'); started = time.perf_counter()
            try:
                if step == 'tune':
                    from model_learning.GraphSAGE.tune import tune
                    t = S.TUNING; cfg = {**S.MODEL, **S.CONFIG_OVERRIDES}
                    out = tune(manifest, task, t['size'], t['trials'], t['sampler_seed'], S.DEVICE, t['finalists'],
                               t['confirmation_seeds'], t['search'], cfg, t['training_seed'], t['subset_seed'])
                    state = read_json(state_file(task)) if state_file(task).exists() else {}
                    state.update(best_config=str(out / 'best_config.json'), tuning_manifest_sha256=sha)
                    write_json(state_file(task), state)
                elif step in ('study', 'study_full', 'ablation'):
                    cfg = {**tuned_config(item.get('config_from', task), manifest), **S.CONFIG_OVERRIDES}
                    if step == 'ablation':
                        from model_learning.GraphSAGE.study import run_ablations
                        out = run_ablations(manifest, task, cfg, S.ABLATIONS, S.STUDY['model_seeds'], S.DEVICE)
                    else:
                        from model_learning.GraphSAGE.study import run_study
                        sizes = ['full'] if step == 'study_full' else S.STUDY['sizes']
                        out = run_study(manifest, task, cfg, S.STUDY['model_seeds'], S.STUDY['subset_seeds'], S.DEVICE, sizes)
                elif step == 'plots':
                    from model_learning.GraphSAGE.plots import build_report
                    study = progress.get(f'{task}:study', progress.get(f'{task}:study_full', {})).get('folder')
                    ablation = progress.get(f'{task}:ablation', {}).get('folder')
                    out = build_report(task, study, ablation, S.PLOTS['formats'], S.PLOTS['dpi'])
                else:
                    raise ValueError(f'Unknown AUTO step {step!r}')
                write_json(Path(out) / 'settings_used.json', {**saved, 'RESOLVED_MANIFEST': str(manifest), 'AUTO_STEP': key})
                hours = (time.perf_counter() - started) / 3600
                progress[key] = dict(status='completed', folder=str(out), manifest_sha256=sha, hours=round(hours, 2),
                                     finished=f'{datetime.now():%Y-%m-%d %H:%M}')
                write_json(progress_file, progress)
                log(f'DONE  {key} in {hours:.2f} h -> {out}')
            except Exception as exc:
                progress[key] = dict(status='failed', error=f'{type(exc).__name__}: {exc}', manifest_sha256=sha)
                write_json(progress_file, progress); failed.append(key)
                log(f'FAILED {key}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}')
                if not S.AUTO['continue_on_error']:
                    raise
                log(f'skipping the remaining steps of task {task}')
                break
    log('finished. ' + (f'FAILED steps: {failed}' if failed else 'All steps completed.'))
    return 1 if failed else 0


def run_auto():
    """Start one worker process per group (in parallel on the same GPU) and wait for all of them."""
    import os, subprocess, time
    from datetime import datetime
    plan, groups = _auto_groups()
    if len(groups) == 1:
        return run_auto_group(0)
    root = experiments('_auto').parent; root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', str(max(1, (os.cpu_count() or 4) // len(groups))))
    workers = []
    for i, g in enumerate(groups):
        output = (root / f'auto_output_group{i + 1}.txt').open('a', encoding='utf-8')
        process = subprocess.Popen([sys.executable, '-m', 'model_learning.GraphSAGE.run', '--auto-group', str(i)],
                                   cwd=str(PROJECT), env=env, stdout=output, stderr=subprocess.STDOUT)
        workers.append((i, g, process, output))
        print(f'Started group {i + 1}: {g}  (log: {root / f"auto_log_group{i + 1}.txt"})', flush=True)
    print('Running in parallel. Full training output: auto_output_group*.txt. Ctrl+C stops all groups.', flush=True)
    try:
        while any(p.poll() is None for _, _, p, _ in workers):
            time.sleep(30)
    except KeyboardInterrupt:
        print('Stopping all groups...', flush=True)
        for _, _, p, _ in workers:
            p.terminate()
    for i, g, p, output in workers:
        output.close()
        print(f"{datetime.now():%Y-%m-%d %H:%M}  group {i + 1} {g}: "
              f"{'all steps completed' if p.returncode == 0 else 'see FAILED in its log'}", flush=True)
    return root


def main():
    if '--auto-group' in sys.argv:
        sys.exit(run_auto_group(int(sys.argv[sys.argv.index('--auto-group') + 1])))
    action = S.ACTION.lower(); task = S.TASK
    if action == 'auto':
        return run_auto()
    if action == 'test':
        from model_learning.GraphSAGE.evaluate import run_test
        t = S.TEST
        return run_test(resolve_manifest(S.MANIFEST), t['tasks'], t['sizes'], S.DEVICE, t['allow_test'])
    if action == 'visualize':
        from model_learning.GraphSAGE.evaluate import visualize_test
        v = S.VISUALIZE
        return visualize_test(resolve_manifest(S.MANIFEST), project_path(v['test_folder']) if v['test_folder'] else None,
                              v['tasks'], v['drawings'], v['views'], v['formats'], v['dpi'], v['line_width'])
    if task not in TASKS:
        raise ValueError(f'Unknown TASK {task!r}; choose from {list(TASKS)}')
    if action not in ['stats', 'prepare', 'overfit', 'check', 'train', 'tune', 'study', 'ablation', 'plots', 'evaluate', 'tensorboard']:
        raise ValueError('Unknown ACTION in settings.py: ' + action)
    if action in ['stats', 'prepare']:
        from model_learning.shared.dataset import class_statistics, prepare_split
        d = S.DATA; root = PROJECT / 'model_learning' / 'datasets'
        groups = project_path(d['related_parts_csv']) if d['related_parts_csv'] else None
        if action == 'stats':
            return class_statistics(project_path(d['graph_root']), project_path(d['annotation_root']), root, groups)
        if ACTIVE_DATASET.is_file():
            raise ValueError('A shared split already exists (' + read_json(ACTIVE_DATASET)['manifest'] + '). All models must '
                             'use the same split. To make a new one on purpose, delete model_learning/datasets/active_dataset.json first.')
        manifest = prepare_split(project_path(d['graph_root']), project_path(d['annotation_root']), root,
                                 d['validation_groups'], d['test_groups'], d['training_sizes'], d['subset_seeds'],
                                 d['split_seed'], groups, d['split_time_limit'])
        write_json(ACTIVE_DATASET, dict(manifest=str(manifest.relative_to(PROJECT)).replace('\\', '/')))
        print('Shared split for all models:', ACTIVE_DATASET, flush=True)
        return manifest
    experiments(task).mkdir(parents=True, exist_ok=True)
    if action == 'tensorboard':
        return tensorboard_server(task)
    if action == 'plots':
        from model_learning.GraphSAGE.plots import build_report
        p = S.PLOTS
        return build_report(task, project_path(p['study']) if p['study'] else None,
                            project_path(p['ablation']) if p['ablation'] else None, p['formats'], p['dpi'])
    state = read_json(state_file(task)) if state_file(task).exists() else {}
    manifest = resolve_manifest(S.MANIFEST)
    if not manifest.is_file():
        raise FileNotFoundError('Dataset manifest not found: ' + str(manifest))
    cfg = dict(S.MODEL)
    if S.USE_TUNED_CONFIG and action in ['check', 'train', 'study', 'ablation']:
        config_file = project_path(S.TUNED_CONFIG_FILE) if S.TUNED_CONFIG_FILE else state.get('best_config')
        if not config_file:
            raise ValueError(f'No tuned configuration for task {task!r} yet. Run ACTION="tune" first.')
        if not S.TUNED_CONFIG_FILE and state.get('tuning_manifest_sha256') != digest(manifest):
            raise ValueError('The remembered tuning belongs to another dataset split. Tune again or set TUNED_CONFIG_FILE.')
        cfg = read_json(config_file)
    cfg.update(S.CONFIG_OVERRIDES)
    print(f'{MODEL_NAME} | task {task} | action {action} | dataset {manifest}', flush=True)
    if action == 'overfit':
        from model_learning.GraphSAGE.train import train
        from model_learning.GraphSAGE.common import load_manifest, selected_ids
        ids = S.OVERFIT['drawings'] or selected_ids(load_manifest(manifest), 'full')[:1]
        cfg.update(S.OVERFIT['config'])
        out, _ = train(manifest, task, 'full', 11, 0, cfg, S.DEVICE, overfit_ids=list(ids))
        v = read_json(Path(out) / 'best_metrics.json')['validation']
        print(f"Overfit test on {ids}: macro-F1 (classes present) = {v['macro_f1_present']:.4f}, "
              f"exact-match = {v['exact_match_accuracy']:.4f}. Close to 1 = the pipeline can learn. NOT a result.", flush=True)
        for name, c in v['per_class'].items():
            if c['support']:
                print(f"   {name}: F1 {c['f1']:.3f} (traces {c['support']})", flush=True)
    elif action in ['train', 'check']:
        from model_learning.GraphSAGE.train import train
        if action == 'check':
            cfg.update(S.CHECK)
        t = S.TRAIN
        out, _ = train(manifest, task, t['size'], t['seed'], t['subset_seed'], cfg, S.DEVICE)
        state['last_run'] = str(out); state['last_run_manifest_sha256'] = digest(manifest)
    elif action == 'tune':
        from model_learning.GraphSAGE.tune import tune
        t = S.TUNING
        out = tune(manifest, task, t['size'], t['trials'], t['sampler_seed'], S.DEVICE, t['finalists'],
                   t['confirmation_seeds'], t['search'], cfg, t['training_seed'], t['subset_seed'])
        state['best_config'] = str(out / 'best_config.json'); state['tuning_manifest_sha256'] = digest(manifest)
    elif action == 'study':
        from model_learning.GraphSAGE.study import run_study
        t = S.STUDY
        out = run_study(manifest, task, cfg, t['model_seeds'], t['subset_seeds'], S.DEVICE, t['sizes'])
    elif action == 'ablation':
        from model_learning.GraphSAGE.study import run_ablations
        out = run_ablations(manifest, task, cfg, S.ABLATIONS, S.STUDY['model_seeds'], S.DEVICE)
    else:
        from model_learning.GraphSAGE.evaluate import evaluate_runs, inspect_predictions
        e = S.EVALUATION; runs = [project_path(p) for p in e['runs']]
        if not runs:
            if not state.get('last_run'):
                raise ValueError('Set EVALUATION runs or complete a check/train run first.')
            if state.get('last_run_manifest_sha256') != digest(manifest):
                raise ValueError('Last run belongs to another dataset split')
            runs = [Path(state['last_run'])]
        options = dict(e.get('decision_rule', dict(mode='raw')))
        if options.get('file'):
            options['file'] = str(project_path(options['file']))
        out, _ = evaluate_runs(manifest, runs, e['split'], S.DEVICE, e['allow_test'], decision_options=options)
        if e['inspect_drawing']:
            inspect_predictions(manifest, out, e['inspect_drawing'])
    saved = {k: serial(v) for k, v in vars(S).items() if k.isupper() and not k.startswith('_')}
    saved['RESOLVED_MANIFEST'] = str(manifest)
    write_json(Path(out) / 'settings_used.json', saved); write_json(state_file(task), state)
    print('Finished:', out, flush=True)
    return out


if __name__ == '__main__':
    main()
