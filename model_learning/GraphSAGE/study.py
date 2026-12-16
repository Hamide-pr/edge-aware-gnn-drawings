"""Learning curves with several seeds and ensembles, and ablation runs."""
from pathlib import Path
import numpy as np
from .common import (MODEL_NAME, new_run_folder, snapshot, load_manifest, full_size, check_ablation,
                     write_json, read_json, digest)
from .train import train, DEFAULTS
from .evaluate import evaluate_runs


def run_study(manifest, task, config=None, seeds=(11, 22, 33, 44, 55), subset_seeds=(0,), device='cuda',
              sizes=None, parent=None, kind='learning_curve'):
    m = load_manifest(manifest); cfg = {**DEFAULTS, **(config or {})}; check_ablation(cfg)
    full = full_size(m)
    sizes = [full if s in ('full', None) else int(s) for s in (sizes or m['training_sizes'])]
    if any(s not in m['training_sizes'] for s in sizes):
        raise ValueError(f'Sizes must be among the prepared sizes {m["training_sizes"]}')
    if len(set(seeds)) != len(seeds) or len(set(subset_seeds)) != len(subset_seeds):
        raise ValueError('Duplicate seeds')
    out = new_run_folder(task, kind) if parent is None else Path(parent)
    if parent is not None:
        out.mkdir(parents=True, exist_ok=False)
    snapshot(out)
    write_json(out / 'study_config.json', dict(model=MODEL_NAME, task=task, manifest=str(Path(manifest).resolve()),
        manifest_sha256=digest(manifest), config=cfg, seeds=list(seeds), subset_seeds=list(subset_seeds), sizes=sizes))
    rows = []; ensembles = []
    for size in sizes:
        ss = subset_seeds[:1] if size == full else subset_seeds
        for subset_seed in ss:
            runs = []
            for seed in seeds:
                run, score = train(manifest, task, size, seed, subset_seed, cfg, device, out / f'train{size}_subset{subset_seed}_seed{seed}')
                r = read_json(run / 'best_metrics.json'); runs.append(run)
                rows.append(dict(size=size, subset_seed=subset_seed, seed=seed, run=str(run), epoch=r['epoch'],
                                 train_macro_f1=r['training']['macro_f1'], validation_macro_f1=score,
                                 validation_exact_match=r['validation']['exact_match_accuracy']))
                write_json(out / 'runs.json', rows)
            _, report = evaluate_runs(manifest, runs, 'validation', device, out=out / f'ensemble_train{size}_subset{subset_seed}')
            ensembles.append(dict(size=size, subset_seed=subset_seed, macro_f1=report['macro_f1'],
                                  exact_match_accuracy=report['exact_match_accuracy'], models=[str(p) for p in runs]))
            write_json(out / 'ensembles.json', ensembles)
    summary = []
    for size in sizes:
        cell = [r for r in rows if r['size'] == size]
        summary.append(dict(size=size, runs=len(cell),
            train_mean=float(np.mean([r['train_macro_f1'] for r in cell])),
            validation_mean=float(np.mean([r['validation_macro_f1'] for r in cell])),
            validation_std=float(np.std([r['validation_macro_f1'] for r in cell])),
            ensemble=next((e['macro_f1'] for e in ensembles if e['size'] == size), None)))
    write_json(out / 'learning_curve_summary.json', summary)
    print(f'{kind} finished:', out, flush=True)
    return out


def run_ablations(manifest, task, config, variants, seeds=(11, 22, 33, 44, 55), device='cuda'):
    """Each variant = config overrides (ablation switches). All at the full training size."""
    if 'full_model' not in variants:
        variants = {'full_model': {}, **variants}
    for overrides in variants.values():
        check_ablation({**DEFAULTS, **overrides})
    out = new_run_folder(task, 'ablation'); snapshot(out)
    write_json(out / 'ablation_config.json', dict(model=MODEL_NAME, task=task, base_config={**DEFAULTS, **config},
                                                  variants=variants, seeds=list(seeds)))
    summary = []
    for name, overrides in variants.items():
        folder = run_study(manifest, task, {**config, **overrides}, seeds, (0,), device, ['full'],
                           parent=out / name, kind='ablation_variant')
        runs = read_json(folder / 'runs.json'); ens = read_json(folder / 'ensembles.json')[0]
        scores = [r['validation_macro_f1'] for r in runs]
        summary.append(dict(variant=name, overrides=overrides, folder=str(folder), seeds=[r['seed'] for r in runs],
                            scores=scores, mean=float(np.mean(scores)), std=float(np.std(scores)),
                            ensemble=ens['macro_f1']))
        write_json(out / 'ablation_summary.json', summary)
    base = next(s for s in summary if s['variant'] == 'full_model')
    for s in summary:
        s['delta_vs_full_model'] = s['mean'] - base['mean']
    write_json(out / 'ablation_summary.json', summary)
    from .plots import ablation_figure
    ablation_figure(out)
    print('Ablations finished:', out, flush=True)
    return out
