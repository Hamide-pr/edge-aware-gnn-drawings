"""Figures and tables from saved experiments (training curves, learning curves,
per-class F1 and ablations).
"""
import csv, json, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import MODEL_NAME, experiments, plots_root, read_json, write_json, new_folder

BLUE, ORANGE, GREEN, GREY = '#2563a6', '#d46a24', '#25836e', '#8494a5'


def _latest(task, kind, required):
    found = sorted(experiments(task).glob(f'{kind}_*/{required}'), key=lambda p: p.stat().st_mtime)
    return found[-1].parent if found else None


def _save(fig, folder, name, formats, dpi, files):
    fig.tight_layout()
    for ext in formats:
        path = Path(folder) / f'{name}.{ext}'; fig.savefig(path, dpi=dpi, facecolor='white', bbox_inches='tight'); files.append(str(path))
    plt.close(fig)


def _history(run):
    path = Path(run) / 'history.csv'
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return [{k: (float(v) if v != '' else np.nan) for k, v in r.items()} for r in csv.DictReader(f)]


def _load_study(folder):
    cfg = read_json(folder / 'study_config.json'); rows = read_json(folder / 'runs.json')
    ens = read_json(folder / 'ensembles.json') if (folder / 'ensembles.json').is_file() else []
    for r in rows:
        run = Path(r['run']); run = run if run.is_dir() else folder / run.name
        r['folder'] = run; r['best'] = read_json(run / 'best_metrics.json'); r['history'] = _history(run)
    for e in ens:
        metrics_file = folder / f"ensemble_train{e['size']}_subset{e['subset_seed']}" / 'metrics.json'
        e['report'] = read_json(metrics_file) if metrics_file.is_file() else None
    return cfg, rows, ens


def epoch_curves(rows, sizes, label, out, fmt, dpi, files):
    fig, axes = plt.subplots(2, len(sizes), figsize=(4.2 * len(sizes), 6.5), squeeze=False, sharex='col')
    for col, size in enumerate(sizes):
        runs = [r for r in rows if r['size'] == size and r['history']]
        if not runs:
            continue
        length = int(max(r['history'][-1]['epoch'] for r in runs)); epochs = np.arange(1, length + 1)
        for row_i, keys, ylabel in [(0, ('train_loss', 'val_loss'), 'Loss'), (1, ('train_macro_f1', 'val_macro_f1'), 'Macro-F1')]:
            ax = axes[row_i, col]
            for key, color, name in zip(keys, [BLUE, ORANGE], ['Training', 'Validation']):
                data = np.full((len(runs), length), np.nan)
                for j, r in enumerate(runs):
                    for point in r['history']:
                        data[j, int(point['epoch']) - 1] = point[key]
                    ok = np.isfinite(data[j]); ax.plot(epochs[ok], data[j][ok], color=color, alpha=.15, lw=.7)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    mean = np.nanmean(data, 0)
                ok = np.isfinite(mean); ax.plot(epochs[ok], mean[ok], color=color, lw=2, label=name + ' mean')
            if row_i == 1:
                for r in runs:
                    h = {int(p['epoch']): p for p in r['history']}
                    if int(r['epoch']) in h:
                        ax.scatter(int(r['epoch']), h[int(r['epoch'])]['val_macro_f1'], marker='*', color=ORANGE, s=50, zorder=5)
                ax.set_ylim(0, 1); ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel); ax.grid(alpha=.18)
        axes[0, col].set_title(f'{size} training groups | {len(runs)} seeds')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{label} — training histories (stars: best validation epoch)')
    _save(fig, out, '01_epoch_curves', fmt, dpi, files)


def learning_curve(rows, ens, sizes, label, out, fmt, dpi, files):
    table = []
    for s in sizes:
        cell = [r for r in rows if r['size'] == s]; e = next((x for x in ens if x['size'] == s), {})
        table.append(dict(size=s, seeds=len(cell), train_mean=np.mean([r['train_macro_f1'] for r in cell]),
                          val_mean=np.mean([r['validation_macro_f1'] for r in cell]),
                          val_std=np.std([r['validation_macro_f1'] for r in cell]),
                          val_exact_mean=np.mean([r['validation_exact_match'] for r in cell]),
                          ensemble_macro_f1=e.get('macro_f1', np.nan), ensemble_exact=e.get('exact_match_accuracy', np.nan)))
    with (out / 'learning_curve_table.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    xs = np.array(sizes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(xs, [t['train_mean'] for t in table], 'o-', color=BLUE, label='Training (mean)')
    axes[0].errorbar(xs, [t['val_mean'] for t in table], yerr=[t['val_std'] for t in table], fmt='o-', capsize=4,
                     color=ORANGE, label='Validation (mean ± seed SD)')
    axes[0].plot(xs, [t['ensemble_macro_f1'] for t in table], 'D--', color=GREEN, label='Validation (ensemble)')
    axes[0].set(xlabel='Training groups', ylabel='Macro-F1', ylim=(0, 1), xticks=sizes); axes[0].legend(fontsize=8)
    axes[1].plot(xs, [t['train_mean'] - t['val_mean'] for t in table], 'o-', color='#8753a3')
    axes[1].axhline(0, color='#888', lw=.8); axes[1].set(xlabel='Training groups', ylabel='Training − validation macro-F1', xticks=sizes)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle(f'{label} — data-size learning curve'); _save(fig, out, '02_learning_curve', fmt, dpi, files)
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); seeds = sorted({r['seed'] for r in rows})
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(seeds), 2)))
    for j, seed in enumerate(seeds):
        pts = [r for r in rows if r['seed'] == seed]
        ax.scatter([sizes.index(r['size']) + (j - (len(seeds) - 1) / 2) * .06 for r in pts],
                   [r['validation_macro_f1'] for r in pts], color=colors[j], s=40, label=f'Seed {seed}')
    ax.scatter([sizes.index(t['size']) + .3 for t in table], [t['ensemble_macro_f1'] for t in table], marker='*', s=150,
               color=GREEN, edgecolors='black', linewidths=.5, label='Ensemble')
    ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel='Training groups', ylabel='Validation macro-F1',
           title=f'{label} — individual seeds and ensemble'); ax.grid(axis='y', alpha=.18); ax.legend(fontsize=8, ncol=3)
    _save(fig, out, '03_seeds_vs_ensemble', fmt, dpi, files)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(xs, [t['val_exact_mean'] for t in table], fmt='o-', color=BLUE, label='Individual mean')
    ax.plot(xs, [t['ensemble_exact'] for t in table], 'D--', color=GREEN, label='Ensemble')
    ax.set(xlabel='Training groups', ylabel='Validation exact-match accuracy', ylim=(0, 1), xticks=sizes,
           title=f'{label} — exact-match accuracy'); ax.grid(alpha=.18); ax.legend(fontsize=8)
    _save(fig, out, '08_exact_match_vs_size', fmt, dpi, files)


def class_figures(rows, ens, sizes, label, out, fmt, dpi, files):
    full = max(sizes); e = next((x for x in ens if x['size'] == full and x.get('report')), None)
    names = list(rows[0]['best']['validation']['per_class'])
    labels = [n.replace('_', ' ') for n in names]; y = np.arange(len(names))
    if e:
        values = e['report']['per_class']
        fig, axes = plt.subplots(1, 2, figsize=(12, max(4, .38 * len(names) + 1.5)), gridspec_kw={'width_ratios': [3, 1]})
        for delta, key, color in [(-.25, 'precision', BLUE), (0, 'recall', ORANGE), (.25, 'f1', GREEN)]:
            axes[0].barh(y + delta, [values[n][key] for n in names], height=.24, color=color, label=key.title())
        axes[0].set(yticks=y, yticklabels=labels, xlim=(0, 1.05), xlabel='Score'); axes[0].invert_yaxis(); axes[0].legend(ncol=3, fontsize=9)
        support = [values[n]['support'] for n in names]; axes[1].barh(y, support, color=GREY); axes[1].set_xscale('symlog', linthresh=1)
        axes[1].set(yticks=y, yticklabels=[], xlabel='Validation traces (log)'); axes[1].invert_yaxis()
        fig.suptitle(f'{label} — {full}-group ensemble, validation, threshold 0.5')
        _save(fig, out, '04_per_class_precision_recall_f1', fmt, dpi, files)
    runs = sorted([r for r in rows if r['size'] == full], key=lambda r: r['seed'])
    cols = [[r['best']['validation']['per_class'][n]['f1'] for n in names] for r in runs]; titles = [f"Seed {r['seed']}" for r in runs]
    if e:
        cols.append([e['report']['per_class'][n]['f1'] for n in names]); titles.append('Ensemble')
    matrix = np.array(cols).T
    fig, ax = plt.subplots(figsize=(1.3 * len(titles) + 3, .38 * len(names) + 1.5))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues', aspect='auto')
    ax.set(yticks=y, yticklabels=labels, xticks=range(len(titles)), xticklabels=titles, title=f'{label} — per-class validation F1')
    for i in range(len(names)):
        for j in range(len(titles)):
            ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', color='white' if matrix[i, j] > .6 else '#222', fontsize=8)
    fig.colorbar(image, ax=ax, label='F1'); _save(fig, out, '05_per_class_f1_by_seed', fmt, dpi, files)
    table = []
    for n in names:
        for s in sizes:
            vals = [r['best']['validation']['per_class'][n]['f1'] for r in rows if r['size'] == s]
            es = next((x for x in ens if x['size'] == s and x.get('report')), None)
            table.append(dict(class_name=n, size=s, f1_mean=float(np.mean(vals)), f1_std=float(np.std(vals)),
                              ensemble_f1=es['report']['per_class'][n]['f1'] if es else np.nan,
                              validation_support=rows[0]['best']['validation']['per_class'][n]['support']))
    with (out / 'per_class_learning_curve.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    ncol = min(4, len(names)); nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow), squeeze=False, sharex=True, sharey=True)
    for k, n in enumerate(names):
        ax = axes[k // ncol, k % ncol]; part = [t for t in table if t['class_name'] == n]
        ax.errorbar(sizes, [t['f1_mean'] for t in part], yerr=[t['f1_std'] for t in part], fmt='o-', ms=3, capsize=3, color=ORANGE)
        ax.plot(sizes, [t['ensemble_f1'] for t in part], 'D--', ms=3, color=GREEN)
        ax.set_title(f"{n.replace('_', ' ')} (val n={part[0]['validation_support']})", fontsize=9); ax.set_ylim(0, 1.02); ax.grid(alpha=.18)
    for k in range(len(names), nrow * ncol):
        axes[k // ncol, k % ncol].axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Training groups')
    fig.suptitle(f'{label} — per-class learning curves (orange: seed mean ± SD, green: ensemble)')
    _save(fig, out, '06_per_class_learning_curves', fmt, dpi, files)
    grid = np.array([[next(t['ensemble_f1'] if np.isfinite(t['ensemble_f1']) else t['f1_mean']
                           for t in table if t['class_name'] == n and t['size'] == s) for s in sizes] for n in names])
    fig, ax = plt.subplots(figsize=(1.2 * len(sizes) + 3, .38 * len(names) + 1.5))
    image = ax.imshow(grid, vmin=0, vmax=1, cmap='Blues', aspect='auto')
    ax.set(yticks=y, yticklabels=labels, xticks=range(len(sizes)), xticklabels=sizes, xlabel='Training groups',
           title=f'{label} — ensemble F1 per class and training size')
    for i in range(len(names)):
        for j in range(len(sizes)):
            ax.text(j, i, f'{grid[i, j]:.2f}', ha='center', va='center', color='white' if grid[i, j] > .6 else '#222', fontsize=8)
    fig.colorbar(image, ax=ax, label='F1'); _save(fig, out, '07_class_by_size_heatmap', fmt, dpi, files)


def f1_vs_examples(rows, label, out, fmt, dpi, files):
    """One point per class and training size: does F1 grow with the number of training examples?"""
    names = list(rows[0]['best']['validation']['per_class']); table = []
    for size in sorted({r['size'] for r in rows}):
        runs = [r for r in rows if r['size'] == size]
        counts = [read_json(Path(r['folder']) / 'config.json').get('class_positive_counts') for r in runs]
        if any(c is None for c in counts):
            continue
        for c, n in enumerate(names):
            support = runs[0]['best']['validation']['per_class'][n]['support']
            if support == 0:
                continue
            table.append(dict(class_name=n, size=size, training_traces=int(np.mean([x[c] for x in counts])),
                              f1_mean=float(np.mean([r['best']['validation']['per_class'][n]['f1'] for r in runs])),
                              validation_support=support))
    if not table:
        return
    with (out / 'f1_vs_training_examples.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    from scipy.stats import spearmanr
    x = np.array([t['training_traces'] for t in table]); y = np.array([t['f1_mean'] for t in table])
    rho = spearmanr(x, y).statistic if len(table) > 2 else np.nan
    fig, ax = plt.subplots(figsize=(8, 5)); sizes = sorted({t['size'] for t in table})
    colors = plt.cm.viridis(np.linspace(.15, .9, len(sizes)))
    for color, size in zip(colors, sizes):
        part = [t for t in table if t['size'] == size]
        ax.scatter([max(t['training_traces'], 1) for t in part], [t['f1_mean'] for t in part], color=color, s=30,
                   label=f'{size} training groups', alpha=.85)
    full = [t for t in table if t['size'] == max(sizes)]
    for t in full:
        ax.annotate(t['class_name'].replace('_', ' '), (max(t['training_traces'], 1), t['f1_mean']), fontsize=7,
                    xytext=(3, 2), textcoords='offset points')
    ax.set(xscale='log', xlabel='Training traces of the class (log)', ylabel='Validation F1 (seed mean)', ylim=(0, 1.02),
           title=f'{label} — per-class F1 vs training examples (Spearman rho = {rho:.2f})')
    ax.grid(alpha=.18); ax.legend(fontsize=8)
    _save(fig, out, '10_f1_vs_training_examples', fmt, dpi, files)


def ablation_figure(folder, out=None, formats=('png',), dpi=200, files=None):
    folder = Path(folder); summary = read_json(folder / 'ablation_summary.json'); cfg = read_json(folder / 'ablation_config.json')
    base = next(s for s in summary if s['variant'] == 'full_model')
    order = [base] + sorted([s for s in summary if s is not base], key=lambda s: s['mean'], reverse=True)
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(order) + 2), 4.8)); x = np.arange(len(order))
    ax.bar(x, [s['mean'] for s in order], yerr=[s['std'] for s in order], capsize=5,
           color=[GREEN] + [BLUE] * (len(order) - 1), alpha=.85)
    ax.scatter(x + .25, [s['ensemble'] for s in order], marker='*', s=110, color=ORANGE, edgecolors='black', linewidths=.4, label='Ensemble', zorder=5)
    for i, s in enumerate(order):
        ax.text(i, s['mean'] + s['std'] + .01, f"{s['mean']:.3f}" + ('' if s is base else f"\n({s['mean'] - base['mean']:+.3f})"),
                ha='center', va='bottom', fontsize=8)
    ax.set(xticks=x, ylabel='Validation macro-F1 (mean ± seed SD)', ylim=(0, 1.1),
           title=f"{cfg['model']} — ablations, task '{cfg['task']}', full training pool")
    ax.set_xticklabels([s['variant'].replace('_', ' ') for s in order], rotation=30, ha='right'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.18)
    files = [] if files is None else files
    _save(fig, out or folder, '09_ablation_comparison', formats, dpi, files)
    with Path(out or folder, 'ablation_table.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['variant', 'mean', 'std', 'ensemble', 'delta_vs_full_model', 'overrides'])
        w.writeheader()
        for s in order:
            w.writerow(dict(variant=s['variant'], mean=s['mean'], std=s['std'], ensemble=s['ensemble'],
                            delta_vs_full_model=s['mean'] - base['mean'], overrides=json.dumps(s['overrides'])))
    return files


def build_report(task, study=None, ablation=None, formats=('png',), dpi=220):
    study = Path(study) if study else _latest(task, 'learning_curve', 'runs.json')
    ablation = Path(ablation) if ablation else _latest(task, 'ablation', 'ablation_summary.json')
    if study is None and ablation is None:
        raise FileNotFoundError(f'No learning-curve or ablation experiments yet in {experiments(task)}')
    out = new_folder(plots_root(task), 'analysis'); files = []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    label = f'{MODEL_NAME} ({task})'
    if study is not None:
        cfg, rows, ens = _load_study(study); sizes = sorted({r['size'] for r in rows})
        epoch_curves(rows, sizes, label, out, formats, dpi, files)
        learning_curve(rows, ens, sizes, label, out, formats, dpi, files)
        class_figures(rows, ens, sizes, label, out, formats, dpi, files)
        f1_vs_examples(rows, label, out, formats, dpi, files)
    if ablation is not None:
        ablation_figure(ablation, out, formats, dpi, files)
    write_json(out / 'analysis_report.json', dict(model=MODEL_NAME, task=task, learning_curve_study=str(study) if study else None,
        ablation_study=str(ablation) if ablation else None, figures=files,
        note='Validation results only. Seed SD describes run-to-run variability. Test results come only from an explicit test evaluation.'))
    print(f'Saved {len(files)} figure files:', out, flush=True)
    return out
