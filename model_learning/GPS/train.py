"""Training of one model. The test set is not used here."""
import csv, gc, platform, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from .common import (MODEL_NAME, new_run_folder, snapshot, load_manifest, load_page, selected_ids, full_size,
                     apply_ablation, ABLATION_DEFAULTS, check_ablation, metrics, task_classes, write_json, digest,
                     safe_replace)
from .model import build_model

DEFAULTS = dict(hidden=128, layers=3, dropout=.2, heads=4, attention='multihead', lr=.001, weight_decay=.0001, batch_size=4,
                optimizer='AdamW', epochs=500, patience=50, weighted=True, weight_cap=10., threshold=.5,
                tensorboard=True, train_eval_every=1, **ABLATION_DEFAULTS)


def device_for(name):
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use CUDA-enabled PyTorch, or set DEVICE="cpu" for tests.')
    return torch.device(name)


def fit_scaler(pages):
    """Training-subset-only z-score. Binary (0/1) columns are left unchanged."""
    out = {}
    for key in ['x', 'edge_attr']:
        arrays = [p[key] for p in pages]; n = sum(len(a) for a in arrays); dim = arrays[0].shape[1]
        mean = sum((a.astype(np.float64).sum(0) for a in arrays), np.zeros(dim)) / max(n, 1)
        variance = sum((((a.astype(np.float64) - mean) ** 2).sum(0) for a in arrays), np.zeros(dim)) / max(n, 1)
        std = np.sqrt(variance); binary = np.ones(dim, bool)
        for a in arrays:
            binary &= np.all((a == 0) | (a == 1), axis=0)
        mean[binary] = 0; std[binary] = 1; std[std < 1e-8] = 1
        out[key + '_mean'] = torch.tensor(mean, dtype=torch.float32); out[key + '_std'] = torch.tensor(std, dtype=torch.float32)
    return out


def to_data(page, scaler):
    return Data(x=(torch.from_numpy(page['x']) - scaler['x_mean']) / scaler['x_std'],
                edge_index=torch.from_numpy(page['edge_index']),
                edge_attr=(torch.from_numpy(page['edge_attr']) - scaler['edge_attr_mean']) / scaler['edge_attr_std'],
                y=torch.from_numpy(page['y']))


def load_pages(manifest, ids, task, cfg):
    rows = {r['id']: r for r in manifest['rows']}
    return [apply_ablation(load_page(rows[i], task), cfg) for i in ids]


@torch.no_grad()
def infer(model, loader, device, names, pos_weight=None):
    model.eval(); ys = []; ps = []; total = 0.; den = 0
    for data in loader:
        data = data.to(device); logits = model(data); mask = (data.y >= 0).all(1)
        if mask.any():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], data.y[mask], pos_weight=pos_weight, reduction='sum')
            total += float(loss); den += int(mask.sum()) * len(names)
        ys.append(data.y.cpu().numpy()); ps.append(logits.sigmoid().cpu().numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    report = metrics(y, p, names); report['loss'] = total / max(den, 1)
    return report, y, p


def train(manifest_path, task, size='full', seed=11, subset_seed=0, config=None, device='cuda', parent=None, trial=None,
          overfit_ids=None):
    """overfit_ids: sanity test only - train AND validate on these training drawings (never for results)."""
    manifest_path = Path(manifest_path).resolve(); m = load_manifest(manifest_path)
    cfg = {**DEFAULTS, **(config or {})}
    if set(cfg) - set(DEFAULTS):
        raise ValueError('Unknown configuration keys: ' + str(set(cfg) - set(DEFAULTS)))
    check_ablation(cfg)
    if cfg['threshold'] != .5:
        raise ValueError('Training uses threshold .5; tune decision rules only in evaluation on validation')
    if cfg['layers'] < 1 or cfg['epochs'] < 1 or cfg['patience'] < 1 or cfg['train_eval_every'] < 1:
        raise ValueError('Invalid training limits')
    if cfg['hidden'] % cfg['heads'] or cfg['attention'] not in ('multihead', 'performer'):
        raise ValueError('hidden must be divisible by heads' + (" and attention 'multihead'/'performer'" if 'attention' in cfg else ''))
    size = full_size(m) if size in ('full', None) else int(size)
    names = task_classes(task)
    train_ids = selected_ids(m, size, subset_seed); val_ids = m['splits']['validation']
    if overfit_ids:
        pool = set(selected_ids(m, 'full', subset_seed))
        if not set(overfit_ids) <= pool:
            raise ValueError('Overfit test may only use TRAINING drawings (never validation/test)')
        train_ids = list(overfit_ids); val_ids = list(overfit_ids); size = len(train_ids)
    elif set(train_ids) & set(val_ids) or set(train_ids) & set(m['splits']['test']):
        raise ValueError('Split leakage')
    dev = device_for(device)
    print('Training device: ' + (f'CUDA: {torch.cuda.get_device_name(dev)}' if dev.type == 'cuda' else 'CPU'), flush=True)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    kind = 'overfit_test' if overfit_ids else f'train{size}_subset{subset_seed}_seed{seed}'
    out = new_run_folder(task, kind) if parent is None else Path(parent)
    if parent is not None:
        out.mkdir(parents=True, exist_ok=False)
    snapshot(out)
    record = dict(model=MODEL_NAME, task=task, config=cfg, seed=seed, subset_seed=subset_seed, size=size,
                  manifest=str(manifest_path), manifest_sha256=digest(manifest_path), train_ids=train_ids,
                  validation_ids=val_ids, class_names=names, device=str(dev), torch_version=str(torch.__version__),
                  python=platform.python_version(), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                  overfit_test=bool(overfit_ids),
                  note=('SANITY TEST: trained and validated on the same drawing(s); not a result.' if overfit_ids
                        else 'No test predictions or metrics generated during training/tuning.'))
    write_json(out / 'config.json', record); write_json(out / 'status.json', dict(status='processing'))
    started = time.perf_counter(); model = None; tb = None
    try:
        if cfg['tensorboard']:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise RuntimeError('Install tensorboard, or set MODEL tensorboard=False in settings.py') from exc
            tb = SummaryWriter(log_dir=str(out / 'tensorboard'), flush_secs=10)
            tb.add_text('setup/configuration', str(record), 0)
        pages = load_pages(m, train_ids, task, cfg); val_pages = load_pages(m, val_ids, task, cfg)
        scaler = fit_scaler(pages)
        train_data = [to_data(p, scaler) for p in pages]; val_data = [to_data(p, scaler) for p in val_pages]
        loader = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
        train_eval = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
        validation = DataLoader(val_data, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
        positive = sum(((p['y'] == 1).sum(0) for p in pages), np.zeros(len(names)))
        labelled = sum(int((p['y'] >= 0).all(1).sum()) for p in pages)
        weights = np.clip((labelled - positive) / np.maximum(positive, 1), 1., cfg['weight_cap']) if cfg['weighted'] else np.ones(len(names))
        weights[positive == 0] = 1.
        pos_weight = torch.tensor(weights, dtype=torch.float32, device=dev)
        node_dim = pages[0]['x'].shape[1]; edge_dim = pages[0]['edge_attr'].shape[1]
        record.update(class_positive_counts=positive.astype(int).tolist(), pos_weight=weights.tolist(),
                      absent_training_classes=[names[i] for i in np.flatnonzero(positive == 0)],
                      node_dim=node_dim, edge_dim=edge_dim, node_names=pages[0]['node_names'], edge_names=pages[0]['edge_names'])
        write_json(out / 'config.json', record)
        model = build_model(cfg, node_dim, edge_dim, len(names)).to(dev)
        optim = getattr(torch.optim, cfg['optimizer'])(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        best = -1.; best_epoch = 0; stale = 0
        with (out / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['epoch', 'train_loss', 'val_loss', 'train_macro_f1', 'val_macro_f1',
                                                        'val_exact_match', 'seconds'])
            writer.writeheader()
            for epoch in range(1, cfg['epochs'] + 1):
                model.train()
                for data in loader:
                    data = data.to(dev); mask = (data.y >= 0).all(1)
                    if not mask.any():
                        continue
                    optim.zero_grad(set_to_none=True); logits = model(data)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], data.y[mask], pos_weight=pos_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optim.step()
                va, _, _ = infer(model, validation, dev, names, pos_weight)
                improved = va['macro_f1'] > best + 1e-6
                tr = None
                if improved or epoch == 1 or epoch % cfg['train_eval_every'] == 0:
                    tr, _, _ = infer(model, train_eval, dev, names, pos_weight)
                row = dict(epoch=epoch, train_loss=tr['loss'] if tr else '', val_loss=va['loss'],
                           train_macro_f1=tr['macro_f1'] if tr else '', val_macro_f1=va['macro_f1'],
                           val_exact_match=va['exact_match_accuracy'], seconds=time.perf_counter() - started)
                writer.writerow(row); stream.flush()
                if tb is not None:
                    for split, report in [('training', tr), ('validation', va)]:
                        if report is None:
                            continue
                        for key in ['loss', 'macro_f1', 'macro_f1_present', 'micro_f1', 'exact_match_accuracy']:
                            tb.add_scalar(f'{key}/{split}', report[key], epoch)
                        for name, values in report['per_class'].items():
                            tb.add_scalar(f'per_class_f1/{name}/{split}', values['f1'], epoch)
                    tb.flush()
                if improved:
                    best = va['macro_f1']; best_epoch = epoch; stale = 0
                    checkpoint = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, scaler=scaler,
                                      config=cfg, model=MODEL_NAME, task=task, class_names=names,
                                      node_dim=node_dim, edge_dim=edge_dim, manifest_sha256=record['manifest_sha256'],
                                      epoch=epoch, seed=seed, subset_seed=subset_seed, size=size, train_ids=train_ids)
                    temp = out / 'best.pending.pt'; torch.save(checkpoint, temp); safe_replace(temp, out / 'best.pt')
                    write_json(out / 'best_metrics.json', dict(epoch=epoch, training=tr, validation=va))
                else:
                    stale += 1
                if epoch == 1 or epoch % 10 == 0:
                    train_text = f'{tr["macro_f1"]:.4f}' if tr else '-'
                    print(f'{out.name}: epoch {epoch} train F1={train_text} val F1={va["macro_f1"]:.4f}', flush=True)
                if trial is not None:
                    trial.report(va['macro_f1'], epoch)
                    if trial.should_prune():
                        import optuna
                        raise optuna.TrialPruned()
                if stale >= cfg['patience']:
                    break
        write_json(out / 'status.json', dict(status='completed', best_epoch=best_epoch, last_epoch=epoch,
            stopped_early=bool(stale >= cfg['patience']), best_validation_macro_f1=best,
            seconds=time.perf_counter() - started, parameters=sum(p.numel() for p in model.parameters()),
            peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2) if dev.type == 'cuda' else None))
        if dev.type == 'cuda':
            print(f'Peak GPU memory: {torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB', flush=True)
        from .evaluate import plot_history
        plot_history(out)
        print('Saved run:', out, flush=True)
        return out, best
    except BaseException as exc:
        status = 'pruned' if type(exc).__name__ == 'TrialPruned' else 'failed'
        write_json(out / 'status.json', dict(status=status, error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()))
        raise
    finally:
        if tb is not None:
            tb.close()
        del model; gc.collect()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
