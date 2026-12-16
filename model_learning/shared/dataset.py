"""Data loading and the fixed training/validation/test split used by all models.

All pages of one part are kept in the same subset.
"""
import csv, re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import hashlib, json, tempfile, uuid
import numpy as np
from .tasks import SOURCE_CLASSES, LABEL_SCHEMA_VERSION, TASKS, task_classes, describe, map_targets

MANIFEST_SCHEMA = 'TGO_learning_dataset_v2'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_replace(source, target, attempts=12):
    """Rename source -> target. On Windows another program (virus scanner, search indexer)
    may briefly lock a fresh file: wait and retry (~20 s in total) instead of failing.
    """
    import time
    source = Path(source); target = Path(target)
    for attempt in range(attempts):
        try:
            source.replace(target); return target
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.25 * 2 ** attempt, 4.0))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            temp = Path(f.name); f.write(text)
        safe_replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f') + '_' + uuid.uuid4().hex[:6]


def new_folder(root, kind):
    out = Path(root) / (kind + '_' + stamp())
    out.mkdir(parents=True, exist_ok=False)
    return out


def load_page(row, task='16classes', verify=True):
    """Return x, edge_index, edge_attr, y (task classes) and names for one drawing."""
    if verify:
        for name, path in row['files'].items():
            if digest(path) != row['file_sha256'][name]:
                raise ValueError(f"Changed {name}: {row['id']}; prepare a new dataset split")
    with np.load(row['files']['nodes'], allow_pickle=False) as f:
        x = f['features'].astype(np.float32); ids = f['trace_ids']; sha = str(f['source_sha256'].item())
        node_names = f['feature_names'].tolist()
    n = len(x)
    with np.load(row['files']['edges'], allow_pickle=False) as f:
        edge = f['edge_index']; attr = f['edge_attr'].astype(np.float32)
        if str(f['source_sha256'].item()) != sha or int(f['n_traces']) != n:
            raise ValueError('Node/edge lineage mismatch')
        edge_names = f['edge_feature_names'].tolist()
    with np.load(row['files']['labels'], allow_pickle=False) as f:
        if str(f['source_sha256'].item()) != sha or not np.array_equal(f['trace_ids'], np.arange(n)):
            raise ValueError('Label/graph lineage mismatch (labels belong to other traces)')
        names = f['class_names'].tolist(); schema = str(f['label_schema_version'].item())
        y22 = f['multilabel_targets'].astype(np.float32)
    if schema != LABEL_SCHEMA_VERSION or names != list(SOURCE_CLASSES):
        raise ValueError(f'Labels use schema {schema}; expected {LABEL_SCHEMA_VERSION} with the 22 current classes')
    if not np.array_equal(ids, np.arange(n)) or x.ndim != 2 or x.shape[1] != len(node_names):
        raise ValueError('Invalid node features or trace IDs')
    if y22.shape != (n, len(SOURCE_CLASSES)):
        raise ValueError('Invalid target shape')
    if edge.ndim != 2 or edge.shape[0] != 2 or not np.issubdtype(edge.dtype, np.integer):
        raise ValueError('Invalid edge index')
    if attr.shape != (edge.shape[1], len(edge_names)):
        raise ValueError('Invalid edge features')
    if edge.size and (edge.min() < 0 or edge.max() >= n):
        raise ValueError('Edge IDs out of range')
    if not np.isfinite(x).all() or not np.isfinite(attr).all():
        raise ValueError('Nonfinite graph inputs')
    y = map_targets(y22, task)
    if not (y >= 0).all(1).any():
        raise ValueError('No labelled traces')
    return dict(x=x, edge_index=edge.astype(np.int64), edge_attr=attr, y=y, y22=y22,
                names=task_classes(task), node_names=node_names, edge_names=edge_names, sha=sha)


def load_manifest(path):
    m = read_json(path)
    if m.get('schema') != MANIFEST_SCHEMA:
        raise ValueError('Unknown dataset manifest (make it with ACTION="prepare" in a model folder)')
    return m


def selected_ids(manifest, size, subset_seed=0):
    """Training drawing IDs for a learning-curve size ('full' = whole training pool)."""
    if size in ('full', None):
        size = max(manifest['training_sizes'])
    return manifest['splits']['training'][str(subset_seed)][str(int(size))]


def full_size(manifest):
    return max(manifest['training_sizes'])


def collect_rows(graph_root, annotation_root, groups_csv=None):
    """Find every graph page with labels. Reviewed labels are required."""
    graph_root = Path(graph_root); annotation_root = Path(annotation_root)
    if not graph_root.is_dir() or not annotation_root.is_dir():
        raise FileNotFoundError(f'Check graph root {graph_root} and annotation root {annotation_root}')
    mapping = {}
    if groups_csv:
        with Path(groups_csv).open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                part = r['part'].strip().casefold(); group = r['group'].strip().casefold()
                if not part or not group:
                    raise ValueError('Empty part/group in grouping CSV')
                if mapping.get(part, group) != group:
                    raise ValueError('Conflicting group mapping for ' + part)
                mapping[part] = group
    rows = []; errors = []; missing_labels = []; unimported = []; expected = None
    for nodes in sorted(graph_root.glob('*/*_03_graph/node_features.npz')):
        folder = nodes.parent; part = folder.parent.name
        match = re.fullmatch(re.escape(part) + r'_page([1-9]\d*)_03_graph', folder.name, re.I)
        if not match:
            errors.append(f'{folder}: unexpected graph folder'); continue
        page = match[1]; a = annotation_root / part / f'{part}_page{page}_05_labelling'
        review = a / 'reviewed' / 'review_metadata.npz'; automatic = a / 'label_evidence.npz'
        row = dict(id=f'{part}_page{page}', part=part, group=mapping.get(part.casefold(), part.casefold()))
        if review.is_file():
            labels = review; row['label_source'] = 'reviewed'
        elif automatic.is_file():
            labels = automatic; row['label_source'] = 'automatic'
            if (a / 'reviewed_labels_multilabel.json').is_file():
                unimported.append(row['id'])
        else:
            missing_labels.append(row['id']); continue
        files = dict(nodes=nodes, edges=folder / 'edges.npz', labels=labels)
        row['files'] = {k: str(p.resolve()) for k, p in files.items()}
        try:
            row['file_sha256'] = {k: digest(p) for k, p in files.items()}
            data = load_page(row, '16classes', verify=False)
            signature = (data['node_names'], data['edge_names'])
            expected = expected or signature
            if signature != expected:
                raise ValueError('Feature names differ from other drawings (rebuild graphs consistently)')
            y = data['y22']; labelled = (y >= 0).all(1)
            row.update(nodes=len(y), edges=int(data['edge_index'].shape[1]), labelled_nodes=int(labelled.sum()),
                       class_counts=(y == 1).sum(0).astype(int).tolist())
            rows.append(row)
        except Exception as exc:
            errors.append(f"{row['id']}: {type(exc).__name__}: {exc}")
    if errors:
        raise ValueError('Dataset rejected. Fix these inputs first:\n' + '\n'.join(errors))
    if not rows:
        raise ValueError('No labelled graph pages found')
    if unimported:
        print(f'WARNING: {len(unimported)} pages have a review JSON that was NOT imported, so their automatic '
              'labels are used. Run import_reviewed_labels first:', ', '.join(unimported), flush=True)
    return rows, expected, missing_labels


def _class_table(rows, counts_key, names):
    table = []
    for c, name in enumerate(names):
        positive = [r for r in rows if r[counts_key][c] > 0]
        table.append(dict(class_name=name, traces=int(sum(r[counts_key][c] for r in rows)),
                          drawings=len(positive), parts=len({r['part'] for r in positive}),
                          groups=len({r['group'] for r in positive})))
    return table


def class_statistics(graph_root, annotation_root, out_root, groups_csv=None):
    """Print and save per-class counts for the 22 source classes and every task."""
    rows, (node_names, edge_names), missing = collect_rows(graph_root, annotation_root, groups_csv)
    out = new_folder(out_root, 'class_statistics')
    for r in rows:
        y22 = load_page(r, '16classes', verify=False)['y22']
        for task in TASKS:
            r[f'counts_{task}'] = (map_targets(y22, task) == 1).sum(0).astype(int).tolist()
    report = dict(pages=len(rows), parts=len({r['part'] for r in rows}), groups=len({r['group'] for r in rows}),
                  traces=int(sum(r['nodes'] for r in rows)), labelled_traces=int(sum(r['labelled_nodes'] for r in rows)),
                  reviewed_pages=sum(r['label_source'] == 'reviewed' for r in rows),
                  automatic_pages=sum(r['label_source'] == 'automatic' for r in rows),
                  pages_without_labels=missing, node_features=len(node_names), edge_features=len(edge_names),
                  label_schema=LABEL_SCHEMA_VERSION,
                  source_classes=_class_table(rows, 'class_counts', SOURCE_CLASSES),
                  tasks={t: dict(mapping=describe(t), classes=_class_table(rows, f'counts_{t}', task_classes(t)))
                         for t in TASKS})
    write_json(out / 'class_statistics.json', report)
    for name, table in [('source_22', report['source_classes'])] + [(t, v['classes']) for t, v in report['tasks'].items()]:
        with (out / f'class_statistics_{name}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    print(f"Pages {report['pages']} | parts {report['parts']} | groups {report['groups']} | "
          f"traces {report['traces']} ({100*report['labelled_traces']/max(report['traces'],1):.1f}% labelled)")
    print(f"Labels: {report['reviewed_pages']} reviewed | {report['automatic_pages']} automatic (no review needed)")
    if missing:
        print(f'WARNING: {len(missing)} pages have no labels at all and were left out:', ', '.join(missing))
    for title, table in [('22 source classes', report['source_classes'])] + \
            [(f'Task "{t}"', v['classes']) for t, v in report['tasks'].items()]:
        print(f'\n{title}:  class | traces | drawings | parts | groups')
        for r in table:
            flag = '   <-- fewer than 5 groups' if r['groups'] < 5 else ''
            print(f"  {r['class_name']}: {r['traces']} | {r['drawings']} | {r['parts']} | {r['groups']}{flag}")
    print('\nSaved:', out)
    return out


def balanced_holdout(presence, val, test, seed=42, time_limit=60):
    """Group-level split: every class keeps >=1 training group; holdout coverage maximised."""
    from scipy.optimize import milp, Bounds, LinearConstraint
    p = np.asarray(presence, float); n, c = p.shape; total = p.sum(0)
    z0 = 2 * n; d0 = z0 + 2 * c; nv = d0 + 2 * c
    cost = np.zeros(nv); rng = np.random.default_rng(seed); cost[:2 * n] = rng.random(2 * n) * 1e-4
    cost[z0:d0] = np.tile(-10000. - 100. / np.maximum(total, 1), 2)
    cost[d0:] = np.tile(1. / np.maximum(total, 1), 2)
    integrality = np.zeros(nv); integrality[:d0] = 1
    upper = np.full(nv, np.inf); upper[:d0] = 1
    for fold in range(2):
        upper[z0 + fold * c:z0 + (fold + 1) * c][total == 0] = 0
    rows = []; low = []; high = []
    def constraint(row, lo=-np.inf, hi=np.inf):
        rows.append(row); low.append(lo); high.append(hi)
    for fold, size in enumerate([val, test]):
        row = np.zeros(nv); row[fold * n:(fold + 1) * n] = 1; constraint(row, size, size)
    for i in range(n):
        row = np.zeros(nv); row[i] = row[n + i] = 1; constraint(row, hi=1)
    for k in range(c):
        if total[k] > 0:
            row = np.zeros(nv); row[:n] = p[:, k]; row[n:2 * n] = p[:, k]
            constraint(row, hi=total[k] - 1)
        for fold, size in enumerate([val, test]):
            row = np.zeros(nv); row[fold * n:(fold + 1) * n] = p[:, k]; row[z0 + fold * c + k] = -1
            constraint(row, lo=0)
            target = total[k] * size / n
            row = np.zeros(nv); row[fold * n:(fold + 1) * n] = p[:, k]; row[d0 + fold * c + k] = -1
            constraint(row, hi=target)
            row = np.zeros(nv); row[fold * n:(fold + 1) * n] = -p[:, k]; row[d0 + fold * c + k] = -1
            constraint(row, hi=-target)
    result = milp(cost, integrality=integrality, bounds=Bounds(np.zeros(nv), upper),
                  constraints=LinearConstraint(np.asarray(rows), np.asarray(low), np.asarray(high)),
                  options=dict(time_limit=float(time_limit), mip_rel_gap=.0001))
    if result.x is None:
        raise ValueError('No feasible split within the time limit: ' + str(result.message))
    v = np.flatnonzero(result.x[:n] > .5); t = np.flatnonzero(result.x[n:2 * n] > .5)
    tr = np.array([i for i in range(n) if i not in set(v) | set(t)])
    if len(v) != val or len(t) != test or set(v) & set(t) or np.any((total > 0) & (p[tr].sum(0) == 0)):
        raise RuntimeError('Solver assignment failed split validation')
    return v, t, tr, dict(method='constrained_group_multilabel_split', status=int(result.status),
                          message=str(result.message))


def prepare_split(graph_root, annotation_root, out_root, val=15, test=15, sizes=(40, 80, 120, 160),
                  subset_seeds=(0,), seed=42, groups_csv=None, time_limit=60):
    """Make the ONE fixed split. Every model and task reads this same manifest."""
    rows, (node_names, edge_names), missing = collect_rows(graph_root, annotation_root, groups_csv)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r['group']].append(r)
    keys = sorted(by_group); n = len(keys)
    if n - val - test < max(sizes):
        raise ValueError(f'{n} groups: {n-val-test} left for training, smaller than size {max(sizes)}. '
                         f'Lower the largest training size.')
    presence = np.array([np.any(np.array([r['class_counts'] for r in by_group[g]]) > 0, axis=0) for g in keys])
    print(f'Optimizing class-aware holdout across {n} groups...', flush=True)
    vi, ti, pool, detail = balanced_holdout(presence, val, test, seed, time_limit)
    def pages(indices):
        return [r['id'] for j in indices for r in by_group[keys[j]]]
    stages = sorted(set([*map(int, sizes), len(pool)]))
    training = {}
    for subset_seed in subset_seeds:
        gen = np.random.default_rng(subset_seed); remaining = list(gen.permutation(pool))
        ordered = []; covered = np.zeros(len(SOURCE_CLASSES), bool)
        weights = 1 / np.maximum(presence[pool].sum(0), 1)
        while remaining:
            gains = [float((presence[j] & ~covered) @ weights) + gen.random() * 1e-8 for j in remaining]
            chosen = remaining.pop(int(np.argmax(gains))); ordered.append(chosen); covered |= presence[chosen]
        training[str(subset_seed)] = {str(s): pages(ordered[:s]) for s in stages}
    splits = dict(validation=pages(vi), test=pages(ti), training=training)
    coverage = []
    for c, name in enumerate(SOURCE_CLASSES):
        coverage.append(dict(class_name=name, total_groups=int(presence[:, c].sum()),
                             training_groups=int(presence[pool, c].sum()),
                             validation_groups=int(presence[vi, c].sum()), test_groups=int(presence[ti, c].sum())))
    manifest = dict(schema=MANIFEST_SCHEMA, label_schema=LABEL_SCHEMA_VERSION, seed=seed,
                    source_class_names=list(SOURCE_CLASSES), tasks={t: describe(t) for t in TASKS},
                    node_names=node_names, edge_names=edge_names, rows=rows, splits=splits,
                    training_sizes=stages, subset_seeds=list(subset_seeds), class_coverage=coverage,
                    split_optimizer=detail, pages_without_labels=missing,
                    summary=dict(pages=len(rows), reviewed_pages=sum(r['label_source'] == 'reviewed' for r in rows),
                                 automatic_pages=sum(r['label_source'] == 'automatic' for r in rows), groups=n, validation_groups=val, test_groups=test,
                                 training_groups=len(pool)),
                    note='One split for every model and task. Task labels are mapped from the 22 source classes at load time.')
    out = new_folder(out_root, 'dataset')
    write_json(out / 'manifest.json', manifest)
    with (out / 'class_coverage.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(coverage[0])); w.writeheader(); w.writerows(coverage)
    print('Class | groups total | train | val | test')
    for r in coverage:
        print(f"  {r['class_name']}: {r['total_groups']} | {r['training_groups']} | {r['validation_groups']} | {r['test_groups']}")
    print('Training sizes (groups):', stages)
    print('Manifest:', out / 'manifest.json')
    return out / 'manifest.json'
