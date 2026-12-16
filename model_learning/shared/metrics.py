"""Evaluation metrics, the same for all models. Unlabelled traces are excluded."""
import numpy as np


def decode_predictions(probabilities, rule):
    """At most two labels; second requires high, similar top-two scores."""
    p = np.asarray(probabilities)
    if p.ndim != 2 or p.shape[1] < 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Expected finite N-by-C probabilities in [0,1]')
    single = float(rule['single_threshold']); dual = float(rule['dual_min']); gap = float(rule['max_gap'])
    if not (0 <= single <= dual <= 1 and 0 <= gap <= 1):
        raise ValueError('Invalid prediction rule thresholds')
    order = np.argsort(-p, axis=1, kind='stable'); rows = np.arange(len(p)); first = order[:, 0]
    accepted = p[rows, first] >= single
    result = np.zeros(p.shape, bool); result[rows, first] = accepted
    if p.shape[1] > 1:
        second = order[:, 1]
        both = accepted & (p[rows, second] >= dual) & ((p[rows, first] - p[rows, second]) <= gap + 1e-12)
        result[rows[both], second[both]] = True
    return result


def metrics(targets, probabilities, names, threshold=.5, predictions=None):
    y = np.asarray(targets); p = np.asarray(probabilities)
    if y.ndim != 2 or y.shape != p.shape or y.shape[1] != len(names):
        raise ValueError('Metric shapes/class order mismatch')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid metric probabilities')
    choices = p >= threshold if predictions is None else np.asarray(predictions)
    if choices.shape != y.shape or not np.all((choices == 0) | (choices == 1)):
        raise ValueError('Invalid prediction mask')
    mask = (y >= 0).all(1); y = y[mask] == 1; pred = choices[mask].astype(bool)
    if not len(y):
        raise ValueError('No labelled nodes to evaluate')
    tp = (y & pred).sum(0); fp = (~y & pred).sum(0); fn = (y & ~pred).sum(0)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(names), float), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(names), float), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(names), float), where=(2 * tp + fp + fn) > 0)
    support = y.sum(0); den = 2 * tp.sum() + fp.sum() + fn.sum()
    return dict(macro_f1=float(f1.mean()),
        macro_f1_present=float(f1[support > 0].mean()) if (support > 0).any() else 0.,
        micro_f1=float(2 * tp.sum() / den) if den else 0.,
        exact_match_accuracy=float(np.all(y == pred, axis=1).mean()),
        exact_match_correct=int(np.all(y == pred, axis=1).sum()),
        prediction_counts={str(k): int((pred.sum(1) == k).sum()) for k in [0, 1, 2]},
        predictions_over_two=int((pred.sum(1) > 2).sum()),
        reference_multilabel_nodes=int((y.sum(1) > 1).sum()), reference_over_two=int((y.sum(1) > 2).sum()),
        extra_positive_labels=int(fp.sum()), missed_positive_labels=int(fn.sum()),
        labelled_nodes=len(y), ignored_nodes=int((~mask).sum()),
        absent_class_policy=f'macro_f1 averages ALL {len(names)} classes; undefined F1=0; macro_f1_present uses classes with positive ground truth',
        per_class={name: dict(precision=float(precision[c]), recall=float(recall[c]), f1=float(f1[c]),
            support=int(support[c]), predicted=int(pred[:, c].sum()), tp=int(tp[c]), fp=int(fp[c]), fn=int(fn[c]))
            for c, name in enumerate(names)})
