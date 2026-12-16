"""Classification tasks (20, 16, 3 and 2 classes), mapped from the 22 label classes.

The labels on disk keep the 22 classes; a task maps them when the data are loaded.
"""
import numpy as np
from core.label_schema import CLASS_NAMES as SOURCE_CLASSES, LABEL_SCHEMA_VERSION


_GEOMETRY = {'geometry', 'hidden_geometry', 'thread_circle'}
_LINES = {'centre_lines', 'bend_lines_up', 'bend_lines_down', 'section_hatching', 'section_indicator'}

_TO_DIMENSIONS_16 = {'hole_callout', 'countersink', 'edge_rounding', 'surface_ra'}
_BEND = {'bend_lines_up': 'bend_lines', 'bend_lines_down': 'bend_lines'}

TASKS = {
    '16classes': {**_BEND, **{n: 'dimensions' for n in _TO_DIMENSIONS_16}, 'grinding': 'notes'},
    '20classes': {**_BEND, 'hole_callout': 'dimensions'},
    '3classes': {name: ('geometry' if name in _GEOMETRY else 'lines' if name in _LINES else 'annotation')
                 for name in SOURCE_CLASSES},
    '2classes': {name: ('geometry' if name in _GEOMETRY else 'non_geometry') for name in SOURCE_CLASSES},
}


def task_classes(task):
    """Target class names in a stable order (first appearance in source order)."""
    if task not in TASKS:
        raise ValueError(f'Unknown task {task!r}; choose one of {list(TASKS)}')
    names = []
    for source in SOURCE_CLASSES:
        target = TASKS[task].get(source, source)
        if target not in names:
            names.append(target)
    if task == '3classes':
        names = ['geometry', 'lines', 'annotation']
    if task == '2classes':
        names = ['geometry', 'non_geometry']
    return names


def task_matrix(task):
    """22 x C 0/1 matrix: source class -> task class."""
    names = task_classes(task)
    matrix = np.zeros((len(SOURCE_CLASSES), len(names)), np.float32)
    for i, source in enumerate(SOURCE_CLASSES):
        matrix[i, names.index(TASKS[task].get(source, source))] = 1
    return matrix


def map_targets(y, task):
    """OR-merge 22-class targets into a task. Unknown rows (all -1) stay unknown."""
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != len(SOURCE_CLASSES):
        raise ValueError(f'Expected N x {len(SOURCE_CLASSES)} source targets')
    unknown = np.all(y == -1, axis=1)
    valid = np.all((y == 0) | (y == 1), axis=1) & np.any(y == 1, axis=1)
    if not np.all(unknown | valid):
        raise ValueError('Invalid source targets')
    out = ((y == 1).astype(np.float32) @ task_matrix(task) > 0).astype(np.float32)
    out[unknown] = -1
    return out


def describe(task):
    """Readable mapping for manifests and reports."""
    return {target: [s for s in SOURCE_CLASSES if TASKS[task].get(s, s) == target]
            for target in task_classes(task)}
