"""Label classes and the mapping from DXF layers to classes.

There are 22 classes; -1 marks an unlabelled trace. DXF layers are only used
to create the training labels, never as model input.
"""
import numpy as np

CLASS_NAMES = ['title_text', 'title_structure', 'geometry', 'notes', 'page_format', 'dimensions', 'centre_lines', 'bend_notes', 'bend_lines_up', 'surface_ra', 'section_hatching', 'section_indicator', 'thread_symbol', 'grinding', 'edge_treatment', 'weld_symbol', 'countersink', 'edge_rounding', 'hole_callout', 'hidden_geometry', 'bend_lines_down', 'thread_circle']
LAYER_CLASS = {'TITLE_TEXT': 0, 'TITLE': 1, 'OUTLINE_LASER': 2, 'HIDDEN_GEOMETRY': 19, 'NOTE': 3, 'FORMAT': 4, 'DIMENSION': 5, 'CEMTERLINE': 6, 'CENTERLINE': 6, 'CENTRELINE': 6, 'BEND_NOTE': 7, 'BEND_LINE_UP': 8, 'BEND_LINE_DOWN': 20, 'SURFACE_RA': 9, 'CROSS_SECTION': 10, 'SECTION': 11, 'THREAD_SYMBOL': 12, 'THREAD_CIRCLE': 21, 'GRINDING': 13, 'EDGE_TREATMENT': 14, 'WELD_SYMBOL': 15, 'COUNTERSINK': 16, 'EDGE_ROUNDING': 17, 'HOLE_CALLOUT': 18}
COLORS = ['#ff8ccd', '#ffbe59', '#42e87b', '#a9a0ff', '#b58b65', '#42ccff', '#fff270', '#fc8659', '#ed59ff', '#97e8d4', '#bc83ff', '#ff5252', '#f5c542', '#00b894', '#ff9f80', '#b8c6ff', '#00c9a7', '#d4e157', '#e0aaff', '#00a6ff', '#ff2c92', '#7fffd4']
NUM_CLASSES = len(CLASS_NAMES)
LABEL_SCHEMA_VERSION = "TGO_labels_22_multilabel_v4"
TEXT_AREA_CLASSES = frozenset((0, 3, 4, 5, 7, 9, *range(12, 19)))


def validate_labels(labels, n=None):
    values = np.asarray(labels)
    if values.ndim != 1 or (n is not None and len(values) != n):
        raise ValueError('Labels must have one value per trace in trace ID order')
    if not np.issubdtype(values.dtype, np.integer) or ((values < -1) | (values >= NUM_CLASSES)).any():
        raise ValueError(f'Labels must be integers in -1..{NUM_CLASSES-1}')
    return values.astype(np.int64, copy=False)


def multilabel_targets(labels, n=None):
    """NxC: 1 present, 0 absent; all -1 means unknown/ignored."""
    values=np.asarray(labels)
    if values.ndim==1:
        old=validate_labels(values,n)
        out=np.zeros((len(old),NUM_CLASSES),np.float32)
        rows=np.flatnonzero(old>=0);out[rows,old[rows]]=1
        out[old<0]=-1
        return out
    if values.ndim!=2 or values.shape[1]!=NUM_CLASSES or (n is not None and len(values)!=n):
        raise ValueError(f'Expected targets of shape (N,{NUM_CLASSES})')
    unknown=np.all(values==-1,axis=1)
    valid=np.all((values==0)|(values==1),axis=1)&np.any(values==1,axis=1)
    if not np.all(unknown|valid):
        raise ValueError('Each target row must contain 0/1 with at least one positive, or all -1')
    return values.astype(np.float32,copy=False)


COINCIDENT_PRIORITY = {
    LAYER_CLASS['OUTLINE_LASER']: {LAYER_CLASS['CROSS_SECTION'], LAYER_CLASS['FORMAT']},
    LAYER_CLASS['DIMENSION']: {LAYER_CLASS['CROSS_SECTION']},
}
