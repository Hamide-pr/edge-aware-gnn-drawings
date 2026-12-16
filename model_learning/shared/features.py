"""Node feature groups and ablation options, the same for all models."""
import numpy as np

NODE_GROUPS = {
    'position': ['row0', 'col0', 'row1', 'col1', 'row2', 'col2', 'row3', 'col3'],
    'shape': ['seg_ratio_0', 'seg_ratio_1', 'seg_ratio_2', 'chord_ratio', 'cos_ang_0', 'cos_ang_1',
              'log_curvature_1', 'log_curvature_2', 'curvature_log_std', 'closed_loop', 'bbox_elongation',
              'orientation_cos2', 'orientation_sin2'],
    'size': ['log_length_mm', 'log_bbox_row_mm', 'log_bbox_col_mm'],
    'stroke_width': ['stroke_width_mm'],
    'topology': ['start_branch_count', 'end_branch_count'],
    'context': ['dist_to_center', 'dist_to_nearest_edge', 'log_local_density'],
    'new_features': ['stroke_width_mm', 'orientation_cos2', 'orientation_sin2'],
    'non_edgnet': ['stroke_width_mm', 'orientation_cos2', 'orientation_sin2', 'closed_loop', 'log_bbox_row_mm',
                   'log_bbox_col_mm', 'bbox_elongation', 'curvature_log_std', 'start_branch_count',
                   'end_branch_count', 'dist_to_center', 'dist_to_nearest_edge', 'log_local_density'],
}
EDGE_COLUMNS_OF_GROUP = {'stroke_width': ['stroke_width_difference_mm'],
                         'new_features': ['stroke_width_difference_mm']}
EDGE_TYPE_COLUMNS = {'junction': 'shared_junction', 'continuation': 'possible_continuation',
                     'context': 'nearby_context'}
ABLATION_DEFAULTS = dict(drop_node_groups=[], drop_edge_types=[], edge_features='all')


def check_ablation(cfg):
    bad = set(cfg.get('drop_node_groups', [])) - set(NODE_GROUPS)
    if bad:
        raise ValueError(f'Unknown node groups {bad}; choose from {list(NODE_GROUPS)}')
    bad = set(cfg.get('drop_edge_types', [])) - set(EDGE_TYPE_COLUMNS)
    if bad:
        raise ValueError(f'Unknown edge types {bad}; choose from {list(EDGE_TYPE_COLUMNS)}')
    if cfg.get('edge_features', 'all') not in ('all', 'types_only', 'none'):
        raise ValueError("edge_features must be 'all', 'types_only' or 'none'")


def apply_ablation(page, cfg):
    """Return a copy of the page with features/edges removed. Labels never change."""
    check_ablation(cfg)
    page = dict(page)
    drop = {n for g in cfg.get('drop_node_groups', []) for n in NODE_GROUPS[g]}
    missing = drop - set(page['node_names'])
    if missing:
        raise ValueError(f'Node features not in graph: {sorted(missing)}')
    keep = [i for i, n in enumerate(page['node_names']) if n not in drop]
    if not keep:
        raise ValueError('Ablation removed every node feature')
    page['x'] = page['x'][:, keep]; page['node_names'] = [page['node_names'][i] for i in keep]
    names = list(page['edge_names']); attr = page['edge_attr']; ei = page['edge_index']
    drop_edge = {c for g in cfg.get('drop_node_groups', []) for c in EDGE_COLUMNS_OF_GROUP.get(g, [])}
    if drop_edge:
        keep_c = [i for i, n in enumerate(names) if n not in drop_edge]
        attr = attr[:, keep_c]; names = [names[i] for i in keep_c]
    if cfg.get('drop_edge_types'):
        cols = [names.index(EDGE_TYPE_COLUMNS[t]) for t in cfg['drop_edge_types']]
        keep_e = ~np.any(attr[:, cols] > .5, axis=1)
        attr = attr[keep_e]; ei = ei[:, keep_e]
    mode = cfg.get('edge_features', 'all')
    if mode == 'types_only':
        cols = [names.index(c) for c in EDGE_TYPE_COLUMNS.values()]
        attr = attr[:, cols]; names = list(EDGE_TYPE_COLUMNS.values())
    elif mode == 'none':
        attr = np.ones((attr.shape[0], 1), np.float32); names = ['constant']
    page['edge_attr'] = np.ascontiguousarray(attr, dtype=np.float32)
    page['edge_index'] = np.ascontiguousarray(ei); page['edge_names'] = list(names)
    return page
