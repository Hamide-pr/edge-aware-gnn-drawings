"""Settings for GPS (GINE layers with global attention). Set ACTION, then run from the project folder:
    python -m model_learning.GPS.run

The split is the same as for GINE: run 'prepare' only in the GINE folder.

Order of the actions:
  'check'      short test run (5 epochs); CHECK uses the largest searched model
  'overfit'    sanity check: learn one training drawing
  'tune'       hyperparameter search on the validation set -> best_config.json
  'study_full' all training groups x 5 seeds, with ensemble (used in 'auto')
  'plots'      figures and tables of the latest experiments
  'evaluate'   evaluation on the validation set
  'test'       final evaluation on the test set (once, at the end)
  'visualize'  images of the test predictions
  'auto'       runs AUTO['plan'] unattended; finished steps are skipped after a restart

Results: model_learning/GPS/experiments/<TASK>/ and model_learning/GPS/plots/<TASK>/
"""
ACTION = 'check'
# 'auto' | 'stats' | 'prepare' | 'overfit' | 'check' | 'train' | 'tune' | 'study' | 'ablation' |
# 'plots' | 'evaluate' | 'test' | 'visualize' | 'tensorboard'
TASK = '16classes'    # '16classes' | '20classes' | '3classes' | '2classes' (see shared/tasks.py)
DEVICE = 'cuda'

# ACTION 'stats' / 'prepare'. The split is made once and used by all models.
DATA = {
    'graph_root': 'output/graphs',
    'annotation_root': 'output/labels',
    'validation_groups': 15,
    'test_groups': 15,
    'training_sizes': [40, 80, 120, 160],   # groups (parts); the full training set is added
    'subset_seeds': [0],
    'split_seed': 42,
    'split_time_limit': 60,
    'related_parts_csv': None,              # optional CSV 'part,group': related parts stay in one group
}
MANIFEST = None       # None = the shared split (model_learning/datasets/active_dataset.json)

MODEL = {             # start values; tuning replaces the searched ones
    'hidden': 128, 'layers': 3, 'heads': 4, 'dropout': 0.2,
    'attention': 'performer',   # 'multihead' (exact) or 'performer' (less memory)
    'lr': 0.001, 'weight_decay': 0.0001,
    'batch_size': 4, 'optimizer': 'AdamW',
    'epochs': 500, 'patience': 50,
    'weighted': True, 'weight_cap': 10.0, 'tensorboard': True, 'threshold': 0.5,
    'train_eval_every': 1,   # training-set F1 every n epochs
}

USE_TUNED_CONFIG = False   # True after tuning: use best_config.json of this TASK
TUNED_CONFIG_FILE = None   # None = latest tuning of this TASK
CONFIG_OVERRIDES = {}      # changes on top of the tuned configuration, e.g. {'epochs': 600}

TRAIN = {'size': 'full', 'seed': 11, 'subset_seed': 0}   # ACTION='train' (one run)
# ACTION='check': 5 epochs with the largest searched model (to check the GPU memory)
CHECK = {'epochs': 5, 'patience': 5, 'hidden': 256, 'layers': 4, 'heads': 4, 'batch_size': 4}
# ACTION='overfit': one training drawing (None = the first one), no regularisation
OVERFIT = {'drawings': None, 'config': {'epochs': 500, 'patience': 500, 'dropout': 0.0, 'weight_decay': 0.0,
                                        'lr': 0.003, 'batch_size': 1, 'weighted': False}}

TUNING = {
    'size': 'full', 'trials': 50, 'sampler_seed': 42, 'training_seed': 11, 'subset_seed': 0,
    'finalists': 3, 'confirmation_seeds': [11, 22, 33],
    'search': {
        'hidden': [64, 128, 256],
        'layers': [2, 3, 4],
        'heads': [2, 4],
        'dropout': [0.0, 0.4],
        'lr': [0.0001, 0.01],
        'weight_decay': [0.000001, 0.001],
        'batch_size': [1, 2, 4],
        'optimizer': ['Adam', 'AdamW'],
    },
}

STUDY = {'model_seeds': [11, 22, 33, 44, 55], 'subset_seeds': [0], 'sizes': None}   # sizes None = 40/80/120/160/all

ABLATIONS = {}

EVALUATION = {
    'split': 'validation',
    'allow_test': False,
    'runs': [],                 # [] = last 'train'/'check' run of this TASK
    'inspect_drawing': None,    # drawing ID -> HTML viewer of the predictions
    'decision_rule': {'mode': 'raw', 'file': None,
                      'search': {'single_threshold': [0.4, 0.5, 0.6], 'dual_min': [0.8, 0.85, 0.9, 0.95],
                                 'max_gap': [0.025, 0.05, 0.1]}},
}

# ACTION='test': final evaluation on the test set. Run it once, at the end.
TEST = {
    'allow_test': True,
    'tasks': ['16classes', '20classes', '3classes', '2classes'],
    'sizes': 'all',        # 'all' = every training size; 'full' = all training groups only
}

# ACTION='visualize': images of the test predictions (after ACTION='test')
VISUALIZE = {
    'test_folder': None,   # None = latest test results
    'tasks': None,         # None = all tasks
    'drawings': None,      # None = all test drawings
    'views': ['ground_truth', 'prediction', 'errors'],
    'formats': ['png', 'pdf'],
    'dpi': 300,
    'line_width': 0.5,
}

# ACTION='auto': all steps in order, unattended. The test set is not used.
AUTO = {
    'plan': [
        {'task': '16classes', 'steps': ['tune', 'study_full', 'plots']},
        {'task': '3classes',  'steps': ['tune', 'study_full', 'plots']},
        {'task': '2classes',  'steps': ['tune', 'study_full', 'plots']},
        {'task': '20classes', 'steps': ['study_full', 'plots'], 'config_from': '16classes'},
    ],
    'parallel_groups': None,     # None = one task after another
    'continue_on_error': True,
}

PLOTS = {'study': None, 'ablation': None, 'formats': ['png'], 'dpi': 220}   # None = latest of this TASK
TENSORBOARD = {'port': 6006, 'host': '127.0.0.1'}
