# Edge-aware graph neural networks for line-level segmentation of mechanical drawings

This repository contains the code for the paper *Edge-aware graph neural networks for line-level
segmentation of mechanical drawings*.

The method classifies every line of a raster mechanical drawing into semantic classes, such as
geometry, dimensions, centre lines, bend lines and notes. The drawing is first converted into
**traces** (line pieces between junctions and corners). The traces are then connected in a
**trace graph**, and each trace is classified with a **graph neural network** (GNN). The proposed
model, GINE, uses edge features that describe how two traces are related. It is compared with
GraphSAGE (the network type of EDGNet), GATv2 and GPS.

---

## Contents

1. [Pipeline](#pipeline)
2. [Repository structure](#repository-structure)
3. [Installation](#installation)
4. [Data](#data)
5. [Usage](#usage)
6. [Licence](#licence)

---

## Pipeline

| Step | What it does | Script | Output |
|---|---|---|---|
| 1. Preprocessing | Renders the PDF, binarises and thins it, repairs the junctions | `core/tracing/run_thinning.py` | `output/skeletons` |
| 2. Tracing | Splits the skeleton into traces | `core/tracing/run_tracing.py` | `output/traces` |
| 3. Graph construction | Builds the trace graph: 30 node features, 3 edge types, 14 edge features | `core/graph/run_build_graph.py` | `output/graphs` |
| 4. Labelling | Transfers class labels from the DXF layers to the traces | `core/labelling/run_label_batch.py` | `output/labels` |
| 5. Review | Imports the labels corrected by hand | `core/labelling/import_reviewed_labels.py` | `output/labels` |
| 6. Learning | Trains, tunes and evaluates the GNNs | `model_learning/<MODEL>/run.py` | `model_learning/<MODEL>/experiments` |

Steps 4 and 5 are only needed to create training labels. DXF files are never used as model input.

---

## Repository structure

```
.
├── core/
│   ├── tracing/          # steps 1-2: preprocessing and tracing
│   ├── graph/            # step 3: trace graph construction
│   ├── labelling/        # steps 4-5: labels from DXF layers and manual review
│   └── label_schema.py   # label classes and DXF layer names
├── model_learning/
│   ├── shared/           # data loading, split, tasks, features, metrics
│   ├── GINE/             # proposed model
│   ├── GraphSAGE/        # baseline (network type of EDGNet)
│   ├── GATv2/            # attention model
│   └── GPS/              # graph transformer
├── requirements.txt
└── LICENSE
```

Each model folder has the same files: `settings.py` (all settings), `run.py` (launcher),
`model.py`, `train.py`, `tune.py`, `study.py`, `evaluate.py` and `plots.py`.

---

## Installation

**Requirements:** Python 3.10 or newer and an NVIDIA GPU with CUDA. Preprocessing and tracing run on
the GPU. Graph construction and labelling can also run on the CPU (`USE_GPU = False`).

```bash
pip install -r requirements.txt
```

Install CuPy, PyTorch and PyTorch Geometric for your CUDA version, following their own
installation guides.

---

## Data

The drawings used in the paper are confidential and are **not included**, and neither is
anything derived from them (traces, graphs, labels, data split, results or trained models).

To use your own drawings, place them as follows:

```
data/
├── PDFs/   <part>.pdf    # drawings (one or more pages)
└── DXFs/   <part>.DXF    # only needed for labelling (step 4)
```

For pages after the first one, name the DXF files `<part>_page<N>.DXF`.

The DXF layer names in `core/label_schema.py` (`LAYER_CLASS`) follow the layer convention of the
drawings used in the paper. Adapt them to your own files.

---

## Usage

All commands are run from the project folder. The settings of each script are at the top of the
file.

### From drawing to trace graph

```bash
python -m core.tracing.run_thinning        # step 1
python -m core.tracing.run_tracing         # step 2
python -m core.graph.run_build_graph       # step 3
python -m core.graph.run_inspect_graph     # optional: view the graphs in the browser
```

### Labels

```bash
python -m core.labelling.run_label_batch   # step 4
```

Step 4 creates an `annotations.html` file for each page in `output/labels`. Open it in a browser,
correct the labels and export `reviewed_labels_multilabel.json` into the same folder. Then import
the reviewed labels:

```bash
python -m core.labelling.import_reviewed_labels --batch-root output/labels --graph-root output/graphs
```

### Training and evaluation

Each model is controlled by `ACTION` and `TASK` in its `settings.py`. Set them, then run:

```bash
python -m model_learning.GINE.run
```

The tasks are `16classes`, `20classes`, `3classes` and `2classes`.

| Order | Where | `ACTION` | What it does |
|---|---|---|---|
| 1 | GINE | `'stats'` | Class counts |
| 2 | GINE | `'prepare'` | Training/validation/test split, shared by all models (run once) |
| 3 | each model | `'check'` | Short test run |
| 4 | each model | `'auto'` | Tuning, learning curves, ablations and plots, without using the test set |
| 5 | each model | `'test'` | Final evaluation on the test set (run once) |
| 6 | each model | `'visualize'` | Images of the test predictions |

All actions are described at the top of each `settings.py`.

---

## Licence

This project is released under the MIT Licence. See [`LICENSE`](LICENSE).
