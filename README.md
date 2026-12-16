# Edge-aware graph neural networks for line-level segmentation of mechanical drawings

Code for the paper:

> H. Pourrasoul Ouzi, M. Jonsson, M. Tarkian. *Edge-aware graph neural networks for line-level
> segmentation of mechanical drawings.* Advanced Engineering Informatics (under review).

A raster drawing is converted into traces (line pieces between junctions and corners), the traces
are connected in a graph with junction, continuation and context edges, and every trace is
classified with a graph neural network. GINE, which uses edge features, is compared with
GraphSAGE (the network type of EDGNet), GATv2 and GPS.

**Data.** The drawings used in the paper are confidential and are not included, and neither are
the traces, graphs, labels, data split or trained models derived from them.

## Installation

Python 3.10 or newer and an NVIDIA GPU with CUDA are needed: thinning and tracing run on the GPU
(graph construction and labelling can also run on the CPU with `USE_GPU = False`).

```bash
pip install -r requirements.txt
```

Install CuPy, PyTorch and PyTorch Geometric for your CUDA version, following their installation
guides.

## Folder structure

```
core/
  tracing/      Step 1-2: rendering, binarisation, thinning, junction repair, tracing
  graph/        Step 3:   trace graph (30 node features, 3 edge types, 14 edge features)
  labelling/    Step 4-5: labels from DXF layers, manual review, import of reviewed labels
  label_schema.py         label classes and DXF layer names
model_learning/
  shared/       data loading, split, tasks (20/16/3/2 classes), features, metrics
  GINE/  GraphSAGE/  GATv2/  GPS/     one folder per model (settings.py, run.py, ...)
data/           your drawings (not included)
  PDFs/<part>.pdf
  DXFs/<part>.DXF          only needed for labelling
output/         created by the scripts
```

## Usage

All commands are run from the project folder. The settings are at the top of each script
(or in `settings.py` for the models).

```bash
# 1. Render, binarise, thin and repair junctions   -> output/skeletons
python -m core.tracing.run_thinning
# 2. Trace extraction                               -> output/traces
python -m core.tracing.run_tracing
# 3. Trace graphs                                   -> output/graphs
python -m core.graph.run_build_graph
python -m core.graph.run_inspect_graph             # optional HTML viewer
# 4. Labels from the DXF layers                     -> output/labels
python -m core.labelling.run_label_batch
# 5. Review the labels in each page's annotations.html (in output/labels), save the exported
#    reviewed_labels_multilabel.json in the same folder, then
python -m core.labelling.import_reviewed_labels --batch-root output/labels --graph-root output/graphs
```

The layer names in `core/label_schema.py` (`LAYER_CLASS`) follow the CAD layer convention of
the drawings used in the paper. Adapt them to your own DXF files.

### Models

Set `ACTION` in `model_learning/<MODEL>/settings.py` and run, e.g.

```bash
python -m model_learning.GINE.run
```

1. In the GINE folder: `'stats'`, then `'prepare'` (the split is made once and shared by all models).
2. In each model folder: `'check'`, then `'auto'` (tuning, seed studies, ablations and plots for
   each task; the test set is not used).
3. At the end: `'test'` (final test evaluation) and `'visualize'`.

## Citation

```bibtex
@article{pourrasoulouzi2026edgeaware,
  author  = {Pourrasoul Ouzi, Hamideh and Jonsson, Marie and Tarkian, Mehdi},
  title   = {Edge-aware graph neural networks for line-level segmentation of mechanical drawings},
  journal = {Advanced Engineering Informatics},
  year    = {2026}
}
```

## Licence

MIT, see `LICENSE`.
