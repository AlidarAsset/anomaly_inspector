# Quality Inspection Using Machine Learning and Computer Vision

A universal, unsupervised anomaly detection system for industrial
quality control. Three modern methods (PatchCore, EfficientAD, PaDiM)
share a single interface and the system works on any MVTec-style
dataset, with a built-in converter for VisA and Hugging Face parquet
dumps.

The system covers the full lifecycle: dataset upload, normalisation,
training, evaluation with calibrated thresholds, and single-image
inspection through both a CLI and a Streamlit web application.

## Project layout

```
quality_inspection_using_ml_and_cv/
    anodet/                       importable package
        data/                     loader + universal normaliser
        models/                   PatchCore, EfficientAD, PaDiM
        training/                 training runner with progress callbacks
        evaluation/               metrics + threshold calibration
        inference/                single-image inference helpers
        utils/                    paths, visualisation
    scripts/                      CLI entry points
        convert.py
        train.py
        evaluate.py
        visualize.py
        infer.py
    app/
        streamlit_app.py          web UI: upload -> train -> evaluate -> inspect
    data/<category>/              MVTec layout (auto-created)
    checkpoints/<category>/       per-category checkpoints
    results/<category>/           per-category metrics, thresholds, visuals
    thesis/                       LaTeX sources for the diploma project
```

## Install

```bash
pip install -r requirements.txt
# the parquet converter additionally needs:
pip install pyarrow
```

## Web application

The fastest way to use the system. Launches a local web app where any
non-technical user can upload a dataset, train models, and inspect
images.

```bash
streamlit run app/streamlit_app.py
```

The app has four pages:

1. **Datasets** -- upload a ZIP / parquet, or point at an existing
   folder; the system auto-detects the layout (MVTec, VisA, flat,
   parquet) and converts it to the canonical MVTec layout.
2. **Train** -- pick a prepared category, select any combination of the
   three models, watch a live progress bar.
3. **Evaluate** -- compute image and pixel AUROC, F1, and PRO scores,
   plus the F1-optimal decision threshold per model.
4. **Inspect** -- upload any image and see PASS / FAIL with anomaly
   heatmap and contoured defect region.

## Command-line usage

```bash
# Convert any dataset into MVTec layout
python -m scripts.convert --source candle.parquet --category candle
python -m scripts.convert --source /path/to/visa --category candle

# Train all three models
python -m scripts.train --data_root data --category candle --models all

# Or pick one
python -m scripts.train --data_root data --category candle --models padim

# Evaluate every trained model and calibrate thresholds
python -m scripts.evaluate --data_root data --category candle

# Generate ROC curves, score distributions, prediction panels
python -m scripts.visualize --data_root data --category candle

# Single-image inference
python -m scripts.infer --image my.png --category candle
```

Checkpoints land in `checkpoints/<category>/`, results in
`results/<category>/`. Categories never collide.

## Adding a new dataset

The system supports four input formats out of the box:

| Source                         | What it looks like                                                            |
|--------------------------------|-------------------------------------------------------------------------------|
| MVTec AD layout                | `train/good/`, `test/<defect>/`, `test/ground_truth/<defect>/`                |
| VisA layout                    | `Data/Images/Normal/`, `Data/Images/Anomaly/`, `Data/Masks/Anomaly/`          |
| Flat folder                    | `Normal/` and `Anomaly/` siblings                                             |
| Hugging Face parquet           | `image`, `label`, optional `mask`, `split`, `image_path` columns              |

ZIP archives are auto-extracted before normalisation.

## Adding a new model

Subclass `anodet.models.base.BaseAnomalyModel` and implement four
methods: `fit`, `predict`, `save`, `load`. Register the new class in
`anodet/models/__init__.py`. Every other component -- training runner,
evaluation, Streamlit UI, single-image inference -- works with it
automatically.

## Hardware

Designed for a 4 GB consumer GPU (NVIDIA RTX 3050 Laptop). Falls back
to CPU when CUDA is unavailable.

## License

MIT.
