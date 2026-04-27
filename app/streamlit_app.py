"""
app/streamlit_app.py


Multi-page Streamlit application that lets a user:

    1. Upload a dataset (ZIP / parquet / pre-extracted folder).
    2. Train any combination of the three models on it.
    3. Evaluate them and pick decision thresholds.
    4. Inspect any image and see PASS / FAIL with heatmap overlays.

Designed so a non-technical user can drive the full lifecycle without
touching the command line.

Run it with:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch

# Allow `import anodet` when running from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anodet.data import (
    GenericTestDataset, normalise_dataset,
)
from anodet.inference import (
    load_models_for_category, load_thresholds, prepare_image,
    run_inference, verdict,
)
from anodet.training import train_category
from anodet.utils.paths import (
    category_checkpoint_dir, category_dataset_dir,
    category_results_dir, list_categories,
)
from anodet.utils.visualisation import (
    denormalize, draw_contours, to_heatmap,
)



# Configuration


st.set_page_config(
    page_title="Anomaly Inspector",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_ROOT    = "data"
CKPT_ROOT    = "checkpoints"
RESULTS_ROOT = "results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


st.markdown(
    """
    <style>
        .verdict-pass { background:#e8f5e9; border:2px solid #43a047;
                        border-radius:10px; padding:16px; text-align:center; }
        .verdict-fail { background:#ffebee; border:2px solid #e53935;
                        border-radius:10px; padding:16px; text-align:center; }
        .verdict-unk  { background:#fff8e1; border:2px solid #fb8c00;
                        border-radius:10px; padding:16px; text-align:center; }
        .small-muted  { color:#777; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)



# Sidebar -- page navigation


with st.sidebar:
    st.title("Anomaly Inspector")
    st.caption("Universal unsupervised anomaly detection")
    st.markdown(f"Compute device: **{DEVICE.upper()}**")

    page = st.radio(
        "Page",
        ["Datasets", "Train", "Evaluate", "Inspect"],
        index=0,
    )

    st.divider()
    st.markdown("**Project paths**")
    st.code(
        f"data root      : {DATA_ROOT}\n"
        f"checkpoints    : {CKPT_ROOT}\n"
        f"results        : {RESULTS_ROOT}",
        language=None,
    )



# Page 1 -- Datasets


def page_datasets() -> None:
    st.header("Datasets")
    st.caption(
        "Upload any dataset and the system will normalise it into the "
        "MVTec layout used internally."
    )

    existing = list_categories(CKPT_ROOT)
    cats_on_disk = sorted(p.name for p in Path(DATA_ROOT).iterdir()
                          if p.is_dir()) if Path(DATA_ROOT).exists() else []
    st.markdown("**Categories already prepared on disk:**")
    if cats_on_disk:
        st.write(", ".join(f"`{c}`" for c in cats_on_disk))
    else:
        st.info(f"No category folders under `{DATA_ROOT}/` yet.")

    st.divider()
    st.subheader("Add a new category")

    method = st.radio(
        "How do you want to provide the dataset?",
        ["Upload ZIP / parquet", "Use an existing folder on disk"],
        horizontal=True,
    )

    category = st.text_input(
        "Category name (folder name)",
        placeholder="e.g. candle, vial, bottle, pcb",
    )
    train_ratio = st.slider(
        "Train ratio (fraction of normal images placed in train/good)",
        min_value=0.5, max_value=0.95, value=0.8, step=0.05,
        help="Only used when the source layout has no explicit split.",
    )
    overwrite = st.checkbox("Overwrite existing category folder", value=False)

    if method == "Upload ZIP / parquet":
        uploaded = st.file_uploader(
            "Upload dataset",
            type=["zip", "parquet"],
            help="Supported: MVTec/VisA ZIP, or a Hugging Face .parquet file.",
        )
        if st.button("Normalise dataset", type="primary",
                     disabled=(uploaded is None or not category)):
            if not category:
                st.error("Please provide a category name.")
                return
            if uploaded is None:
                st.error("Please upload a file.")
                return
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(uploaded.name).suffix,
            ) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            try:
                with st.spinner("Normalising dataset..."):
                    try:
                        out = normalise_dataset(
                            source=tmp_path,
                            out_root=DATA_ROOT,
                            category=category,
                            train_ratio=train_ratio,
                            overwrite=overwrite,
                        )
                        st.success(f"Done. Category root: `{out}`")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Conversion failed: {e}")
            finally:
                os.unlink(tmp_path)

    else:
        src = st.text_input(
            "Path to existing dataset folder",
            placeholder="/absolute/path/to/dataset_folder",
        )
        if st.button("Normalise dataset", type="primary",
                     disabled=(not src or not category)):
            with st.spinner("Normalising dataset..."):
                try:
                    out = normalise_dataset(
                        source=src,
                        out_root=DATA_ROOT,
                        category=category,
                        train_ratio=train_ratio,
                        overwrite=overwrite,
                    )
                    st.success(f"Done. Category root: `{out}`")
                    st.rerun()
                except Exception as e:
                    st.error(f"Conversion failed: {e}")



# Page 2 -- Train


def page_train() -> None:
    st.header("Train")
    st.caption("Pick a prepared category and the models you want to fit on it.")

    cats_on_disk = sorted(p.name for p in Path(DATA_ROOT).iterdir()
                          if p.is_dir()) if Path(DATA_ROOT).exists() else []
    if not cats_on_disk:
        st.warning("No prepared categories. Visit the Datasets page first.")
        return

    category = st.selectbox("Category", cats_on_disk)
    ckpt_dir = category_checkpoint_dir(CKPT_ROOT, category)
    already_trained = sorted(p.name for p in ckpt_dir.iterdir()) if ckpt_dir.exists() else []
    if already_trained:
        st.info("Existing checkpoints: " + ", ".join(f"`{f}`" for f in already_trained))

    cols = st.columns(3)
    with cols[0]:
        do_padim       = st.checkbox("PaDiM",       value=True)
    with cols[1]:
        do_patchcore   = st.checkbox("PatchCore",   value=False)
    with cols[2]:
        do_efficientad = st.checkbox("EfficientAD", value=False)

    chosen = []
    if do_padim:       chosen.append("padim")
    if do_patchcore:   chosen.append("patchcore")
    if do_efficientad: chosen.append("efficientad")

    with st.expander("Advanced training options"):
        img_size = st.selectbox("Image resolution", [256, 224, 320], index=0)
        batch_size = st.slider("Batch size", 1, 32, 8)
        num_workers = st.slider("DataLoader workers", 0, 8, 2)
        epochs = st.slider("EfficientAD epochs", 5, 200, 50)

    if st.button("Train selected models", type="primary",
                 disabled=(not chosen)):
        progress_bar = st.progress(0.0, text="Starting...")
        log_box = st.empty()
        log_lines: list[str] = []

        def progress_cb(step: float, total: float, msg: str) -> None:
            frac = min(max(step / max(total, 1), 0), 1.0)
            progress_bar.progress(frac, text=msg)
            log_lines.append(f"[{frac*100:5.1f}%]  {msg}")
            if len(log_lines) > 60:
                log_lines.pop(0)
            log_box.code("\n".join(log_lines))

        try:
            with st.spinner("Training in progress..."):
                summary = train_category(
                    data_root=DATA_ROOT,
                    category=category,
                    ckpt_root=CKPT_ROOT,
                    models=chosen,
                    img_size=img_size,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    epochs=epochs,
                    device=DEVICE,
                    progress=progress_cb,
                )
            progress_bar.progress(1.0, text="Done")
            st.success("Training complete.")
            st.json(summary)
        except Exception as e:
            st.error(f"Training failed: {e}")



# Page 3 -- Evaluate


def page_evaluate() -> None:
    from torch.utils.data import DataLoader
    from anodet.evaluation import evaluate_all

    st.header("Evaluate")
    st.caption(
        "Run every trained model on the test split, compute metrics, "
        "and store decision thresholds for the Inspect page."
    )

    cats = list_categories(CKPT_ROOT)
    if not cats:
        st.warning("No trained categories. Visit the Train page first.")
        return

    category = st.selectbox("Category", cats)
    no_pro = st.checkbox(
        "Skip PRO score (faster on large test sets)", value=False,
    )

    if st.button("Run evaluation", type="primary"):
        data_path   = category_dataset_dir(DATA_ROOT, category)
        results_dir = category_results_dir(RESULTS_ROOT, category)

        try:
            test_ds = GenericTestDataset(data_path, img_size=256)
        except FileNotFoundError as e:
            st.error(f"Test split missing: {e}")
            return

        if len(test_ds) == 0:
            st.error("Test split is empty.")
            return

        loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2)
        models = list(load_models_for_category(
            CKPT_ROOT, category, img_size=256, device=DEVICE,
        ).values())
        if not models:
            st.error("No checkpoints to evaluate.")
            return

        with st.spinner("Evaluating..."):
            out = evaluate_all(models, loader, results_dir, compute_pro=not no_pro)
        st.success("Evaluation complete.")

        import pandas as pd
        st.dataframe(pd.DataFrame(out["results"]).set_index("model"),
                     use_container_width=True)
        st.markdown("**F1-optimal thresholds:**")
        st.json(out["thresholds"])



# Page 4 -- Inspect


def page_inspect() -> None:
    st.header("Inspect")
    st.caption("Upload any image and see whether it passes inspection.")

    cats = list_categories(CKPT_ROOT)
    if not cats:
        st.warning("No trained categories. Visit the Train page first.")
        return

    category = st.selectbox("Category", cats)
    img_size = st.selectbox("Image resolution", [256, 224, 320], index=0)
    threshold_pct = st.slider("Contour percentile", 80, 99, 93)

    # Cache models so they are not reloaded on every widget interaction.
    cache_key = f"models_{category}_{img_size}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = load_models_for_category(
            CKPT_ROOT, category, img_size=img_size, device=DEVICE,
        )
    models = st.session_state[cache_key]
    if not models:
        st.error("No checkpoints for this category.")
        return

    thresholds = load_thresholds(RESULTS_ROOT, category)

    st.info(f"Loaded {len(models)} model(s): {', '.join(models.keys())}")
    if not thresholds:
        st.warning(
            "No thresholds yet. Visit the Evaluate page to compute them; "
            "until then, verdicts will read UNKNOWN."
        )

    uploaded = st.file_uploader(
        "Upload an image to inspect",
        type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    )
    if uploaded is None:
        st.info("Upload an image above to begin.")
        return

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(uploaded.name).suffix,
    ) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    try:
        tensor, _pil = prepare_image(tmp_path, img_size)
    finally:
        os.unlink(tmp_path)
    img_np = denormalize(tensor)

    st.markdown("---")
    for name, model in models.items():
        with st.spinner(f"Running {name}..."):
            score, score_map = run_inference(model, tensor)
        thr = thresholds.get(name)
        v = verdict(score, thr)

        st.markdown(f"#### {name}")
        col_v, col_s, col_t = st.columns([2, 1, 1])
        with col_v:
            html_class = {"ANOMALY": "verdict-fail",
                          "NORMAL":  "verdict-pass",
                          "UNKNOWN": "verdict-unk"}[v]
            label_top  = {"ANOMALY": "FAIL", "NORMAL": "PASS",
                          "UNKNOWN": "NO THRESHOLD"}[v]
            label_sub  = {"ANOMALY": "Anomaly detected",
                          "NORMAL":  "Within normal range",
                          "UNKNOWN": "Run evaluation to enable verdict"}[v]
            st.markdown(
                f"<div class='{html_class}'>"
                f"<div style='font-size:1.4rem;font-weight:700;'>{label_top}</div>"
                f"<div style='color:#555;'>{label_sub}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_s:
            st.metric("Anomaly score", f"{score:.4f}")
        with col_t:
            st.metric("Threshold", f"{thr:.4f}" if thr is not None else "n/a")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Original**")
            st.image(img_np, use_container_width=True)
        with c2:
            st.markdown("**Heatmap**")
            st.image(to_heatmap(score_map), use_container_width=True)
        with c3:
            st.markdown("**Detected region**")
            st.image(
                draw_contours(img_np, score_map, percentile=threshold_pct),
                use_container_width=True,
            )
        st.markdown("---")



# Router


if   page == "Datasets":  page_datasets()
elif page == "Train":     page_train()
elif page == "Evaluate":  page_evaluate()
elif page == "Inspect":   page_inspect()