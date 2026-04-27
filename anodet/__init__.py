"""
anodet


Universal unsupervised anomaly detection framework. Works with any
MVTec AD-style dataset folder (and converts other layouts to it).

Top-level imports:

    from anodet.models import build_model, PatchCore, EfficientAD, PaDiM
    from anodet.data import (
        normalise_dataset, GenericTrainDataset, GenericTestDataset,
    )
    from anodet.training import train_category
    from anodet.evaluation import evaluate_all
    from anodet.inference import (
        load_models_for_category, run_inference, verdict,
    )
"""

__version__ = "2.0.0"
