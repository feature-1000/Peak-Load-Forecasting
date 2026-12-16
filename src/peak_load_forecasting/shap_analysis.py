from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PipelineConfig
from .models import build_models


def run_shap_analysis(
    config: PipelineConfig,
    sample_size: int = 10,
    background_size: int = 20,
) -> None:
    """Calculate model-agnostic SHAP values in MW without tabpfn_extensions."""

    import shap

    config.resolve()
    prepared_path = config.artifacts_dir / "prepared_training_data.joblib"
    if not prepared_path.exists():
        raise FileNotFoundError("Run the training command before SHAP analysis.")
    prepared = joblib.load(prepared_path)
    x_train = np.asarray(prepared["X_train_scaled"], dtype=float)
    x_test = np.asarray(prepared["X_test_scaled"], dtype=float)
    y_train = np.asarray(prepared["y_train_scaled"], dtype=float)
    y_scaler = prepared["y_scaler"]
    feature_names = np.asarray(prepared["feature_names"], dtype=object)

    model = build_models(config, ["TabPFN"])["TabPFN"]
    print("Fitting TabPFN for SHAP analysis ...", flush=True)
    model.fit(x_train, y_train)

    rng = np.random.default_rng(config.random_state)
    background_indices = rng.choice(
        len(x_train), size=min(background_size, len(x_train)), replace=False
    )
    evaluation = x_test[: min(sample_size, len(x_test))]

    def predict_mw(values: np.ndarray) -> np.ndarray:
        prediction_scaled = np.asarray(model.predict(values), dtype=float).reshape(-1, 1)
        return y_scaler.inverse_transform(prediction_scaled).ravel()

    masker = shap.maskers.Independent(x_train[background_indices])
    explainer = shap.PermutationExplainer(
        predict_mw,
        masker,
        feature_names=feature_names.tolist(),
    )
    explanation = explainer(
        evaluation,
        max_evals=max(2 * len(feature_names) + 1, 600),
    )
    values_mw = np.asarray(explanation.values, dtype=float)
    np.save(config.artifacts_dir / "shap_values_mw.npy", values_mw)
    np.save(config.artifacts_dir / "shap_feature_names.npy", feature_names)
    np.save(config.artifacts_dir / "shap_base_values_mw.npy", explanation.base_values)

    shap.summary_plot(
        values_mw,
        evaluation,
        feature_names=feature_names.tolist(),
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(config.figures_dir / "shap_summary_top20.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP values for {len(evaluation)} test samples in MW.")
