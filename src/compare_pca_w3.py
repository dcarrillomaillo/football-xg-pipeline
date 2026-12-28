"""
Comparativa controlada Normal vs. PCA en modelado supervisado xG (W3 — 19 variables).

Qué hace este script:
1. Carga los 20.908 tiros limpios + las 10 variables del freeze_frame (32 columnas tras OneHotEncoder).
2. Usa SimpleImputer(strategy="median") + StandardScaler() + PCA(...) SIEMPRE dentro de Pipeline
   (ajustado solo sobre Train para garantizar 0 fuga de datos).
3. Compara:
   - Normal (32 columnas originales, sin PCA)
   - PCA k=2 (compresión extrema a 2 ejes)
   - PCA 90% varianza
   - PCA 95% varianza
   - PCA 100% varianza (rotación completa sin perder información)
   sobre LogReg L2, KNN (sin calibrar y calibrado Isotonic), Random Forest y HistGradientBoosting.
4. Guarda outputs/w3_pca_comparison.csv y outputs/figures/w3_pca_comparison.png.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    DATA_PROCESSED,
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
)

NUM_BASE = ["dist_goal", "angle_deg"]
NUM_TRIANGLE = ["outfield_rivals_in_triangle", "gk_in_triangle", "teammates_in_triangle"]
NUM_GK = ["gk_dist", "gk_depth", "gk_lateral", "gk_off_line", "free_angle_gk"]
NUM_NR = ["nearest_opp_dist", "nr_dx", "nr_off_line", "nr_angle", "nr_in_tri"]
CAT_CONTEXT = ["body_part", "technique", "shot_type", "position_group"]
NUM_FULL = NUM_BASE + NUM_TRIANGLE + NUM_GK + NUM_NR
ALL_FEATURES = NUM_FULL + CAT_CONTEXT


def make_pca_base_preprocessor(scale_all_for_pca: bool) -> ColumnTransformer:
    """Prepara las 32 columnas: imputa nulos con mediana, escala números y codifica textos."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(transformers=[("num", num_pipe, NUM_FULL), ("cat", ohe, CAT_CONTEXT)], remainder="drop")


def build_pipeline(clf, pca_param, is_tree: bool = False) -> Pipeline:
    """Monta el Pipeline Normal (pca_param=None) o con PCA dentro (ajustado solo en Train)."""
    if pca_param is None:
        # En árboles sin PCA no hace falta escalar ni rotar
        num_step = Pipeline([("imputer", SimpleImputer(strategy="median"))]) if is_tree else Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        prep = ColumnTransformer([("num", num_step, NUM_FULL), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_CONTEXT)])
        return Pipeline([("prep", prep), ("clf", clf)])

    # Con PCA: imputa + escala todas las 32 columnas antes de proyectar los ejes principales
    steps = [
        ("prep", make_pca_base_preprocessor(scale_all_for_pca=True)),
        ("pca_scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_param, random_state=RANDOM_STATE) if pca_param != "full" else PCA(n_components=None, random_state=RANDOM_STATE)),
        ("clf", clf),
    ]
    return Pipeline(steps)


def plot_pca_comparison(df_res: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 5.5))

    configs = ["Normal (sin PCA)", "PCA k=2", "PCA 90% var.", "PCA 95% var.", "PCA 100% var."]
    models_plot = ["LogReg L2", "KNN (k=151)", "KNN + Isotonic", "Random Forest", "HistGradientBoosting"]
    colors = ["#1f77b4", "#ff7f0e", "#f4a261", "#2ca02c", "#d62728"]

    x = np.arange(len(configs))
    w = 0.15
    for idx, (m, col) in enumerate(zip(models_plot, colors)):
        sub = df_res[df_res["model"] == m].set_index("config").reindex(configs)
        ax[0].bar(x + (idx - 2) * w, sub["log_loss"], width=w, label=m, color=col, alpha=0.9)
        ax[1].bar(x + (idx - 2) * w, sub["roc_auc"], width=w, label=m, color=col, alpha=0.9)

    ax[0].set_xticks(x); ax[0].set_xticklabels(configs, rotation=20)
    ax[0].set_ylabel("Test Log-Loss (menor es mejor)")
    ax[0].set_title("Normal vs. PCA en W3 — Log-Loss")
    ax[0].set_ylim(0.275, df_res["log_loss"].max() + 0.015)
    ax[0].legend(fontsize=8)

    ax[1].set_xticks(x); ax[1].set_xticklabels(configs, rotation=20)
    ax[1].set_ylabel("Test ROC-AUC (mayor es mejor)")
    ax[1].set_title("Normal vs. PCA en W3 — ROC-AUC")
    ax[1].set_ylim(0.68, 0.825)
    ax[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_shots(exclude_corners=True)
    ff = pd.read_csv(DATA_PROCESSED / "shots_ff_features.csv", usecols=["event_id"] + NUM_GK + NUM_NR).drop_duplicates("event_id")
    df = df.merge(ff, on="event_id", how="left")

    train_idx, test_idx = get_match_grouped_split(df)
    train_df, test_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = train_df["goal"].to_numpy(), test_df["goal"].to_numpy()
    cv_splits = list(GroupKFold(n_splits=5).split(train_df, y_train, groups=train_df["match_id"].to_numpy()))

    pca_configs = [
        ("Normal (sin PCA)", None),
        ("PCA k=2", 2),
        ("PCA 90% var.", 0.90),
        ("PCA 95% var.", 0.95),
        ("PCA 100% var.", "full"),
    ]

    rows = []
    for cfg_name, pca_p in pca_configs:
        model_defs = [
            ("LogReg L2", lambda: build_pipeline(LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE), pca_p, is_tree=False)),
            ("KNN (k=151)", lambda: build_pipeline(KNeighborsClassifier(n_neighbors=151, weights="distance", n_jobs=1), pca_p, is_tree=False)),
            ("KNN + Isotonic", lambda: CalibratedClassifierCV(build_pipeline(KNeighborsClassifier(n_neighbors=151, weights="distance", n_jobs=1), pca_p, is_tree=False), method="isotonic", cv=cv_splits)),
            ("Random Forest", lambda: build_pipeline(RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=1), pca_p, is_tree=True)),
            ("HistGradientBoosting", lambda: build_pipeline(HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=0.03, min_samples_leaf=25, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=RANDOM_STATE), pca_p, is_tree=True)),
        ]

        for m_name, m_fn in model_defs:
            print(f"Evaluando {m_name} | {cfg_name}...", flush=True)
            est = m_fn()
            t0 = time.perf_counter()
            est.fit(train_df[ALL_FEATURES], y_train)
            p_test = est.predict_proba(test_df[ALL_FEATURES])[:, 1]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Sacamos dimensiones y varianza retenida tanto si es Pipeline como si es CalibratedClassifierCV
            base_p = est if isinstance(est, Pipeline) else est.calibrated_classifiers_[0].estimator
            if "pca" in base_p.named_steps:
                n_dims = int(base_p.named_steps["pca"].n_components_)
                exp_var = float(base_p.named_steps["pca"].explained_variance_ratio_.sum())
            else:
                n_dims = int(base_p.named_steps["prep"].transform(train_df[ALL_FEATURES].iloc[:1]).shape[1])
                exp_var = 1.0

            metrics = evaluate_probabilistic_predictions(y_test, p_test)
            rows.append({
                "model": m_name,
                "config": cfg_name,
                "n_dims": n_dims,
                "explained_var": round(exp_var, 4),
                "fit_predict_ms": round(elapsed_ms, 1),
                **metrics,
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUTPUTS_DIR / "w3_pca_comparison.csv", index=False)
    plot_pca_comparison(df_res, FIGURES_DIR / "w3_pca_comparison.png")

    print("\n=== COMPARATIVA NORMAL vs PCA (W3) COMPLETADA ===")
    print(df_res[["model", "config", "n_dims", "explained_var", "roc_auc", "log_loss", "brier_score", "fit_predict_ms"]].to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 10 else f"{x:.1f}"))


if __name__ == "__main__":
    main()
