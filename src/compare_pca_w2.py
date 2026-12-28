"""
Comparativa controlada Normal vs. PCA en modelatge supervisat d'xG (W2).
Avalua Regressio Logistica L2, KNN (k=151) i HistGradientBoosting sense PCA i
amb diverses retencions de variancia PCA (k=2, 95% i 100%) sempre dins de Pipeline
ajustat nomes sobre Train per garantir zero data leakage.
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
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
)
from train_evaluate_w2 import ALL_FEATURES, CAT_CONTEXT, NUM_FULL, make_preprocessor  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def _build_pipeline(
    model_family: str,
    use_pca: bool = False,
    pca_components: float | int | None = None,
) -> Pipeline:
    """Construeix un Pipeline net (preprocessador + PCA opcional + classificador)."""
    # Per a PCA o models que requereixen escala, estandarditzem sempre les numeriques
    scale_num = (model_family in ("LogReg L2", "KNN (k=151)")) or use_pca
    steps: list[tuple[str, object]] = [
        ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=scale_num, dense=True)),
    ]
    if use_pca:
        steps.append(("post_scale", StandardScaler()))
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))

    if model_family == "LogReg L2":
        clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)
    elif model_family == "KNN (k=151)":
        clf = KNeighborsClassifier(n_neighbors=151, weights="uniform", n_jobs=-1)
    elif model_family == "HGB":
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=3,
            learning_rate=0.03,
            min_samples_leaf=25,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Familia de model desconeguda: {model_family}")

    steps.append(("clf", clf))
    return Pipeline(steps)


def _eval_group_cv(
    model_family: str,
    use_pca: bool,
    pca_components: float | int | None,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Calcula ROC-AUC i Log-Loss mitjans en GroupKFold(5) dins de Train."""
    fold_metrics = []
    for tr_i, va_i in cv_splits:
        est = _build_pipeline(model_family, use_pca=use_pca, pca_components=pca_components)
        est.fit(X_train.iloc[tr_i], y_train[tr_i])
        p_va = est.predict_proba(X_train.iloc[va_i])[:, 1]
        fold_metrics.append(evaluate_probabilistic_predictions(y_train[va_i], p_va))
    fdf = pd.DataFrame(fold_metrics)
    return float(fdf["roc_auc"].mean()), float(fdf["log_loss"].mean())


def plot_pca_comparison(res_df: pd.DataFrame, out_path: Path) -> None:
    """Dibuixa comparativa de Test Log-Loss (amb ROC-AUC) i temps d'execucio."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    labels = [f"{r['model']} | {r['config']}" for _, r in res_df.iterrows()]
    y_pos = np.arange(len(res_df))

    palette = {
        "LogReg L2": "#2563eb",
        "KNN (k=151)": "#d97706",
        "HGB": "#059669",
    }
    colors = [palette[m] for m in res_df["model"]]

    # Panell esquerre: Test Log-Loss (com mes baix millor) + anotacio ROC-AUC
    bars1 = axes[0].barh(y_pos, res_df["log_loss"], color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    axes[0].invert_yaxis()
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlim(0.28, res_df["log_loss"].max() + 0.025)
    axes[0].set_xlabel("Test Log-Loss (menor es mejor)")
    axes[0].set_title("Rendimiento probabilístico: Normal vs. PCA")
    for bar, (_, row) in zip(bars1, res_df.iterrows()):
        axes[0].text(
            bar.get_width() + 0.0015,
            bar.get_y() + bar.get_height() / 2,
            f"LL={row['log_loss']:.4f} | AUC={row['roc_auc']:.4f} ({int(row['n_dims'])}d)",
            va="center",
            fontsize=8.5,
        )

    # Panell dret: Temps total fit + predict en mil·lisegons
    bars2 = axes[1].barh(y_pos, res_df["fit_predict_ms"], color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    axes[1].set_xlim(0, res_df["fit_predict_ms"].max() * 1.22)
    axes[1].set_xlabel("Tiempo fit + predict en Test (ms)")
    axes[1].set_title("Coste computacional (Normal vs. PCA)")
    for bar, (_, row) in zip(bars2, res_df.iterrows()):
        axes[1].text(
            bar.get_width() + res_df["fit_predict_ms"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['fit_predict_ms']:.0f} ms",
            va="center",
            fontsize=8.5,
        )

    fig.suptitle("Comparativa supervisada Normal vs. PCA (22 features codificadas, split por match_id)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_shots(exclude_corners=True)
    tr_idx, te_idx = get_match_grouped_split(df)
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    X_train, y_train = train_df[ALL_FEATURES], train_df["goal"].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df["goal"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    cv_splits = list(gkf.split(X_train, y_train, groups=train_df["match_id"]))

    # Configuracions exactes a comparar (mateixordre que la taula de documentacio)
    specs = [
        ("LogReg L2", "Normal (sin PCA)", None),
        ("LogReg L2", "PCA k=2", 2),
        ("LogReg L2", "PCA 95% var.", 0.95),
        ("LogReg L2", "PCA 100% var.", "all"),
        ("KNN (k=151)", "Normal (sin PCA)", None),
        ("KNN (k=151)", "PCA 95% var.", 0.95),
        ("HGB", "Normal (sin PCA)", None),
        ("HGB", "PCA 95% var.", 0.95),
        ("HGB", "PCA 100% var.", "all"),
    ]

    rows = []
    for model_family, config_label, pca_arg in specs:
        # "all" es tradueix a n_components=None dins PCA() per conservar el 100% dels components
        use_pca = pca_arg is not None
        pca_param = None if (not use_pca or pca_arg == "all") else pca_arg

        cv_auc, cv_ll = _eval_group_cv(
            model_family,
            use_pca,
            pca_param,
            X_train,
            y_train,
            cv_splits,
        )

        est = _build_pipeline(model_family, use_pca=use_pca, pca_components=pca_param)

        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        p_test = est.predict_proba(X_test)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if use_pca:
            pca_step = est.named_steps["pca"]
            n_dims = int(pca_step.n_components_)
            explained_var = float(pca_step.explained_variance_ratio_.sum())
        else:
            n_dims = int(len(est.named_steps["prep"].get_feature_names_out()))
            explained_var = 1.0

        test_m = evaluate_probabilistic_predictions(y_test, p_test)
        rows.append(
            {
                "model": model_family,
                "config": config_label,
                "n_dims": n_dims,
                "explained_var": explained_var,
                "cv_roc_auc": cv_auc,
                "cv_log_loss": cv_ll,
                "roc_auc": test_m["roc_auc"],
                "pr_auc": test_m["pr_auc"],
                "log_loss": test_m["log_loss"],
                "brier_score": test_m["brier_score"],
                "ece_10bins": test_m["ece_10bins"],
                "fit_predict_ms": elapsed_ms,
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUTPUTS_DIR / "w2_pca_comparison.csv", index=False)
    plot_pca_comparison(res_df, FIGURES_DIR / "w2_pca_comparison.png")

    print("=== W2 COMPARATIVA NORMAL VS. PCA (TEST HOLDOUT + 5-FOLD CV) ===")
    cols_show = ["model", "config", "n_dims", "explained_var", "cv_log_loss", "roc_auc", "log_loss", "brier_score", "fit_predict_ms"]
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
