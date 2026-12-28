"""
Aquest fitxer entrena el model baseline (el punt de partida senzill) d'xG
usant nomes distancia i angle a porteria amb una Regressio Logistica.
Serveix per comparar-lo amb un model tonto (DummyClassifier q sempre prediu
la mitjana de gols) per veure q l'Accuracy enganya, i per tenir una nota
base q els models mes complets de W2 han de superar.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eda_w1 import draw_statsbomb_half_pitch  # noqa: E402
from load_data import (  # noqa: E402
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
)

# Nomes fem servir aquestes 2 variables geomtriques per a la baseline
BASELINE_FEATURES = ["dist_goal", "angle_deg"]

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


def build_baseline_pipeline() -> Pipeline:
    # Primer escala les dades (mitjana 0, desviacio 1) i despres aplica Regressio Logistica
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def plot_baseline_diagnostics(
    model: Pipeline,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: crea una graella de punts per tot el mig camp i calcula quin % d'xG prediu el model a cada punt
    xs = np.linspace(65, 119.5, 110)
    ys = np.linspace(2, 78, 110)
    xx, yy = np.meshgrid(xs, ys)
    dist = np.hypot(120.0 - xx, 40.0 - yy)  # distancia al centre de la porteria (120, 40)
    v1x, v1y = 120.0 - xx, 36.0 - yy  # vector cap al pal esquerre
    v2x, v2y = 120.0 - xx, 44.0 - yy  # vector cap al pal dret
    cos_a = np.clip((v1x * v2x + v1y * v2y) / np.maximum(np.hypot(v1x, v1y) * np.hypot(v2x, v2y), 1e-9), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_a))  # angle d'obertura en graus

    grid_df = pd.DataFrame({"dist_goal": dist.ravel(), "angle_deg": ang_deg.ravel()})
    zz = model.predict_proba(grid_df)[:, 1].reshape(xx.shape) * 100.0  # probabilitat de gol en %

    draw_statsbomb_half_pitch(axes[0])
    cs = axes[0].contourf(xx, yy, zz, levels=np.linspace(0, 55, 12), cmap="magma_r", alpha=0.82, extend="max")
    cb = fig.colorbar(cs, ax=axes[0], fraction=0.042, pad=0.03)
    cb.set_label("xG predicho (%)")
    axes[0].set_title("Superficie xG — Baseline W1 (distancia + ángulo)")
    axes[0].set_xlabel("Coordenada X")
    axes[0].set_ylabel("Coordenada Y")

    # Panel B: corba de calibracio en 10 quantils (cada punt te ~mateix num de tirs) per veure si les probs son reals
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="quantile")
    axes[1].plot([0, 0.65], [0, 0.65], linestyle="--", color="#555555", label="Calibración perfecta")
    axes[1].plot(prob_pred, prob_true, marker="o", lw=2.2, color="#1f77b4", label="Baseline LogReg (dist + angle)")
    axes[1].set_title("Curva de calibración — Baseline W1 (Test Holdout)")
    axes[1].set_xlabel("Probabilidad media predicha")
    axes[1].set_ylabel("Proporción real de goles")
    axes[1].set_xlim(0, 0.65)
    axes[1].set_ylim(0, 0.65)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega tirs nets i separa train/test per partit (match_id) per evitar fuites
    df = load_clean_shots(exclude_corners=True)
    train_idx, test_idx = get_match_grouped_split(df)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_train, y_train = train_df[BASELINE_FEATURES], train_df["goal"].to_numpy()
    X_test, y_test = test_df[BASELINE_FEATURES], test_df["goal"].to_numpy()
    groups_train = train_df["match_id"].to_numpy()

    # Validacio creuada de 5 trossos (folds) dins de train agrupant per partit
    gkf = GroupKFold(n_splits=5)
    cv_rows: list[dict[str, float]] = []
    for tr_i, va_i in gkf.split(X_train, y_train, groups=groups_train):
        m = build_baseline_pipeline()
        m.fit(X_train.iloc[tr_i], y_train[tr_i])  # entrena amb 4 folds
        p_va = m.predict_proba(X_train.iloc[va_i])[:, 1]  # prediu al fold de validacio
        cv_rows.append(evaluate_probabilistic_predictions(y_train[va_i], p_va))
    cv_df = pd.DataFrame(cv_rows)

    # Dummy: sempre prediu la mateixa prob (la mitjana de gols de train); demostra perq Accuracy enganya
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_prob = dummy.predict_proba(X_test)[:, 1]
    dummy_pred = dummy.predict(X_test)

    # Entrena la baseline definitiva amb tot train i la prova a test (que no s'ha tocat mai fins ara)
    baseline = build_baseline_pipeline()
    baseline.fit(X_train, y_train)
    base_prob = baseline.predict_proba(X_test)[:, 1]
    base_pred = baseline.predict(X_test)

    results = []
    for name, probs, preds in [
        ("Dummy (Prior constante)", dummy_prob, dummy_pred),
        ("Baseline W1 (LogReg: dist_goal + angle_deg)", base_prob, base_pred),
    ]:
        metrics = evaluate_probabilistic_predictions(y_test, probs)
        metrics["accuracy"] = float(accuracy_score(y_test, preds))
        metrics["model"] = name
        results.append(metrics)

    # Guarda les metriques a outputs/w1_baseline_metrics.csv i la grafica a outputs/figures/
    res_df = pd.DataFrame(results)[
        ["model", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece_10bins", "accuracy", "pred_mean", "actual_mean"]
    ]
    res_df.to_csv(OUTPUTS_DIR / "w1_baseline_metrics.csv", index=False)

    plot_baseline_diagnostics(baseline, y_test, base_prob, FIGURES_DIR / "w1_baseline_evaluation.png")

    clf = baseline.named_steps["clf"]
    coefs = dict(zip(BASELINE_FEATURES, clf.coef_[0]))

    print("=== W1 BASELINE COMPLETADA ===")
    print(
        f"Train: {len(train_df):,} tiros ({train_df['match_id'].nunique()} partidos) | "
        f"Test: {len(test_df):,} tiros ({test_df['match_id'].nunique()} partidos) | Solapamiento: 0"
    )
    print("\nGroupKFold (5-fold en Train) — Baseline W1:")
    print(
        f"  ROC-AUC:     {cv_df['roc_auc'].mean():.4f} ± {cv_df['roc_auc'].std():.4f}\n"
        f"  Log-Loss:    {cv_df['log_loss'].mean():.4f} ± {cv_df['log_loss'].std():.4f}\n"
        f"  Brier Score: {cv_df['brier_score'].mean():.4f} ± {cv_df['brier_score'].std():.4f}"
    )
    print("\nEvaluación en Test Holdout (20% partidos):")
    print(res_df.to_string(index=False))
    print(f"\nCoeficientes estandarizados Baseline: { {k: round(float(v), 4) for k, v in coefs.items()} } | Intercept: {clf.intercept_[0]:.4f}")


if __name__ == "__main__":
    main()