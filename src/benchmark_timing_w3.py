"""
Benchmark de tiempos de ejecución vs. precisión entre modelos (W3 — 19 variables).

Qué hace este script:
1. Carga los 20.908 tiros limpios + las 10 variables del freeze_frame (portero + rival cercano).
2. Usa SimpleImputer(strategy="median") DENTRO de cada Pipeline (cero fuga de datos).
3. Mide con time.perf_counter() (media de 3 repeticiones, n_jobs=1 para comparar justo):
   - fit_ms: cuánto tarda en entrenar (milisegundos).
   - predict_ms: cuánto tarda en predecir los 4.208 tiros de Test (y por 1.000 tiros).
   - cv_5fold_s: cuánto tarda una validación cruzada completa de 5 rondas (segundos).
4. Guarda outputs/w3_model_timing.csv y outputs/figures/w3_timing_vs_logloss.png.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  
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


def make_w3_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool, dense: bool) -> ColumnTransformer:
    """Imputa nulos con la mediana SOLO dentro de Train, escala si hace falta y pasa texto a 0/1."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    steps = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), cat_cols))
    return ColumnTransformer(transformers=steps, remainder="drop")


def measure_model_timing(
    build_fn,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv_splits: list,
    repeats: int = 3,
) -> dict[str, float]:
    """Mide tiempo medio de fit, predict y 5-fold CV, además de Log-Loss y ROC-AUC en Test."""
    fit_times, pred_times = [], []
    last_probs = None
    for _ in range(repeats):
        est = build_fn()
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        fit_times.append((time.perf_counter() - t0) * 1000.0)  

        t1 = time.perf_counter()
        last_probs = est.predict_proba(X_test)[:, 1]
        pred_times.append((time.perf_counter() - t1) * 1000.0) 

    # Tiempo de 1 validación cruzada completa (5 rondas GroupKFold)
    t_cv0 = time.perf_counter()
    for tr_i, va_i in cv_splits:
        est_cv = build_fn()
        est_cv.fit(X_train.iloc[tr_i], y_train[tr_i])
        est_cv.predict_proba(X_train.iloc[va_i])
    cv_seconds = time.perf_counter() - t_cv0

    metrics = evaluate_probabilistic_predictions(y_test, last_probs)
    fit_ms = float(np.mean(fit_times))
    pred_ms = float(np.mean(pred_times))
    return {
        "fit_ms": fit_ms,
        "predict_ms": pred_ms,
        "predict_per_1000_ms": pred_ms * (1000.0 / len(X_test)),
        "cv_5fold_s": float(cv_seconds),
        "log_loss": metrics["log_loss"],
        "roc_auc": metrics["roc_auc"],
        "brier_score": metrics["brier_score"],
    }


def plot_timing_results(df_res: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 5.5))

    # Panel A: Tiempo de entrenamiento (fit_ms) vs predicción (predict_ms)
    df_ord = df_res.sort_values("fit_ms", ascending=True)
    y_pos = np.arange(len(df_ord))
    h = 0.36
    b1 = ax[0].barh(y_pos - h / 2, df_ord["fit_ms"], height=h, color="#1f77b4", label="Entrenar (fit_ms)")
    b2 = ax[0].barh(y_pos + h / 2, df_ord["predict_ms"], height=h, color="#ff7f0e", label="Predecir 4.208 tiros (predict_ms)")
    ax[0].set_yticks(y_pos)
    ax[0].set_yticklabels(df_ord["model"], fontsize=9)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Tiempo en milisegundos (escala log, n_jobs=1)")
    ax[0].set_title("Coste computacional: Entrenar vs. Predecir")
    ax[0].set_xlim(1, df_ord[["fit_ms", "predict_ms"]].max().max() * 4.5)
    ax[0].legend(fontsize=8.5)
    for bar in b1:
        v = bar.get_width()
        ax[0].text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.0f} ms", va="center", fontsize=8)
    for bar in b2:
        v = bar.get_width()
        ax[0].text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.0f} ms", va="center", fontsize=8)

    # Panel B: Compromiso Precisión (Log-Loss) vs. Tiempo total (fit + predict)
    total_ms = df_res["fit_ms"] + df_res["predict_ms"]
    colors = ["#7f7f7f" if "Baseline" in m else ("#d62728" if "HistGradient" in m else ("#2ca02c" if "LogReg L2" in m else "#1f77b4")) for m in df_res["model"]]
    ax[1].scatter(total_ms, df_res["log_loss"], s=110, c=colors, edgecolors="white", linewidth=1.2, zorder=4)
    for _, row in df_res.iterrows():
        t_tot = row["fit_ms"] + row["predict_ms"]
        if "Baseline" in row["model"]:
            xytext, ha = (10, 4), "left"
        elif "KNN" in row["model"]:
            xytext, ha = (0, 26), "center"
        elif "HistGradient" in row["model"]:
            xytext, ha = (-18, 18), "right"
        elif "LogReg L2" in row["model"]:
            xytext, ha = (-14, -22), "right"
        elif "L1" in row["model"]:
            xytext, ha = (12, -16), "left"
        elif "Random" in row["model"]:
            xytext, ha = (-12, 18), "right"
        else:
            xytext, ha = (8, 6), "left"
        ax[1].annotate(
            f"{row['model']}\n(LL={row['log_loss']:.4f}, {t_tot:.0f} ms)",
            xy=(t_tot, row["log_loss"]),
            xytext=xytext,
            textcoords="offset points",
            fontsize=8,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
        )
    ax[1].set_xscale("log")
    ax[1].set_xlim(total_ms.min() * 0.45, total_ms.max() * 3.5)
    ax[1].set_ylim(df_res["log_loss"].min() - 0.006, df_res["log_loss"].max() + 0.008)
    ax[1].set_xlabel("Tiempo total fit + predict en ms (escala log)")
    ax[1].set_ylabel("Test Log-Loss (menor es mejor)")
    ax[1].set_title("Compromiso Precisión vs. Velocidad\n(abajo-izquierda = rápido y preciso)")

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

    # Todos con n_jobs=1 para comparar el coste real en igualdad de condiciones
    specs = [
        (
            "Baseline W1 (dist + angle)",
            NUM_BASE,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_BASE, [], scale_num=True, dense=False)), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))]),
        ),
        (
            "LogReg L2 (W3, C=1.0)",
            ALL_FEATURES,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True, dense=False)), ("clf", LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE))]),
        ),
        (
            "LogReg L1 (W3, C=1.0)",
            ALL_FEATURES,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True, dense=False)), ("clf", LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE))]),
        ),
        (
            "KNN (Escalado, k=151)",
            ALL_FEATURES,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True, dense=True)), ("clf", KNeighborsClassifier(n_neighbors=151, weights="distance", n_jobs=1))]),
        ),
        (
            "Random Forest (250 árboles)",
            ALL_FEATURES,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)), ("clf", RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=1))]),
        ),
        (
            "HistGradientBoosting (300 iter)",
            ALL_FEATURES,
            lambda: Pipeline([("prep", make_w3_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)), ("clf", HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=0.03, min_samples_leaf=25, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=RANDOM_STATE))]),
        ),
    ]

    rows = []
    for name, cols, fn in specs:
        print(f"Midiendo tiempos: {name}...", flush=True)
        res = measure_model_timing(fn, train_df[cols], y_train, test_df[cols], y_test, cv_splits, repeats=3)
        rows.append({"model": name, "n_features": len(cols), **res})

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUTPUTS_DIR / "w3_model_timing.csv", index=False)
    plot_timing_results(df_res, FIGURES_DIR / "w3_timing_vs_logloss.png")

    print("\n=== BENCHMARK DE TIEMPOS W3 COMPLETADO ===")
    print(df_res.to_string(index=False, float_format=lambda x: f"{x:.3f}" if x > 1 else f"{x:.4f}"))


if __name__ == "__main__":
    main()
