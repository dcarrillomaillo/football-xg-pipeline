"""
Script de modelatge de la setmana 3 (W3 — 19 variables amb porter i rival proper).
Compara Regressio Logistica L1 i L2, KNN, Random Forest i HistGradientBoosting,
fa proves d'ablacio (sense triangle, sense porter i sense rival proper),
calibra probabilitats, calcula importancia per permutacio i compara amb statsbomb_xg.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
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
    load_or_build_statsbomb_benchmark,
)

# Grups de variables: geometria basica, dades del triangle de tir i context (part del cos, posicio, etc.)
NUM_BASE = ["dist_goal", "angle_deg"]
NUM_TRIANGLE = ["outfield_rivals_in_triangle", "gk_in_triangle", "teammates_in_triangle"]
NUM_GK = ["gk_dist", "gk_depth", "gk_lateral", "gk_off_line", "free_angle_gk"]
NUM_NR = ["nearest_opp_dist", "nr_dx", "nr_off_line", "nr_angle", "nr_in_tri"]
CAT_CONTEXT = ["body_part", "technique", "shot_type", "position_group"]

NUM_OLD = NUM_BASE + NUM_TRIANGLE          # sin portero ni rival
NUM_GK_ONLY = NUM_OLD + NUM_GK             # con portero, sin rival cercano
NUM_FULL = NUM_GK_ONLY + NUM_NR            # con portero y rival cercano
ALL_FEATURES = NUM_FULL + CAT_CONTEXT
OLD_FEATURES = NUM_OLD + CAT_CONTEXT
GK_FEATURES = NUM_GK_ONLY + CAT_CONTEXT
NO_TRIANGLE_FEATURES = NUM_BASE + CAT_CONTEXT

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


def make_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool = True, dense: bool = False) -> ColumnTransformer:
    # Prepara columnes: imputa medians dins cada fold de train, escala si cal i passa categories a one-hot
    transformers: list[tuple[str, object, list[str]]] = []
    if num_cols:
        if scale_num:
            num_step: object = Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        else:
            num_step = SimpleImputer(strategy="median")
        transformers.append(("num", num_step, num_cols))
    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
        transformers.append(("cat", ohe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def eval_cv(
    estimator_fn,
    X: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    # Entrena i avalua el model a cada un dels 5 folds de GroupKFold i fa la mitjana i desviacio
    fold_metrics = []
    for tr_i, va_i in cv_splits:
        est = estimator_fn()
        est.fit(X.iloc[tr_i], y[tr_i])
        p_va = est.predict_proba(X.iloc[va_i])[:, 1]
        fold_metrics.append(evaluate_probabilistic_predictions(y[va_i], p_va))
    fdf = pd.DataFrame(fold_metrics)
    return {
        "cv_roc_auc_mean": float(fdf["roc_auc"].mean()),
        "cv_roc_auc_std": float(fdf["roc_auc"].std()),
        "cv_log_loss_mean": float(fdf["log_loss"].mean()),
        "cv_log_loss_std": float(fdf["log_loss"].std()),
        "cv_brier_mean": float(fdf["brier_score"].mean()),
        "cv_brier_std": float(fdf["brier_score"].std()),
        "cv_ece_mean": float(fdf["ece_10bins"].mean()),
    }


def sweep_logistic_regularization(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    # Prova diferents valors de C (forca de regularitzacio) amb L2 (suavitza pesos) i L1 (posa pesos a 0)
    c_grid = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    rows = []
    for penalty in ["l2", "l1"]:
        for c_val in c_grid:
            def make_lr(p=penalty, c=c_val):
                return Pipeline(
                    [
                        ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True)),
                        ("clf", LogisticRegression(penalty=p, C=c, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
                    ]
                )

            cv_res = eval_cv(make_lr, X_train, y_train, cv_splits)
            # Entrena amb tot train nomes per comptar quants coeficients queden diferents de 0 (esparsitat)
            full_m = make_lr()
            full_m.fit(X_train, y_train)
            coefs = full_m.named_steps["clf"].coef_[0]
            n_nonzero = int(np.sum(np.abs(coefs) > 1e-6))
            rows.append(
                {
                    "penalty": penalty.upper(),
                    "C": c_val,
                    "n_nonzero_coefs": n_nonzero,
                    "n_total_coefs": int(len(coefs)),
                    **cv_res,
                }
            )
    return pd.DataFrame(rows)


def sweep_knn(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    # Prova KNN amb diferents k (num de veins), amb o sense escalar i ponderant per distancia o uniforme
    k_grid = [15, 31, 51, 75, 101, 151]
    rows = []
    for scale_flag in [True, False]:
        weights_list = ["uniform", "distance"] if scale_flag else ["uniform"]
        for weights in weights_list:
            for k in k_grid:
                def make_knn(s=scale_flag, w=weights, nn=k):
                    return Pipeline(
                        [
                            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=s, dense=True)),
                            ("clf", KNeighborsClassifier(n_neighbors=nn, weights=w, metric="euclidean", n_jobs=-1)),
                        ]
                    )

                cv_res = eval_cv(make_knn, X_train, y_train, cv_splits)
                rows.append(
                    {
                        "scaled": scale_flag,
                        "weights": weights,
                        "n_neighbors": k,
                        **cv_res,
                    }
                )
    return pd.DataFrame(rows)


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, object], pd.DataFrame]:
    # Busca combinacions de fondaria maxima de l'arbre i minim de mostres per fulla
    rows = []
    for max_depth in [6, 10, 14]:
        for min_leaf in [10, 25]:
            def make_rf(md=max_depth, ml=min_leaf):
                return Pipeline(
                    [
                        ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=250,
                                max_depth=md,
                                min_samples_leaf=ml,
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                )

            cv_res = eval_cv(make_rf, X_train, y_train, cv_splits)
            rows.append({"max_depth": max_depth, "min_samples_leaf": min_leaf, **cv_res})
    df_rf = pd.DataFrame(rows).sort_values("cv_log_loss_mean")  # ordena del millor (menor log-loss) al pitjor
    best = df_rf.iloc[0].to_dict()
    return best, df_rf


def tune_hgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, object], pd.DataFrame]:
    # Busca hiperparametres d'HistGradientBoosting (arbres q corregeixen errors dels anteriors)
    rows = []
    for max_depth in [3, 5]:
        for lr in [0.03, 0.06]:
            for min_leaf in [25, 50]:
                def make_hgb(md=max_depth, learning_rate=lr, ml=min_leaf):
                    return Pipeline(
                        [
                            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
                            (
                                "clf",
                                HistGradientBoostingClassifier(
                                    max_iter=300,
                                    max_depth=md,
                                    learning_rate=learning_rate,
                                    min_samples_leaf=ml,
                                    l2_regularization=1.0,
                                    early_stopping=True,  # para aviat si deixa de millorar per no fer sobreajustament
                                    validation_fraction=0.15,
                                    random_state=RANDOM_STATE,
                                ),
                            ),
                        ]
                    )

                cv_res = eval_cv(make_hgb, X_train, y_train, cv_splits)
                rows.append({"max_depth": max_depth, "learning_rate": lr, "min_samples_leaf": min_leaf, **cv_res})
    df_hgb = pd.DataFrame(rows).sort_values("cv_log_loss_mean")
    best = df_hgb.iloc[0].to_dict()
    return best, df_hgb


def plot_regularization_sweep(reg_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Dibuixa Log-Loss, ROC-AUC i num de coeficients actius segons C per a L2 i L1
    for penalty, color, marker in [("L2", "#1f77b4", "o"), ("L1", "#e76f51", "s")]:
        sub = reg_df[reg_df["penalty"] == penalty]
        axes[0].plot(sub["C"], sub["cv_log_loss_mean"], marker=marker, lw=2.0, color=color, label=f"LogReg {penalty}")
        axes[0].fill_between(
            sub["C"],
            sub["cv_log_loss_mean"] - sub["cv_log_loss_std"],
            sub["cv_log_loss_mean"] + sub["cv_log_loss_std"],
            alpha=0.12,
            color=color,
        )
        axes[1].plot(sub["C"], sub["cv_roc_auc_mean"], marker=marker, lw=2.0, color=color, label=f"LogReg {penalty}")
        axes[2].plot(sub["C"], sub["n_nonzero_coefs"], marker=marker, lw=2.0, color=color, label=f"LogReg {penalty}")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Parámetro de regularización C (escala log)")
        ax.legend()

    axes[0].set_title("CV Log-Loss vs. C (menor es mejor)")
    axes[0].set_ylabel("5-fold GroupKFold Log-Loss")
    axes[1].set_title("CV ROC-AUC vs. C (mayor es mejor)")
    axes[1].set_ylabel("5-fold GroupKFold ROC-AUC")
    axes[2].set_title("Esparsidad: coeficientes activos (|w| > 0)")
    axes[2].set_ylabel("N.º coeficientes distintos de 0")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_knn_sweep(knn_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Compara KNN escalat vs sense escalar (on es veu q no escalar empitjora molt)
    configs = [
        (True, "uniform", "#1f77b4", "o", "Escalado (StandardScaler) + uniform"),
        (True, "distance", "#2a9d8f", "s", "Escalado (StandardScaler) + distance"),
        (False, "uniform", "#d62728", "^", "SIN escalar + uniform (Pitfall)"),
    ]
    for scaled, w, color, marker, label in configs:
        sub = knn_df[(knn_df["scaled"] == scaled) & (knn_df["weights"] == w)].sort_values("n_neighbors")
        axes[0].plot(sub["n_neighbors"], sub["cv_log_loss_mean"], marker=marker, lw=2.0, color=color, label=label)
        axes[1].plot(sub["n_neighbors"], sub["cv_roc_auc_mean"], marker=marker, lw=2.0, color=color, label=label)

    axes[0].set_title("KNN: 5-fold GroupKFold Log-Loss vs. k")
    axes[0].set_xlabel("Número de vecinos (k)")
    axes[0].set_ylabel("Log-Loss (menor es mejor)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("KNN: 5-fold GroupKFold ROC-AUC vs. k")
    axes[1].set_xlabel("Número de vecinos (k)")
    axes[1].set_ylabel("ROC-AUC (mayor es mejor)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_comparison(
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Panel A: corbes de calibracio per veure quins models donen probs mes ajustades a la realitat
    axes[0].plot([0, 0.54], [0, 0.54], linestyle="--", color="#333333", lw=1.4, label="Calibración perfecta")
    curve_styles = [
        ("Benchmark: statsbomb_xg", "#000000", "D", 2.4, "-"),
        ("Baseline W1 (dist + angle)", "#7f7f7f", "o", 1.8, ":"),
        ("LogReg L2 (Full + Triángulo)", "#1f77b4", "s", 2.1, "-"),
        ("KNN (Escalado, sin calibrar)", "#e76f51", "^", 1.7, "--"),
        ("KNN + Calibrated (Isotonic)", "#f4a261", "^", 2.0, "-"),
        ("Random Forest (sin calibrar)", "#9467bd", "v", 1.7, "--"),
        ("HistGradientBoosting (Full)", "#d62728", "P", 2.2, "-"),
    ]
    for name, color, marker, lw, ls in curve_styles:
        if name not in probs_dict:
            continue
        p_true, p_pred = calibration_curve(y_test, probs_dict[name], n_bins=10, strategy="quantile")
        brier = float(metrics_df.loc[metrics_df["model"] == name, "brier_score"].iloc[0])
        axes[0].plot(p_pred, p_true, marker=marker, lw=lw, linestyle=ls, color=color, markersize=5.5, label=f"{name} (Brier={brier:.4f})")

    axes[0].set_title("Curvas de Calibración en Test Holdout (10 deciles)")
    axes[0].set_xlabel("Probabilidad media predicha (xG)")
    axes[0].set_ylabel("Frecuencia real de goles")
    axes[0].set_xlim(0, 0.54)
    axes[0].set_ylim(0, 0.54)
    axes[0].legend(fontsize=8.2, loc="upper left")

    # Panel B: barres horitzontals comparant Log-Loss (com mes a l'esquerra, millor)
    order_df = metrics_df.sort_values("log_loss", ascending=False)
    y_pos = np.arange(len(order_df))
    colors = [
        "#222222" if "statsbomb" in m else ("#7f7f7f" if "Baseline" in m else ("#d62728" if "SIN escalar" in m else "#1f77b4"))
        for m in order_df["model"]
    ]
    bars = axes[1].barh(y_pos, order_df["log_loss"], color=colors, alpha=0.88)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(order_df["model"], fontsize=8.5)
    axes[1].set_xlabel("Test Log-Loss (menor es mejor)")
    axes[1].set_title("Comparativa de Log-Loss en Test Holdout")
    axes[1].set_xlim(0.24, order_df["log_loss"].max() * 1.12)
    for bar, (_, row) in zip(bars, order_df.iterrows()):
        axes[1].text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"LL={row['log_loss']:.4f} | Brier={row['brier_score']:.4f} | AUC={row['roc_auc']:.3f}",
            va="center",
            fontsize=7.8,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_importance(
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    best_model: Pipeline,
    X_test: pd.DataFrame,
    out_path: Path,
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A: corbes ROC (com mes a dalt a l'esquerra, millor capacitat de separar gols i no gols)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#888888", label="Azar (AUC = 0.500)")
    roc_models = [
        ("Benchmark: statsbomb_xg", "#000000", 2.3),
        ("HistGradientBoosting (Full)", "#d62728", 2.1),
        ("LogReg L2 (Full + Triángulo)", "#1f77b4", 2.0),
        ("Random Forest (sin calibrar)", "#2ca02c", 1.9),
        ("KNN + Calibrated (Isotonic)", "#f4a261", 1.8),
        ("LogReg L2 (Sin Triángulo — Ablación)", "#17becf", 1.7),
        ("Baseline W1 (dist + angle)", "#7f7f7f", 1.7),
    ]
    for name, color, lw in roc_models:
        if name not in probs_dict:
            continue
        fpr, tpr, _ = roc_curve(y_test, probs_dict[name])
        auc_val = evaluate_probabilistic_predictions(y_test, probs_dict[name])["roc_auc"]
        axes[0].plot(fpr, tpr, lw=lw, color=color, label=f"{name} (AUC={auc_val:.4f})")

    axes[0].set_title("Curvas ROC en Test Holdout (Discriminación)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.2, loc="lower right")

    # Panel B: barreja cada variable a test per veure quant empitjora el Log-Loss (quant mes puja, mes important es)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_log_loss",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "delta_log_loss_mean": perm.importances_mean,
            "delta_log_loss_std": perm.importances_std,
        }
    ).sort_values("delta_log_loss_mean", ascending=True)

    tri_feats = set(NUM_TRIANGLE)
    colors = ["#e76f51" if f in tri_feats else "#1f77b4" for f in imp_df["feature"]]
    bars = axes[1].barh(
        imp_df["feature"],
        imp_df["delta_log_loss_mean"],
        xerr=imp_df["delta_log_loss_std"],
        color=colors,
        alpha=0.88,
        capsize=3,
    )
    axes[1].set_title("Permutation Importance — HistGradientBoosting (Test Holdout)")
    axes[1].set_xlabel("Aumento de Log-Loss al permutar variable (naranja = Triángulo de tiro)")
    axes[1].set_xlim(0, (imp_df["delta_log_loss_mean"] + imp_df["delta_log_loss_std"]).max() * 1.24)
    for bar, (_, row) in zip(bars, imp_df.iterrows()):
        val = float(row["delta_log_loss_mean"])
        err = float(row["delta_log_loss_std"])
        axes[1].text(val + err + 0.0010, bar.get_y() + bar.get_height() / 2, f"+{val:.4f}", va="center", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return imp_df.sort_values("delta_log_loss_mean", ascending=False).reset_index(drop=True)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega dades netes i fa el split per partit (80 train / 20 test)
    df = load_clean_shots(exclude_corners=True)

    # Features del porter i del defensa mes proper (generades per preper360.py).
    # Els valors absents (~0.1% sense porter o rival visible) s'imputen per mediana dins el Pipeline.
    ff = pd.read_csv(DATA_PROCESSED / "shots_ff_features.csv", usecols=["event_id"] + NUM_GK + NUM_NR)
    ff = ff.drop_duplicates("event_id")
    df = df.merge(ff, on="event_id", how="left")
    print(df[NUM_GK + NUM_NR].describe().round(2).to_string(), flush=True)

    train_idx, test_idx = get_match_grouped_split(df)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    y_train = train_df["goal"].to_numpy()
    y_test = test_df["goal"].to_numpy()
    groups_train = train_df["match_id"].to_numpy()

    # Carrega statsbomb_xg nomes per a test per comparar-lo al final (mai entra a entrenar)
    sb_xg_test = load_or_build_statsbomb_benchmark(test_df["event_id"]).to_numpy(dtype=float)
    assert not np.isnan(sb_xg_test).any(), "Faltan valores de statsbomb_xg en el conjunto de test."

    # Crea una vegada els 5 folds de GroupKFold dins de train per fer servir els mateixos a tot arreu
    gkf = GroupKFold(n_splits=5)
    cv_splits = list(gkf.split(train_df, y_train, groups=groups_train))

    # 1. Prova regularitzacio L2 i L1 en Regressio Logistica i guarda resultats
    print("1/5 — Ejecutando barrido de regularización LogReg L1 vs L2 (5-fold GroupKFold)...", flush=True)
    reg_df = sweep_logistic_regularization(train_df[ALL_FEATURES], y_train, cv_splits)
    reg_df.to_csv(OUTPUTS_DIR / "w3_regularization_cv.csv", index=False)
    best_l2_row = reg_df[reg_df["penalty"] == "L2"].sort_values("cv_log_loss_mean").iloc[0]
    best_l1_row = reg_df[reg_df["penalty"] == "L1"].sort_values("cv_log_loss_mean").iloc[0]
    best_c_l2 = float(best_l2_row["C"])
    best_c_l1 = float(best_l1_row["C"])

    # 2. Prova KNN (escalat vs sense escalar, k i pesos) i guarda millors opcions
    print("2/5 — Ejecutando barrido KNN (escalado vs sin escalar, k y weights)...", flush=True)
    knn_df = sweep_knn(train_df[ALL_FEATURES], y_train, cv_splits)
    knn_df.to_csv(OUTPUTS_DIR / "w3_knn_cv.csv", index=False)
    best_knn_scaled = knn_df[knn_df["scaled"]].sort_values("cv_log_loss_mean").iloc[0]
    best_knn_unscaled = knn_df[~knn_df["scaled"]].sort_values("cv_log_loss_mean").iloc[0]

    # 3. Ajusta Random Forest i HistGradientBoosting amb GroupKFold
    print("3/5 — Ajustando Random Forest y HistGradientBoosting (5-fold GroupKFold)...", flush=True)
    best_rf, rf_cv_df = tune_random_forest(train_df[ALL_FEATURES], y_train, cv_splits)
    best_hgb, hgb_cv_df = tune_hgb(train_df[ALL_FEATURES], y_train, cv_splits)
    rf_cv_df.to_csv(OUTPUTS_DIR / "w3_rf_cv.csv", index=False)
    hgb_cv_df.to_csv(OUTPUTS_DIR / "w3_hgb_cv.csv", index=False)

    # 4. Prepara totes les variants de models (baseline, ablacio sense triangle, L1, L2, KNN, RF, HGB i calibrats)
    print("4/5 — Entrenando modelos finales, ablación y calibración post-hoc (match-grouped)...", flush=True)
    m_base = Pipeline(
        [
            ("prep", make_preprocessor(NUM_BASE, [], scale_num=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    # Ablacio: mateix model L2 pero sense les variables del triangle per veure si aporten millora real
    m_lr_notri = Pipeline(
        [
            ("prep", make_preprocessor(NUM_BASE, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    m_lr_l2 = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    m_lr_l1 = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(penalty="l1", C=best_c_l1, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    m_knn_unscaled = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
            ("clf", KNeighborsClassifier(n_neighbors=int(best_knn_unscaled["n_neighbors"]), weights="uniform", n_jobs=-1)),
        ]
    )
    m_knn_scaled = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True, dense=True)),
            (
                "clf",
                KNeighborsClassifier(
                    n_neighbors=int(best_knn_scaled["n_neighbors"]),
                    weights=str(best_knn_scaled["weights"]),
                    n_jobs=-1,
                ),
            ),
        ]
    )
    # CalibratedClassifierCV ajusta una calibracio posterior fent servir els folds de GroupKFold
    m_knn_cal = CalibratedClassifierCV(estimator=m_knn_scaled, method="isotonic", cv=cv_splits)

    m_rf = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=int(best_rf["max_depth"]),
                    min_samples_leaf=int(best_rf["min_samples_leaf"]),
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    m_rf_cal = CalibratedClassifierCV(estimator=m_rf, method="isotonic", cv=cv_splits)

    m_hgb = Pipeline(
        [
            ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=int(best_hgb["max_depth"]),
                    learning_rate=float(best_hgb["learning_rate"]),
                    min_samples_leaf=int(best_hgb["min_samples_leaf"]),
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    m_hgb_cal_sig = CalibratedClassifierCV(estimator=m_hgb, method="sigmoid", cv=cv_splits)
    m_hgb_cal_iso = CalibratedClassifierCV(estimator=m_hgb, method="isotonic", cv=cv_splits)

    # Ablacion portero: mismos modelos pero sin las variables gk_*
    m_lr_old = Pipeline(
        [
            ("prep", make_preprocessor(NUM_OLD, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    m_hgb_old = Pipeline(
        [
            ("prep", make_preprocessor(NUM_OLD, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=int(best_hgb["max_depth"]),
                    learning_rate=float(best_hgb["learning_rate"]),
                    min_samples_leaf=int(best_hgb["min_samples_leaf"]),
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    m_lr_nonr = Pipeline(
        [
            ("prep", make_preprocessor(NUM_GK_ONLY, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    m_hgb_nonr = Pipeline(
        [
            ("prep", make_preprocessor(NUM_GK_ONLY, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=int(best_hgb["max_depth"]),
                    learning_rate=float(best_hgb["learning_rate"]),
                    min_samples_leaf=int(best_hgb["min_samples_leaf"]),
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    model_specs = [
        ("Baseline W1 (dist + angle)", m_base, NUM_BASE),
        ("LogReg L2 (Sin Triángulo — Ablación)", m_lr_notri, NO_TRIANGLE_FEATURES),
        ("LogReg L2 (Full + Triángulo)", m_lr_l2, ALL_FEATURES),
        ("LogReg L1 (Full + Triángulo)", m_lr_l1, ALL_FEATURES),
        ("KNN (SIN escalar — Pitfall)", m_knn_unscaled, ALL_FEATURES),
        ("KNN (Escalado, sin calibrar)", m_knn_scaled, ALL_FEATURES),
        ("KNN + Calibrated (Isotonic)", m_knn_cal, ALL_FEATURES),
        ("Random Forest (sin calibrar)", m_rf, ALL_FEATURES),
        ("Random Forest + Calibrated (Isotonic)", m_rf_cal, ALL_FEATURES),
        ("HistGradientBoosting (Full)", m_hgb, ALL_FEATURES),
        ("HistGradientBoosting (sin portero)", m_hgb_old, OLD_FEATURES),
        ("LogReg L2 (sin portero)", m_lr_old, OLD_FEATURES),
        ("HistGradientBoosting + Calibrated (Sigmoid)", m_hgb_cal_sig, ALL_FEATURES),
        ("HistGradientBoosting + Calibrated (Isotonic)", m_hgb_cal_iso, ALL_FEATURES),
        ("HistGradientBoosting (sin rival cercano)", m_hgb_nonr, GK_FEATURES),
        ("LogReg L2 (sin rival cercano)", m_lr_nonr, GK_FEATURES),
    ]
    # Entrena cada model a train i calcula les metriques a test
    probs_test: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, object]] = []

    for name, est, feat_cols in model_specs:
        est.fit(train_df[feat_cols], y_train)
        p_test = est.predict_proba(test_df[feat_cols])[:, 1]
        probs_test[name] = p_test
        m_test = evaluate_probabilistic_predictions(y_test, p_test)
        summary_rows.append({"model": name, "n_features": len(feat_cols), **m_test})

    # Afegeix statsbomb_xg a la comparativa final de test
    probs_test["Benchmark: statsbomb_xg"] = sb_xg_test
    m_sb = evaluate_probabilistic_predictions(y_test, sb_xg_test)
    summary_rows.append({"model": "Benchmark: statsbomb_xg", "n_features": 0, **m_sb})

    metrics_df = pd.DataFrame(summary_rows)
    metrics_df.to_csv(OUTPUTS_DIR / "w3_model_comparison.csv", index=False)

    # Desa els millors hiperparametres trobats a un JSON
    best_hyperparams = {
        "best_logreg_l2_C": best_c_l2,
        "best_logreg_l1_C": best_c_l1,
        "best_logreg_l1_nonzero_coefs": int(best_l1_row["n_nonzero_coefs"]),
        "best_knn_scaled": {
            "n_neighbors": int(best_knn_scaled["n_neighbors"]),
            "weights": str(best_knn_scaled["weights"]),
            "cv_log_loss": round(float(best_knn_scaled["cv_log_loss_mean"]), 4),
        },
        "best_knn_unscaled": {
            "n_neighbors": int(best_knn_unscaled["n_neighbors"]),
            "cv_log_loss": round(float(best_knn_unscaled["cv_log_loss_mean"]), 4),
        },
        "best_rf": {
            "max_depth": int(best_rf["max_depth"]),
            "min_samples_leaf": int(best_rf["min_samples_leaf"]),
            "cv_log_loss": round(float(best_rf["cv_log_loss_mean"]), 4),
        },
        "best_hgb": {
            "max_depth": int(best_hgb["max_depth"]),
            "learning_rate": float(best_hgb["learning_rate"]),
            "min_samples_leaf": int(best_hgb["min_samples_leaf"]),
            "cv_log_loss": round(float(best_hgb["cv_log_loss_mean"]), 4),
        },
    }
    with (OUTPUTS_DIR / "w3_best_hyperparams.json").open("w", encoding="utf-8") as f:
        json.dump(best_hyperparams, f, indent=2, ensure_ascii=False)

    # 5. Genera les 4 grafiques finals i guarda la importancia de variables
    print("5/5 — Generando figuras de W3...")
    plot_regularization_sweep(reg_df, FIGURES_DIR / "w3_regularization_C.png")
    plot_knn_sweep(knn_df, FIGURES_DIR / "w3_knn_tuning.png")
    plot_calibration_comparison(y_test, probs_test, metrics_df, FIGURES_DIR / "w3_calibration_curves.png")
    imp_df = plot_roc_and_importance(
        y_test, probs_test, m_hgb, test_df[ALL_FEATURES], FIGURES_DIR / "w3_roc_and_importance.png"
    )
    imp_df.to_csv(OUTPUTS_DIR / "w3_permutation_importance.csv", index=False)

    print("\n=== W3 MODELADO Y CALIBRACIÓN COMPLETADO ===")
    print("Permutation Importance (Δ Log-Loss en Test Holdout):")
    print(imp_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("Mejores hiperparámetros (5-fold GroupKFold en Train):")
    print(json.dumps(best_hyperparams, indent=2, ensure_ascii=False))
    print("\nResultados en Test Holdout (4,208 tiros | 174 partidos | 0 partidos compartidos):")
    cols_show = ["model", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece_10bins", "pred_mean", "actual_mean"]
    print(metrics_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()