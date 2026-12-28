"""
Script principal de la Semana 2 (W2) — Modelo de xG (probabilidad de gol).

Qué hace este archivo, en resumen:
1. Carga los 20.908 tiros limpios y los separa por PARTIDOS (80% entrenar / 20% examen final).
2. Usa Validación Cruzada por partidos (GroupKFold de 5 rondas) para elegir los mejores ajustes de:
   - Regresión Logística (probando regularización L1 y L2 y el parámetro C).
   - KNN (probando cuántos vecinos k usar y demostrando qué pasa si NO escalamos las variables).
   - Random Forest e HistGradientBoosting (modelos de árboles).
3. Entrena todos los modelos en Train, aplica calibración (CalibratedClassifierCV) y los evalúa
   en el examen final (Test Holdout) comparándolos contra statsbomb_xg (que NUNCA entra a entrenar).
4. Guarda las tablas en outputs/ y las 4 gráficas en outputs/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Importamos nuestras funciones de carga limpia y métricas desde src/load_data.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
    load_or_build_statsbomb_benchmark,
)

# ==============================================================================
# 1. DEFINICIÓN DE VARIABLES (NUNCA metemos equipo, jugador ni statsbomb_xg)
# ==============================================================================
NUM_BASE = ["dist_goal", "angle_deg"]  # Solo distancia y ángulo (Baseline W1)
NUM_TRIANGLE = ["outfield_rivals_in_triangle", "gk_in_triangle", "teammates_in_triangle"]  # Triángulo de tiro
CAT_CONTEXT = ["body_part", "technique", "shot_type", "position_group"]  # Variables de texto

NUM_FULL = NUM_BASE + NUM_TRIANGLE
ALL_FEATURES = NUM_FULL + CAT_CONTEXT          # Las 9 variables completas de W2
NO_TRIANGLE_FEATURES = NUM_BASE + CAT_CONTEXT  # Sin triángulo (para la prueba de ablación)


# ==============================================================================
# 2. PREPARACIÓN DE DATOS (ColumnTransformer) Y FUNCIÓN DE VALIDACIÓN CRUZADA
# ==============================================================================
def make_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_num: bool = True,
    dense: bool = False,
) -> ColumnTransformer:
    """
    Reparte qué hacer con cada tipo de columna:
    - Numéricas: StandardScaler las pone todas en la misma escala (media 0, desviación 1).
    - Texto: OneHotEncoder convierte palabras ("Head", "Volley"...) en columnas de 0 y 1.
      handle_unknown="ignore" evita errores si en Test sale una palabra rara no vista en Train.
    """
    steps = []
    if num_cols:
        steps.append(("num", StandardScaler() if scale_num else "passthrough", num_cols))
    if cat_cols:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), cat_cols))
    return ColumnTransformer(transformers=steps, remainder="drop")


def eval_cv(build_fn, X: pd.DataFrame, y: np.ndarray, cv_splits: list) -> dict[str, float]:
    """Evalúa un modelo en las 5 rondas de GroupKFold (sin tocar el Test final) y devuelve la media."""
    scores = []
    for tr_i, va_i in cv_splits:
        model = build_fn()
        model.fit(X.iloc[tr_i], y[tr_i])               # Estudia con 4 bloques de partidos
        probs = model.predict_proba(X.iloc[va_i])[:, 1]  # Predice xG (probabilidad de gol=1) en el 5.º
        scores.append(evaluate_probabilistic_predictions(y[va_i], probs))
    df_s = pd.DataFrame(scores)
    return {
        "cv_roc_auc_mean": float(df_s["roc_auc"].mean()),
        "cv_roc_auc_std": float(df_s["roc_auc"].std()),
        "cv_log_loss_mean": float(df_s["log_loss"].mean()),
        "cv_log_loss_std": float(df_s["log_loss"].std()),
        "cv_brier_mean": float(df_s["brier_score"].mean()),
    }


# ==============================================================================
# 3. BÚSQUEDA DE MEJORES AJUSTES (TUNING) USANDO SOLO TRAIN (GroupKFold)
# ==============================================================================
def tune_models(X_train: pd.DataFrame, y_train: np.ndarray, cv_splits: list) -> dict:
    """Prueba distintos ajustes para LogReg, KNN, Random Forest y HistGradientBoosting usando SOLO Train."""
    # --------------------------------------------------------------------------
    # A) REGRESIÓN LOGÍSTICA: suma pesos de cada variable y saca % de gol (0 a 1)
    #    - L2: encoge todos los pesos suavemente (mantiene las 22 columnas activas)
    #    - L1: puede poner pesos a 0.0 (apaga variables que no aportan)
    #    - C: "correa" del modelo (C pequeño = muy frenado; C grande = más libre)
    # --------------------------------------------------------------------------
    reg_rows = []                                            # Lista para guardar los resultados de cada C y L1/L2
    for penalty in ["l2", "l1"]:                             # Probamos primero L2 y luego L1
        for c in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:  # Probamos 9 valores de C (de más frenado a más libre)
            # Metemos escalado + modelo en Pipeline para no filtrar medias entre folds
            # solver="liblinear" porque soporta tanto L1 como L2
            fn = lambda p=penalty, cv=c: Pipeline([          # Función que fabrica un modelo LogReg limpio sin entrenar
                ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True)),  # 1.º Escala números y pasa texto a 0/1
                ("clf", LogisticRegression(penalty=p, C=cv, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),  # 2.º Regresión Logística
            ])
            res = eval_cv(fn, X_train, y_train, cv_splits)   # Nota media en 5 rondas de partidos (GroupKFold)
            m_full = fn().fit(X_train, y_train)              # Entrenamos en Train solo para contar pesos != 0
            coefs = m_full.named_steps["clf"].coef_[0]       # Lista con el peso de cada una de las 22 columnas
            reg_rows.append({"penalty": penalty.upper(), "C": c, "n_nonzero_coefs": int(np.sum(np.abs(coefs) > 1e-6)), "n_total_coefs": len(coefs), **res})  # Guardamos fila de resultados
    reg_df = pd.DataFrame(reg_rows)                          # Convertimos la lista en tabla DataFrame

    # --------------------------------------------------------------------------
    # B) KNN (K vecinos más cercanos): busca los k tiros pasados más parecidos
    #    - k: cuántos vecinos mirar (k=15 es ruidoso; k=151 da probabilidades suaves)
    #    - weights: "uniform" (todos votan igual) vs "distance" (los más cercanos pesan más)
    #    - scaled: True (StandardScaler) vs False (SIN escalar -> trampa porque el ángulo 0-180 tapa al portero 0-1)
    # --------------------------------------------------------------------------
    knn_rows = []                                            # Lista para guardar los resultados de cada k y escalado
    for scaled in [True, False]:                             # Probamos CON StandardScaler (True) y SIN escalar (False)
        for weights in (["uniform", "distance"] if scaled else ["uniform"]):  # Si está escalado probamos uniform y distance
            for k in [15, 31, 51, 75, 101, 151]:             # Probamos cuántos tiros vecinos mirar (de 15 a 151)
                # dense=True porque KNN necesita una tabla normal (no matriz dispersa)
                fn = lambda s=scaled, w=weights, nn=k: Pipeline([  # Función que fabrica un modelo KNN limpio
                    ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=s, dense=True)),  # 1.º Escala (o no) y pasa texto a 0/1
                    ("clf", KNeighborsClassifier(n_neighbors=nn, weights=w, n_jobs=-1)),          # 2.º Clasificador KNN
                ])
                knn_rows.append({"scaled": scaled, "weights": weights, "n_neighbors": k, **eval_cv(fn, X_train, y_train, cv_splits)})  # Evalúa en 5 rondas y guarda
    knn_df = pd.DataFrame(knn_rows)                          # Convertimos la lista en tabla DataFrame

    # --------------------------------------------------------------------------
    # C) RANDOM FOREST: 250 árboles independientes de preguntas sí/no que votan al final
    #    - scale_num=False: a los árboles les da igual la escala de los números
    #    - max_depth: cuántas preguntas seguidas puede hacer un árbol (para no memorizar)
    #    - min_samples_leaf: mínimo de tiros en una hoja final para no sacar reglas con 2 tiros
    # --------------------------------------------------------------------------
    rf_rows = []                                             # Lista para guardar resultados de Random Forest
    for md in [6, 10, 14]:                                   # Probamos 3 profundidades máximas de árbol
        for ml in [10, 25]:                                  # Probamos mínimo 10 o 25 tiros por hoja final
            fn = lambda d=md, l=ml: Pipeline([               # Función que fabrica un Random Forest limpio
                ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),  # 1.º Pasa números tal cual y texto a 0/1
                ("clf", RandomForestClassifier(n_estimators=250, max_depth=d, min_samples_leaf=l, random_state=RANDOM_STATE, n_jobs=-1)),  # 2.º 250 árboles
            ])
            rf_rows.append({"max_depth": md, "min_samples_leaf": ml, **eval_cv(fn, X_train, y_train, cv_splits)})  # Evalúa en 5 rondas y guarda
    rf_df = pd.DataFrame(rf_rows).sort_values("cv_log_loss_mean")  # Ordenamos de menor a mayor Log-Loss

    # --------------------------------------------------------------------------
    # D) HISTGRADIENTBOOSTING: árboles en cadena donde cada árbol corrige el error del anterior
    #    - max_depth (3, 5): árboles cortitos para no sobreajustar
    #    - learning_rate (0.03, 0.06): velocidad de aprendizaje (pasito a pasito)
    #    - early_stopping=True: reserva un 15% interno y se para si deja de mejorar
    # --------------------------------------------------------------------------
    hgb_rows = []                                            # Lista para guardar resultados de HistGradientBoosting
    for md in [3, 5]:                                        # Probamos árboles de 3 o 5 niveles de profundidad
        for lr in [0.03, 0.06]:                              # Probamos paso de aprendizaje lento (0.03) o medio (0.06)
            for ml in [25, 50]:                              # Probamos mínimo 25 o 50 tiros por hoja final
                fn = lambda d=md, r=lr, l=ml: Pipeline([     # Función que fabrica un HistGradientBoosting limpio
                    ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),  # 1.º Pasa números tal cual y texto a 0/1
                    ("clf", HistGradientBoostingClassifier(max_iter=300, max_depth=d, learning_rate=r, min_samples_leaf=l, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=RANDOM_STATE)),  # 2.º Boosting hasta 300 árboles con parada temprana
                ])
                hgb_rows.append({"max_depth": md, "learning_rate": lr, "min_samples_leaf": ml, **eval_cv(fn, X_train, y_train, cv_splits)})  # Evalúa en 5 rondas y guarda
    hgb_df = pd.DataFrame(hgb_rows).sort_values("cv_log_loss_mean")  # El primero es nuestro mejor ajuste

    return {"reg_df": reg_df, "knn_df": knn_df, "rf_df": rf_df, "hgb_df": hgb_df}


# ==============================================================================
# 4. GENERACIÓN DE LAS 4 GRÁFICAS DE W2
# ==============================================================================
def save_all_figures(
    reg_df: pd.DataFrame,
    knn_df: pd.DataFrame,
    y_test: np.ndarray,
    probs_test: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    best_hgb_model: Pipeline,
    X_test: pd.DataFrame,
) -> pd.DataFrame:
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})

    # Figura 1: Barrido de C en Regresión Logística (L1 vs L2)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for p, col, mk in [("L2", "#1f77b4", "o"), ("L1", "#e76f51", "s")]:
        sub = reg_df[reg_df["penalty"] == p]
        ax[0].plot(sub["C"], sub["cv_log_loss_mean"], marker=mk, label=f"LogReg {p}", color=col)
        ax[1].plot(sub["C"], sub["cv_roc_auc_mean"], marker=mk, label=f"LogReg {p}", color=col)
        ax[2].plot(sub["C"], sub["n_nonzero_coefs"], marker=mk, label=f"LogReg {p}", color=col)
    for a, t, yl in zip(ax, ["CV Log-Loss vs C (menor mejor)", "CV ROC-AUC vs C (mayor mejor)", "Pesos activos (|w|>0)"], ["Log-Loss", "ROC-AUC", "N.º pesos"]):
        a.set_xscale("log"); a.set_xlabel("C (escala log)"); a.set_title(t); a.set_ylabel(yl); a.legend()
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "w2_regularization_C.png", bbox_inches="tight"); plt.close(fig)

    # Figura 2: KNN escalado vs sin escalar
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for sc, w, col, lbl in [(True, "uniform", "#1f77b4", "Escalado + uniform"), (True, "distance", "#2a9d8f", "Escalado + distance"), (False, "uniform", "#d62728", "SIN escalar (Pitfall)")]:
        sub = knn_df[(knn_df["scaled"] == sc) & (knn_df["weights"] == w)].sort_values("n_neighbors")
        ax[0].plot(sub["n_neighbors"], sub["cv_log_loss_mean"], marker="o", color=col, label=lbl)
        ax[1].plot(sub["n_neighbors"], sub["cv_roc_auc_mean"], marker="o", color=col, label=lbl)
    ax[0].set_title("KNN: Log-Loss vs k"); ax[0].set_xlabel("k vecinos"); ax[0].set_ylabel("Log-Loss"); ax[0].legend()
    ax[1].set_title("KNN: ROC-AUC vs k"); ax[1].set_xlabel("k vecinos"); ax[1].set_ylabel("ROC-AUC"); ax[1].legend()
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "w2_knn_tuning.png", bbox_inches="tight"); plt.close(fig)

    # Figura 3: Curvas de Calibración + Ranking de Log-Loss en Test Holdout
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 6))
    ax[0].plot([0, 0.54], [0, 0.54], "--", color="#333", label="Calibración perfecta")
    for name, col, ls in [("Benchmark: statsbomb_xg", "#000", "-"), ("Baseline W1 (dist + angle)", "#7f7f7f", ":"), ("LogReg L2 (Full + Triángulo)", "#1f77b4", "-"), ("KNN (Escalado, sin calibrar)", "#e76f51", "--"), ("KNN + Calibrated (Isotonic)", "#f4a261", "-"), ("Random Forest (sin calibrar)", "#9467bd", "--"), ("HistGradientBoosting (Full)", "#d62728", "-")]:
        pt, pp = calibration_curve(y_test, probs_test[name], n_bins=10, strategy="quantile")
        brier = float(metrics_df.loc[metrics_df["model"] == name, "brier_score"].iloc[0])
        ax[0].plot(pp, pt, marker="o", linestyle=ls, color=col, markersize=5, label=f"{name} (Brier={brier:.4f})")
    ax[0].set_title("Curvas de Calibración (Test Holdout)"); ax[0].set_xlabel("xG predicho"); ax[0].set_ylabel("Goles reales"); ax[0].set_xlim(0, 0.54); ax[0].set_ylim(0, 0.54); ax[0].legend(fontsize=8)

    ord_df = metrics_df.sort_values("log_loss", ascending=False)
    bars = ax[1].barh(ord_df["model"], ord_df["log_loss"], color=["#222" if "statsbomb" in m else "#d62728" if "SIN" in m else "#1f77b4" for m in ord_df["model"]], alpha=0.88)
    ax[1].set_xlim(0.24, ord_df["log_loss"].max() * 1.13); ax[1].set_title("Comparativa Log-Loss en Test (menor mejor)"); ax[1].set_xlabel("Log-Loss")
    for b, (_, r) in zip(bars, ord_df.iterrows()):
        ax[1].text(b.get_width() + 0.002, b.get_y() + b.get_height() / 2, f"LL={r['log_loss']:.4f} | AUC={r['roc_auc']:.3f}", va="center", fontsize=8)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "w2_calibration_curves.png", bbox_inches="tight"); plt.close(fig)

    # Figura 4: Curvas ROC + Permutation Importance (qué variables pesan más)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    ax[0].plot([0, 1], [0, 1], "--", color="#888", label="Azar (0.50)")
    for name, col in [("Benchmark: statsbomb_xg", "#000"), ("HistGradientBoosting (Full)", "#d62728"), ("LogReg L2 (Full + Triángulo)", "#1f77b4"), ("Random Forest (sin calibrar)", "#2ca02c"), ("KNN + Calibrated (Isotonic)", "#f4a261"), ("LogReg L2 (Sin Triángulo — Ablación)", "#17becf"), ("Baseline W1 (dist + angle)", "#7f7f7f")]:
        fpr, tpr, _ = roc_curve(y_test, probs_test[name])
        auc = evaluate_probabilistic_predictions(y_test, probs_test[name])["roc_auc"]
        ax[0].plot(fpr, tpr, color=col, label=f"{name} (AUC={auc:.4f})")
    ax[0].set_title("Curvas ROC (Test Holdout)"); ax[0].set_xlabel("False Positive Rate"); ax[0].set_ylabel("True Positive Rate"); ax[0].legend(fontsize=8)

    # Baraja cada columna en Test 15 veces para ver cuánto empeora el Log-Loss sin esa variable
    perm = permutation_importance(best_hgb_model, X_test, y_test, scoring="neg_log_loss", n_repeats=15, random_state=RANDOM_STATE, n_jobs=1)
    imp_df = pd.DataFrame({"feature": X_test.columns, "delta_log_loss_mean": perm.importances_mean, "delta_log_loss_std": perm.importances_std}).sort_values("delta_log_loss_mean")
    bars = ax[1].barh(imp_df["feature"], imp_df["delta_log_loss_mean"], xerr=imp_df["delta_log_loss_std"], color=["#e76f51" if f in NUM_TRIANGLE else "#1f77b4" for f in imp_df["feature"]], capsize=3)
    ax[1].set_title("Importancia de Variables (naranja = Triángulo de tiro)"); ax[1].set_xlabel("Subida de Log-Loss al barajar la variable")
    ax[1].set_xlim(0, (imp_df["delta_log_loss_mean"] + imp_df["delta_log_loss_std"]).max() * 1.24)
    for b, (_, r) in zip(bars, imp_df.iterrows()):
        ax[1].text(r["delta_log_loss_mean"] + r["delta_log_loss_std"] + 0.001, b.get_y() + b.get_height() / 2, f"+{r['delta_log_loss_mean']:.4f}", va="center", fontsize=8.5)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "w2_roc_and_importance.png", bbox_inches="tight"); plt.close(fig)
    return imp_df.sort_values("delta_log_loss_mean", ascending=False).reset_index(drop=True)


# ==============================================================================
# 5. FLUJO PRINCIPAL (MAIN)
# ==============================================================================
def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Paso 1: Cargar tiros limpios y separar 80% Train / 20% Test por match_id (0 partidos compartidos)
    df = load_clean_shots(exclude_corners=True)
    train_idx, test_idx = get_match_grouped_split(df)
    train_df, test_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = train_df["goal"].to_numpy(), test_df["goal"].to_numpy()

    # Cargamos statsbomb_xg aparte SOLO para compararnos en Test (NUNCA entra al entrenamiento)
    sb_xg_test = load_or_build_statsbomb_benchmark(test_df["event_id"]).to_numpy(dtype=float)

    # Paso 2: Crear 5 bloques de partidos en Train para elegir ajustes y calibrar sin fuga de datos
    cv_splits = list(GroupKFold(n_splits=5).split(train_df, y_train, groups=train_df["match_id"].to_numpy()))

    print("1/3 — Buscando mejores ajustes en 5-fold GroupKFold...", flush=True)
    tuned = tune_models(train_df[ALL_FEATURES], y_train, cv_splits)
    tuned["reg_df"].to_csv(OUTPUTS_DIR / "w2_regularization_cv.csv", index=False)
    tuned["knn_df"].to_csv(OUTPUTS_DIR / "w2_knn_cv.csv", index=False)
    tuned["rf_df"].to_csv(OUTPUTS_DIR / "w2_rf_cv.csv", index=False)
    tuned["hgb_df"].to_csv(OUTPUTS_DIR / "w2_hgb_cv.csv", index=False)

    # Elegimos los ajustes ganadores de cada familia buscando la MENOR Log-Loss media en GroupKFold
    best_c_l2 = float(tuned["reg_df"][tuned["reg_df"]["penalty"] == "L2"].sort_values("cv_log_loss_mean").iloc[0]["C"])  # Mejor C de L2 (1.0)
    best_c_l1 = float(tuned["reg_df"][tuned["reg_df"]["penalty"] == "L1"].sort_values("cv_log_loss_mean").iloc[0]["C"])  # Mejor C de L1 (5.0)
    best_l1_nz = int(tuned["reg_df"][tuned["reg_df"]["penalty"] == "L1"].sort_values("cv_log_loss_mean").iloc[0]["n_nonzero_coefs"])  # Cuántos pesos dejó L1 (19/22)
    best_knn_sc = tuned["knn_df"][tuned["knn_df"]["scaled"]].sort_values("cv_log_loss_mean").iloc[0]   # Mejor KNN escalado (k=151, uniform)
    best_knn_un = tuned["knn_df"][~tuned["knn_df"]["scaled"]].sort_values("cv_log_loss_mean").iloc[0]  # Mejor KNN sin escalar (k=151)
    best_rf = tuned["rf_df"].iloc[0]                                                                   # Mejor Random Forest (depth=10, leaf=10)
    best_hgb = tuned["hgb_df"].iloc[0]                                                                 # Mejor HistGradientBoosting (depth=3, lr=0.03, leaf=25)

    # Paso 3: Construimos los modelos base con sus mejores ajustes para probarlos en Test Holdout
    m_knn_sc = Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True, dense=True)), ("clf", KNeighborsClassifier(n_neighbors=int(best_knn_sc["n_neighbors"]), weights=str(best_knn_sc["weights"]), n_jobs=-1))])  # KNN ganador (escalado)
    m_rf = Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)), ("clf", RandomForestClassifier(n_estimators=250, max_depth=int(best_rf["max_depth"]), min_samples_leaf=int(best_rf["min_samples_leaf"]), random_state=RANDOM_STATE, n_jobs=-1))])  # Random Forest ganador
    m_hgb = Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)), ("clf", HistGradientBoostingClassifier(max_iter=300, max_depth=int(best_hgb["max_depth"]), learning_rate=float(best_hgb["learning_rate"]), min_samples_leaf=int(best_hgb["min_samples_leaf"]), l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=RANDOM_STATE))])  # HistGradientBoosting ganador

    # Lista de los 12 experimentos a comparar:
    # - CalibratedClassifierCV reajusta las probabilidades usando cv=cv_splits (por partidos enteros)
    #   "sigmoid" = curva en S suave | "isotonic" = escalera flexible (mejora KNN, pero puede sobreajustar árboles)
    model_specs = [
        ("Baseline W1 (dist + angle)", Pipeline([("prep", make_preprocessor(NUM_BASE, [], True)), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))]), NUM_BASE),  # 1. Baseline solo distancia + ángulo
        ("LogReg L2 (Sin Triángulo — Ablación)", Pipeline([("prep", make_preprocessor(NUM_BASE, CAT_CONTEXT, True)), ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE))]), NO_TRIANGLE_FEATURES),  # 2. Prueba sin triángulo de tiro
        ("LogReg L2 (Full + Triángulo)", Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, True)), ("clf", LogisticRegression(penalty="l2", C=best_c_l2, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE))]), ALL_FEATURES),  # 3. LogReg L2 con todas las 9 variables
        ("LogReg L1 (Full + Triángulo)", Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, True)), ("clf", LogisticRegression(penalty="l1", C=best_c_l1, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE))]), ALL_FEATURES),  # 4. LogReg L1 con todas las 9 variables
        ("KNN (SIN escalar — Pitfall)", Pipeline([("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)), ("clf", KNeighborsClassifier(n_neighbors=int(best_knn_un["n_neighbors"]), weights="uniform", n_jobs=-1))]), ALL_FEATURES),  # 5. KNN sin escalar (para demostrar el error)
        ("KNN (Escalado, sin calibrar)", m_knn_sc, ALL_FEATURES),                                      # 6. KNN escalado tal cual
        ("KNN + Calibrated (Isotonic)", CalibratedClassifierCV(estimator=m_knn_sc, method="isotonic", cv=cv_splits), ALL_FEATURES),  # 7. KNN escalado + calibrado
        ("Random Forest (sin calibrar)", m_rf, ALL_FEATURES),                                          # 8. Random Forest tal cual
        ("Random Forest + Calibrated (Isotonic)", CalibratedClassifierCV(estimator=m_rf, method="isotonic", cv=cv_splits), ALL_FEATURES),  # 9. Random Forest + calibrado
        ("HistGradientBoosting (Full)", m_hgb, ALL_FEATURES),                                          # 10. HistGradientBoosting tal cual (nuestro ganador)
        ("HistGradientBoosting + Calibrated (Sigmoid)", CalibratedClassifierCV(estimator=m_hgb, method="sigmoid", cv=cv_splits), ALL_FEATURES),   # 11. HGB + calibración suave Sigmoid
        ("HistGradientBoosting + Calibrated (Isotonic)", CalibratedClassifierCV(estimator=m_hgb, method="isotonic", cv=cv_splits), ALL_FEATURES),  # 12. HGB + calibración escalera Isotonic
    ]

    print("2/3 — Entrenando los 12 modelos y evaluando en Test Holdout...", flush=True)
    probs_test, rows = {}, []
    for name, est, cols in model_specs:
        est.fit(train_df[cols], y_train)                     # Entrena solo con los 693 partidos de Train
        p = est.predict_proba(test_df[cols])[:, 1]           # Predice xG (probabilidad de gol=1) en los 174 de Test
        probs_test[name] = p                                 # Guardamos predicciones para pintar las curvas luego
        rows.append({"model": name, "n_features": len(cols), **evaluate_probabilistic_predictions(y_test, p)})  # Calculamos AUC, Log-Loss, Brier y ECE

    # Añadimos statsbomb_xg solo como referencia externa para ver qué cerca estamos
    probs_test["Benchmark: statsbomb_xg"] = sb_xg_test       # Guardamos xG de StatsBomb para dibujarlo en las curvas
    rows.append({"model": "Benchmark: statsbomb_xg", "n_features": 0, **evaluate_probabilistic_predictions(y_test, sb_xg_test)})  # Calculamos sus métricas en el mismo Test

    metrics_df = pd.DataFrame(rows)                          # Tabla final con todos los modelos y métricas
    metrics_df.to_csv(OUTPUTS_DIR / "w2_model_comparison.csv", index=False)  # Guardamos la tabla maestra en outputs/

    best_hp = {
        "best_logreg_l2_C": best_c_l2, "best_logreg_l1_C": best_c_l1, "best_logreg_l1_nonzero_coefs": best_l1_nz,
        "best_knn_scaled": {"n_neighbors": int(best_knn_sc["n_neighbors"]), "weights": str(best_knn_sc["weights"]), "cv_log_loss": round(float(best_knn_sc["cv_log_loss_mean"]), 4)},
        "best_knn_unscaled": {"n_neighbors": int(best_knn_un["n_neighbors"]), "cv_log_loss": round(float(best_knn_un["cv_log_loss_mean"]), 4)},
        "best_rf": {"max_depth": int(best_rf["max_depth"]), "min_samples_leaf": int(best_rf["min_samples_leaf"]), "cv_log_loss": round(float(best_rf["cv_log_loss_mean"]), 4)},
        "best_hgb": {"max_depth": int(best_hgb["max_depth"]), "learning_rate": float(best_hgb["learning_rate"]), "min_samples_leaf": int(best_hgb["min_samples_leaf"]), "cv_log_loss": round(float(best_hgb["cv_log_loss_mean"]), 4)},
    }
    with (OUTPUTS_DIR / "w2_best_hyperparams.json").open("w", encoding="utf-8") as f:
        json.dump(best_hp, f, indent=2, ensure_ascii=False)

    print("3/3 — Guardando gráficas e importancia de variables...", flush=True)
    imp_df = save_all_figures(tuned["reg_df"], tuned["knn_df"], y_test, probs_test, metrics_df, m_hgb, test_df[ALL_FEATURES])
    imp_df.to_csv(OUTPUTS_DIR / "w2_permutation_importance.csv", index=False)

    print("\n=== W2 COMPLETADO ===")
    print(metrics_df[["model", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece_10bins"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
