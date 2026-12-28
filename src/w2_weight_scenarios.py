"""
Avalua escenaris de regressio logistica amb pesos manuals per grup de variables
(geometria, defenses, porter i categoriques). Selecciona i ordena els escenaris
amb validacio creuada GroupKFold(5) dins de Train per evitar decidir sobre Test,
i reporta tambe les metriques al conjunt Test Holdout juntament amb statsbomb_xg.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
    load_or_build_statsbomb_benchmark,
)

GRUPOS = {
    "geo": ["dist_goal", "angle_deg"],
    "def": ["outfield_rivals_in_triangle", "teammates_in_triangle"],
    "port": ["gk_in_triangle"],
}
CAT = ["body_part", "technique", "shot_type", "position_group"]
TODAS = sum(GRUPOS.values(), []) + CAT

# Pes 0 = el grup no entra; >1 = mes pes relatiu; <1 = menys pes relatiu
ESCENARIOS = {
    "1 solo geometría":   {"geo": 1, "def": 0, "port": 0, "cat": 0},
    "2 geo + defensas":   {"geo": 1, "def": 1, "port": 0, "cat": 0},
    "3 geo + portero":    {"geo": 1, "def": 0, "port": 1, "cat": 0},
    "4 geo + def + port": {"geo": 1, "def": 1, "port": 1, "cat": 0},
    "5 todo igual":       {"geo": 1, "def": 1, "port": 1, "cat": 1},
    "6 geometría x3":     {"geo": 3, "def": 1, "port": 1, "cat": 1},
    "7 defensas x3":      {"geo": 1, "def": 3, "port": 1, "cat": 1},
    "8 portero x3":       {"geo": 1, "def": 1, "port": 3, "cat": 1},
    "9 categóricas x0.3": {"geo": 1, "def": 1, "port": 1, "cat": 0.3},
    "10 categóricas x3":  {"geo": 1, "def": 1, "port": 1, "cat": 3},
}


def construir(pesos: dict, C: float) -> Pipeline:
    """Construeix el Pipeline de preprocessament amb pesos i Regressio Logistica."""
    trans, tw = [], {}
    for g, cols in GRUPOS.items():
        if pesos[g] > 0:
            trans.append((g, StandardScaler(), cols))
            tw[g] = pesos[g]
    if pesos["cat"] > 0:
        trans.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT))
        tw["cat"] = pesos["cat"]
    ct = ColumnTransformer(trans, transformer_weights=tw)
    return Pipeline([("p", ct), ("m", LogisticRegression(C=C, max_iter=3000, random_state=RANDOM_STATE))])


def _eval_group_cv(
    pesos: dict,
    C: float,
    train_df: pd.DataFrame,
    cv_splits: list[tuple],
) -> dict[str, float]:
    """Avalua un escenari amb GroupKFold(5) dins de Train per no tocar Test."""
    fold_rows = []
    X_tr = train_df[TODAS]
    y_tr = train_df["goal"].to_numpy()
    for tr_i, va_i in cv_splits:
        modelo = construir(pesos, C).fit(X_tr.iloc[tr_i], y_tr[tr_i])
        p_va = modelo.predict_proba(X_tr.iloc[va_i])[:, 1]
        fold_rows.append(evaluate_probabilistic_predictions(y_tr[va_i], p_va))
    fdf = pd.DataFrame(fold_rows)
    return {
        "cv_roc_auc": float(fdf["roc_auc"].mean()),
        "cv_log_loss": float(fdf["log_loss"].mean()),
        "cv_brier_score": float(fdf["brier_score"].mean()),
        "cv_ece_10bins": float(fdf["ece_10bins"].mean()),
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_shots(exclude_corners=True)
    tr, te = get_match_grouped_split(df)
    train = df.iloc[tr].reset_index(drop=True)
    test = df.iloc[te].reset_index(drop=True)
    sb = load_or_build_statsbomb_benchmark(test["event_id"]).to_numpy(dtype=float)

    # Folds agrupats per match_id estrictament dins de Train
    gkf = GroupKFold(n_splits=5)
    cv_splits = list(gkf.split(train[TODAS], train["goal"], groups=train["match_id"]))

    filas = []
    for C in [0.01, 0.1, 1.0]:
        for nombre, pesos in ESCENARIOS.items():
            cv_metrics = _eval_group_cv(pesos, C, train, cv_splits)
            m = construir(pesos, C).fit(train[TODAS], train["goal"])
            p_test = m.predict_proba(test[TODAS])[:, 1]
            test_raw = evaluate_probabilistic_predictions(test["goal"], p_test)
            test_metrics = {f"test_{k}": v for k, v in test_raw.items()}
            filas.append({"C": C, "escenario": nombre, **cv_metrics, **test_metrics})

    res = pd.DataFrame(filas)
    res.to_csv(OUTPUTS_DIR / "w2_weight_scenarios.csv", index=False)

    cols = [
        "escenario",
        "cv_roc_auc",
        "cv_log_loss",
        "test_roc_auc",
        "test_log_loss",
        "test_brier_score",
        "test_ece_10bins",
    ]
    for C, g in res.groupby("C"):
        print(f"\n=== C = {C} (ordenat per cv_log_loss en 5-fold GroupKFold) ===")
        print(g[cols].sort_values("cv_log_loss").to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    ref = evaluate_probabilistic_predictions(test["goal"], sb)
    print(f"\nReferencia StatsBomb xG (Test Holdout): logloss={ref['log_loss']:.4f} auc={ref['roc_auc']:.4f}")

    # Desa els coeficients estandarditzats amb C=0.1 per comparar la magnitud entre escenaris
    coefs = {}
    for nombre, pesos in ESCENARIOS.items():
        m = construir(pesos, 0.1).fit(train[TODAS], train["goal"])
        coefs[nombre] = pd.Series(m["m"].coef_[0], index=m["p"].get_feature_names_out())
    pd.DataFrame(coefs).round(3).to_csv(OUTPUTS_DIR / "w2_weight_scenarios_coefs.csv")


if __name__ == "__main__":
    main()
