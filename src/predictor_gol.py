"""Predictor de probabilitat de gol (xG) — Mode Manual (W3/W2) i Evaluacio Mundial 2018+2022.

Entrena exclusivament sobre el split Train de La Liga (per match_id, sense data leakage
ni statsbomb_xg) usant les 19 variables finals de W3 amb SimpleImputer dins el Pipeline.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    DATA_PROCESSED,
    OUTPUTS_DIR,
    RANDOM_STATE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
)
from preper360 import free_angle  # noqa: E402
from train_evaluate_w2 import ALL_FEATURES as W2_FEATURES  # noqa: E402
from train_evaluate_w2 import CAT_CONTEXT, NUM_FULL as W2_NUM_FULL  # noqa: E402
from train_evaluate_w2 import make_preprocessor as make_w2_preprocessor  # noqa: E402
from train_w3 import ALL_FEATURES as W3_FEATURES  # noqa: E402
from train_w3 import NUM_FULL as W3_NUM_FULL  # noqa: E402
from train_w3 import NUM_GK, NUM_NR  # noqa: E402
from train_w3 import make_preprocessor as make_w3_preprocessor  # noqa: E402
from w2_weight_scenarios import TODAS, construir  # noqa: E402

GX, GY_CENTER, GY1, GY2 = 120.0, 40.0, 36.0, 44.0


@lru_cache(maxsize=1)
def _get_models() -> dict[str, object]:
    """Carrega dades netes de La Liga (W2 i W3), separa Train per match_id i entrena."""
    df_w2 = load_clean_shots(exclude_corners=True)
    ff = pd.read_csv(DATA_PROCESSED / "shots_ff_features.csv", usecols=["event_id"] + NUM_GK + NUM_NR).drop_duplicates("event_id")
    df_w3 = df_w2.merge(ff, on="event_id", how="left")

    train_idx, _ = get_match_grouped_split(df_w2)
    train_w2 = df_w2.iloc[train_idx].reset_index(drop=True)
    train_w3 = df_w3.iloc[train_idx].reset_index(drop=True)
    y_train = train_w2["goal"].to_numpy()

    # Models de W2 (9 variables)
    modelo_hgb = Pipeline(
        [
            ("prep", make_w2_preprocessor(W2_NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=3,
                    learning_rate=0.03,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(train_w2[W2_FEATURES], y_train)

    modelo_logreg = construir({"geo": 1, "def": 1, "port": 1, "cat": 1}, C=1.0).fit(
        train_w2[TODAS], y_train
    )

    # Models finals de W3 (19 variables amb SimpleImputer dins el Pipeline)
    hgb_w3 = Pipeline(
        [
            ("prep", make_w3_preprocessor(W3_NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    max_depth=3,
                    learning_rate=0.06,
                    min_samples_leaf=50,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(train_w3[W3_FEATURES], y_train)

    logreg_w3 = Pipeline(
        [
            ("prep", make_w3_preprocessor(W3_NUM_FULL, CAT_CONTEXT, scale_num=True)),
            ("clf", LogisticRegression(C=0.5, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    ).fit(train_w3[W3_FEATURES], y_train)

    return {
        "df": df_w2,
        "hgb": modelo_hgb,
        "logreg": modelo_logreg,
        "hgb_w3": hgb_w3,
        "logreg_w3": logreg_w3,
    }


def geometria(x: float, y: float) -> tuple[float, float]:
    """Calcula distancia al centre de porteria (120, 40) i angle als pals."""
    dx = GX - x
    v1, v2 = GY1 - y, GY2 - y
    den = max(np.hypot(dx, v1) * np.hypot(dx, v2), 1e-6)
    ang = np.degrees(np.arccos(np.clip((dx * dx + v1 * v2) / den, -1, 1)))
    return float(np.hypot(dx, GY_CENTER - y)), float(ang)


def geometria_portero(x: float, y: float, gk_x: float, gk_y: float) -> dict[str, float]:
    """Calcula les 5 variables de W3 a partir de la posicio (gk_x, gk_y) del porter."""
    g = np.array([gk_x - x, gk_y - y], dtype=float)
    v = np.array([GX - x, GY_CENTER - y], dtype=float)
    vv = float(v @ v)
    t = float(np.clip((g @ v) / vv, 0.0, 1.0)) if vv > 0 else 0.0
    return {
        "gk_dist": float(np.hypot(g[0], g[1])),
        "gk_depth": float(GX - gk_x),
        "gk_lateral": float(gk_y - GY_CENTER),
        "gk_off_line": float(np.linalg.norm(g - t * v)),
        "free_angle_gk": free_angle(x, y, [(gk_x, gk_y)], 0.6),
    }


def interpretar_xg(p: float) -> str:
    """Tradueix una probabilitat xG continua a un nivell qualitatiu d'ocasio."""
    if p < 0.05:
        return "Ocasión muy baja (tiro lejano o muy bloqueado)"
    if p < 0.12:
        return "Ocasión baja (por debajo de la media de La Liga, ~11.8%)"
    if p < 0.25:
        return "Ocasión media (tiro peligroso)"
    if p < 0.45:
        return "Ocasión clara (alta probabilidad de gol)"
    return "Ocasión muy clara (gran oportunidad)"


def predecir(
    x: float,
    y: float,
    body_part: str,
    technique: str,
    shot_type: str,
    position_group: str,
    rivales_triangulo: int,
    companeros_triangulo: int,
    portero_en_triangulo: int,
    modelo_tipo: str = "hgb",
) -> float:
    """Estima l'xG (mode rapid W2 de 9 variables) per a un tir descrit manualment."""
    bundle = _get_models()
    if modelo_tipo not in ("hgb", "logreg"):
        raise ValueError(f"modelo_tipo no valido: {modelo_tipo}. Usa 'hgb' o 'logreg'.")

    dist, ang = geometria(x, y)
    fila = pd.DataFrame(
        [
            {
                "dist_goal": dist,
                "angle_deg": ang,
                "outfield_rivals_in_triangle": rivales_triangulo,
                "teammates_in_triangle": companeros_triangulo,
                "gk_in_triangle": portero_en_triangulo,
                "body_part": body_part,
                "technique": technique,
                "shot_type": shot_type,
                "position_group": position_group,
            }
        ]
    )
    cols = W2_FEATURES if modelo_tipo == "hgb" else TODAS
    return float(bundle[modelo_tipo].predict_proba(fila[cols])[0, 1])


def predecir_w3(
    x: float,
    y: float,
    gk_x: float,
    gk_y: float,
    body_part: str,
    technique: str,
    shot_type: str,
    position_group: str,
    rivales_triangulo: int,
    companeros_triangulo: int,
    portero_en_triangulo: int,
    modelo_tipo: str = "hgb",
    nearest_opp_dist: float | None = None,
    nr_dx: float | None = None,
    nr_off_line: float | None = None,
    nr_angle: float | None = None,
    nr_in_tri: int | None = None,
) -> float:
    """Estima l'xG (mode W3 de 19 variables; els camps opcionals del rival s'imputen al Pipeline)."""
    bundle = _get_models()
    if modelo_tipo not in ("hgb", "logreg"):
        raise ValueError(f"modelo_tipo no valido: {modelo_tipo}. Usa 'hgb' o 'logreg'.")

    dist, ang = geometria(x, y)
    gk_feats = geometria_portero(x, y, gk_x, gk_y)
    fila = pd.DataFrame(
        [
            {
                "dist_goal": dist,
                "angle_deg": ang,
                "outfield_rivals_in_triangle": rivales_triangulo,
                "teammates_in_triangle": companeros_triangulo,
                "gk_in_triangle": portero_en_triangulo,
                **gk_feats,
                "nearest_opp_dist": np.nan if nearest_opp_dist is None else float(nearest_opp_dist),
                "nr_dx": np.nan if nr_dx is None else float(nr_dx),
                "nr_off_line": np.nan if nr_off_line is None else float(nr_off_line),
                "nr_angle": np.nan if nr_angle is None else float(nr_angle),
                "nr_in_tri": np.nan if nr_in_tri is None else int(nr_in_tri),
                "body_part": body_part,
                "technique": technique,
                "shot_type": shot_type,
                "position_group": position_group,
            }
        ]
    )
    key = "hgb_w3" if modelo_tipo == "hgb" else "logreg_w3"
    return float(bundle[key].predict_proba(fila[W3_FEATURES])[0, 1])


def predecir_mundial(
    shots_csv: str | Path = DATA_PROCESSED / "shots_worldcup_features.csv",
    ff_csv: str | Path = DATA_PROCESSED / "shots_worldcup_ff_features.csv",
    bench_csv: str | Path = DATA_PROCESSED / "statsbomb_xg_worldcup_benchmark.csv",
    out_csv: str | Path = OUTPUTS_DIR / "w3_predicciones_mundial.csv",
) -> pd.DataFrame:
    """Avalua els models W3 (19 variables, entrenats nomes a La Liga) sobre el Mundial 2018+2022."""
    bundle = _get_models()
    df = load_clean_shots(csv_path=Path(shots_csv), exclude_corners=True)
    ff = pd.read_csv(ff_csv, usecols=["event_id"] + NUM_GK + NUM_NR).drop_duplicates("event_id")
    df = df.merge(ff, on="event_id", how="left")

    df["xg_hgb_w3"] = bundle["hgb_w3"].predict_proba(df[W3_FEATURES])[:, 1]
    df["xg_logreg_w3"] = bundle["logreg_w3"].predict_proba(df[W3_FEATURES])[:, 1]

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    y_real = df["goal"].to_numpy()
    m_hgb = evaluate_probabilistic_predictions(y_real, df["xg_hgb_w3"].to_numpy())
    m_lr = evaluate_probabilistic_predictions(y_real, df["xg_logreg_w3"].to_numpy())

    bench_path = Path(bench_csv)
    sb_msg = ""
    if bench_path.exists():
        sb_map = pd.read_csv(bench_path).drop_duplicates("event_id").set_index("event_id")["xg_statsbomb"].astype(float)
        sb_probs = pd.Series(list(df["event_id"])).map(sb_map).to_numpy(dtype=float)
        m_sb = evaluate_probabilistic_predictions(y_real, sb_probs)
        sb_msg = (
            f"\nStatsBomb xG   -> AUC={m_sb['roc_auc']:.4f} | Log-Loss={m_sb['log_loss']:.4f} "
            f"| Brier={m_sb['brier_score']:.4f} | xG mitja={m_sb['pred_mean']:.4f}"
        )

    print("\n=== RESULTATS PREDICTOR MUNDIAL 2018+2022 (MODELS W3 19 VARS) ===")
    print(f"Partits: {df['match_id'].nunique()} | Tirs nets: {len(df):,} | Gols reals: {int(y_real.sum())} ({y_real.mean():.2%})")
    print(
        f"HGB (W3)       -> AUC={m_hgb['roc_auc']:.4f} | Log-Loss={m_hgb['log_loss']:.4f} "
        f"| Brier={m_hgb['brier_score']:.4f} | xG mitja={m_hgb['pred_mean']:.4f}"
    )
    print(
        f"LogReg L2 (W3) -> AUC={m_lr['roc_auc']:.4f} | Log-Loss={m_lr['log_loss']:.4f} "
        f"| Brier={m_lr['brier_score']:.4f} | xG mitja={m_lr['pred_mean']:.4f}"
        + sb_msg
    )
    print(f"Guardat a: {out_csv}")
    return df


def elegir(nombre: str, opciones: list[str]) -> str:
    """Demana una opcio valida per consola dins la llista de categories disponibles."""
    print(f"\n{nombre}: {opciones}")
    while True:
        v = input("> ").strip()
        if v in opciones:
            return v
        print("Valor no válido, copia uno de la lista.")


def num(msg: str, tipo=float, minimo: float | None = None, maximo: float | None = None):
    """Llegeix un numero valid per consola comprovant el rang permes."""
    while True:
        try:
            val = tipo(input(msg))
            if minimo is not None and val < minimo:
                print(f"Debe ser >= {minimo}.")
                continue
            if maximo is not None and val > maximo:
                print(f"Debe ser <= {maximo}.")
                continue
            return val
        except ValueError:
            print("Número no válido.")


if __name__ == "__main__":
    df_clean = _get_models()["df"]
    print("\n=== PREDICTOR DE xG (TRAIN LA LIGA MATCH-GROUPED) ===")
    print("1. Predecir un tiro manualmente (W3 o W2 rápido)")
    print("2. Evaluar los modelos W3 (19 vars) sobre el Mundial 2018+2022")

    modo = input("\nSelecciona modo (1/2): ").strip()
    if modo == "2":
        predecir_mundial()
    elif modo == "1":
        print("Coordenadas StatsBomb: x en [60, 120] (portería rival en x=120), y en [0, 80] (centro y=40)")
        while True:
            submodo = num("Submodo -> 1: W3 con posición del portero | 2: W2 rápido sin portero: ", int, 1, 2)
            x = num("x del tirador [60-120]: ", float, 60.0, 120.0)
            y = num("y del tirador [0-80]: ", float, 0.0, 80.0)
            bp = elegir("body_part", sorted(df_clean.body_part.dropna().unique()))
            te = elegir("technique", sorted(df_clean.technique.dropna().unique()))
            st = elegir("shot_type", sorted(df_clean.shot_type.dropna().unique()))
            gp = elegir("position_group", sorted(df_clean.position_group.unique()))
            rv = num("Defensas rivales de campo en el triángulo (sin portero, >=0): ", int, 0)
            cp = num("Compañeros en el triángulo (>=0): ", int, 0)
            gk = num("Portero en el triángulo (1 sí / 0 no): ", int, 0, 1)

            dist, ang = geometria(x, y)
            if submodo == 1:
                gk_x = num("x del portero [60-120] (ej. 118.5): ", float, 60.0, 120.0)
                gk_y = num("y del portero [0-80] (ej. 40.0): ", float, 0.0, 80.0)
                gk_info = geometria_portero(x, y, gk_x, gk_y)
                p_hgb = predecir_w3(x, y, gk_x, gk_y, bp, te, st, gp, rv, cp, gk, modelo_tipo="hgb")
                p_lr = predecir_w3(x, y, gk_x, gk_y, bp, te, st, gp, rv, cp, gk, modelo_tipo="logreg")
                print(
                    f"\nGeometría -> dist: {dist:.2f} | ángulo: {ang:.2f}° | "
                    f"gk_dist: {gk_info['gk_dist']:.2f} | free_angle_gk: {gk_info['free_angle_gk']:.2f}°"
                )
                print(f"xG HistGradientBoosting (W3): {p_hgb:.3f} ({p_hgb:.1%}) — {interpretar_xg(p_hgb)}")
                print(f"xG LogReg L2 C=0.5 (W3):      {p_lr:.3f} ({p_lr:.1%})")
            else:
                p_hgb = predecir(x, y, bp, te, st, gp, rv, cp, gk, modelo_tipo="hgb")
                p_lr = predecir(x, y, bp, te, st, gp, rv, cp, gk, modelo_tipo="logreg")
                print(f"\nGeometría -> distancia: {dist:.2f} | ángulo: {ang:.2f}°")
                print(f"xG HistGradientBoosting (W2): {p_hgb:.3f} ({p_hgb:.1%}) — {interpretar_xg(p_hgb)}")
                print(f"xG LogReg L2 C=1.0 (W2):      {p_lr:.3f} ({p_lr:.1%})")

            if input("\n¿Otro tiro? (s/n): ").strip().lower() != "s":
                break
    else:
        print("Opción no válida.")
