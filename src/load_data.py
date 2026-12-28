"""
Aquest fitxer centralitza la carrega de dades netes de xuts per no repetir
codi a cada script. Comprova q no hi hagi data leakage amb statsbomb_xg,
filtra penals, xuts des de camp propi i corners directes, agrupa les 25
posicions d'StatsBomb en 4 rols, fa el split train/test per partit (match_id)
sense solapaments i calcula les metriques per avaluar els models.
"""

from __future__ import annotations  # permet escriure anotacions de tipus modernes com str | Path o list[int]

import json  # per llegir json crus si cal generar el benchmark d'statsbomb_xg
from pathlib import Path  # rutes de fitxers i carpetes portables
from typing import Iterable  # per indicar q un parametre pot ser una llista, tupla, serie, etc.

import numpy as np  # calculs numerics i arrays
import pandas as pd  # taules (DataFrames i Series)
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score  # metriques probabilistiques
from sklearn.model_selection import GroupShuffleSplit  # split train/test respectant grups (partits)

# Rutes base del projecte (resolve().parent.parent puja de src/ a l'arrel del repo)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PROCESSED = BASE_DIR / "data" / "processed"
DATA_RAW = BASE_DIR / "data" / "raw_data"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Rutes dels CSV principals i del benchmark extern
SHOTS_FEATURES_CSV = DATA_PROCESSED / "shots_laliga_features.csv"
PARTIDOS_CSV = DATA_PROCESSED / "partidos.csv"
EQUIPOS_CSV = DATA_PROCESSED / "equipos.csv"
TIROS_RAW_CSV = DATA_PROCESSED / "tiros.csv"
BENCHMARK_CSV = DATA_PROCESSED / "statsbomb_xg_benchmark.csv"

RANDOM_STATE = 42  # llavor fixa perq el split sigui sempre igual i reproduible
TEST_SIZE = 0.20  # 20% dels partits per a test i 80% per a train

# Diccionari per agrupar les 25 posicions concretes d'StatsBomb en 4 rols futbolistics
POSITION_GROUP_MAP: dict[str, str] = {
    # Delanteros y extremos
    "Center Forward": "Delantero",
    "Left Center Forward": "Delantero",
    "Right Center Forward": "Delantero",
    "Secondary Striker": "Delantero",
    "Left Wing": "Delantero",
    "Right Wing": "Delantero",
    # Mediocentros e interiores
    "Center Attacking Midfield": "Mediocentro",
    "Left Attacking Midfield": "Mediocentro",
    "Right Attacking Midfield": "Mediocentro",
    "Center Midfield": "Mediocentro",
    "Left Center Midfield": "Mediocentro",
    "Right Center Midfield": "Mediocentro",
    "Left Midfield": "Mediocentro",
    "Right Midfield": "Mediocentro",
    "Center Defensive Midfield": "Mediocentro",
    "Left Defensive Midfield": "Mediocentro",
    "Right Defensive Midfield": "Mediocentro",
    # Defensas y carrileros
    "Center Back": "Defensa",
    "Left Center Back": "Defensa",
    "Right Center Back": "Defensa",
    "Left Back": "Defensa",
    "Right Back": "Defensa",
    "Left Wing Back": "Defensa",
    "Right Wing Back": "Defensa",
    # Porteros
    "Goalkeeper": "Portero",
}


def add_position_group(df: pd.DataFrame, col: str = "position") -> pd.DataFrame:
    """Agrupa las 25 posiciones detalladas de StatsBomb en 4 roles futbolísticos."""
    out = df.copy()  # copiem per no modificar el DataFrame original per accident
    # Tradueix cada posicio detallada al seu grup; si no hi es, posa "Otro"
    out["position_group"] = out[col].map(POSITION_GROUP_MAP).fillna("Otro")
    return out


def load_clean_shots(
    csv_path: Path = SHOTS_FEATURES_CSV,
    exclude_corners: bool = True,  # per defecte treiem corners directes
) -> pd.DataFrame:
    """Carga el dataset de tiros limpios de La Liga con validaciones anti-pitfalls."""
    df = pd.read_csv(csv_path)  # carrega el CSV net de xuts

    # 1. Salvaguarda anti-trampa: si hi ha alguna columna amb "statsbomb" o "xg", peta d'entrada
    forbidden = [c for c in df.columns if "statsbomb" in c.lower() or c.lower() == "xg"]
    if forbidden:
        raise ValueError(f"Posible data leakage detectado en columnas de entrada: {forbidden}")

    # 2. Filtre extra de tipus de xut: fora penals i, si exclude_corners=True, fora corners directes
    if "shot_type" in df.columns:
        df = df[df["shot_type"] != "Penalty"].copy()
        if exclude_corners:
            df = df[df["shot_type"] != "Corner"].copy()

    # Ens assegurem q les coordenades estiguin dins del camp i en camp rival (x >= 60)
    df = df[(df["x"] >= 60.0) & (df["x"] <= 120.0) & (df["y"] >= 0.0) & (df["y"] <= 80.0)].copy()

    # Columnes minimes obligatories: si algun d'aquests camps es NaN, esborrem la fila
    critical_cols = [
        "match_id",
        "event_id",
        "x",
        "y",
        "goal",
        "dist_goal",
        "angle_deg",
        "rivals_in_triangle",
        "gk_in_triangle",
    ]
    df = df.dropna(subset=critical_cols).copy()
    df["goal"] = df["goal"].astype(int)
    df["match_id"] = df["match_id"].astype(int)

    # Feature derivada limpia: defensas de campo (rivales en triángulo excluyendo portero)
    # rivals_in_triangle ja compta el porter si hi es, aixi q restem gk_in_triangle i fem clip(lower=0)
    df["outfield_rivals_in_triangle"] = (df["rivals_in_triangle"] - df["gk_in_triangle"]).clip(lower=0)
    df = add_position_group(df)  # afegeix position_group
    return df.reset_index(drop=True)  # reindexa des de 0 per deixar l'index net


def load_or_build_statsbomb_benchmark(
    event_ids: Iterable[str] | None = None,  # llista d'event_id dels xuts q volem consultar (si None, tots)
    cache_path: Path = BENCHMARK_CSV,
    raw_events_dir: Path = DATA_RAW / "events",
    partidos_csv: Path = PARTIDOS_CSV,
) -> pd.Series:
    """Devuelve Serie indexada por `event_id` con `xg_statsbomb` SOLO para benchmark externo."""
    if cache_path.exists():
        bench_df = pd.read_csv(cache_path)  # si ja existeix el CSV cachejat, el llegeix directament
    else:
        # Si no existeix ni el cache ni els json crus, avisa i para
        if not raw_events_dir.exists():
            raise FileNotFoundError(
                f"No existe ni el caché ({cache_path}) ni los eventos raw ({raw_events_dir})."
            )
        # Llegeix els match_id de La Liga i recorre els json d'events per extreure xg_statsbomb per event_id
        match_ids = pd.read_csv(partidos_csv)["match_id"].dropna().astype(int).unique()
        rows: list[dict[str, object]] = []
        for mid in sorted(match_ids):
            fp = raw_events_dir / f"{mid}.json"
            if not fp.exists():
                continue
            with fp.open("r", encoding="utf-8") as f:
                events = json.load(f)
            for ev in events:
                if (ev.get("type") or {}).get("name") != "Shot":
                    continue
                shot = ev.get("shot") or {}
                rows.append(
                    {
                        "event_id": ev.get("id"),
                        "xg_statsbomb": shot.get("statsbomb_xg"),
                    }
                )
        bench_df = pd.DataFrame(rows).dropna(subset=["event_id", "xg_statsbomb"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        bench_df.to_csv(cache_path, index=False)  # desa el cache per no haver de tornar a llegir tots els json

    # Treu possibles duplicats d'event_id i deixa una Serie indexada per event_id
    xg_series = bench_df.drop_duplicates("event_id").set_index("event_id")["xg_statsbomb"].astype(float)
    if event_ids is not None:
        # Mapeja cada event_id sol·licitat al seu xg_statsbomb mantenint l'ordre i l'index
        return pd.Series(list(event_ids)).map(xg_series).set_axis(list(event_ids))
    return xg_series


def get_match_grouped_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Split train/test agrupado estrictamente por `match_id` (0 partidos compartidos)."""
    # GroupShuffleSplit separa per grups (match_id) perq tots els xuts d'un mateix partit
    # vagin o tots a train o tots a test, evitant fuites de context del mateix partit
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df["goal"], groups=df["match_id"]))

    # Comprovacio de seguretat: verifica q no hi hagi cap partit compartit entre train i test
    train_matches = set(df.iloc[train_idx]["match_id"].unique())
    test_matches = set(df.iloc[test_idx]["match_id"].unique())
    overlap = train_matches.intersection(test_matches)
    assert len(overlap) == 0, f"ERROR CRÍTICO: {len(overlap)} partidos compartidos entre train y test."
    return train_idx, test_idx  # retorna els indexos de train i de test


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Calcula Expected Calibration Error (ECE) ponderado por tamaño de bin (bins uniformes)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)  # crea els limits dels n_bins intervals entre 0 i 1
    ece = 0.0
    n = len(y_true_arr)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob_arr >= edges[i]) & (y_prob_arr <= edges[i + 1])  # l'ultim bin inclou l'1.0 exacte
        else:
            mask = (y_prob_arr >= edges[i]) & (y_prob_arr < edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            # Suma |freq_real_gols - prob_predita| dins del bin ponderat pel pes del bin (count / n)
            ece += (count / n) * abs(float(y_true_arr[mask].mean()) - float(y_prob_arr[mask].mean()))
    return float(ece)


def evaluate_probabilistic_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Métricas estándar para xG (discriminación + calibración)."""
    # Retallem les probabilitats a [1e-15, 1 - 1e-15] perq log_loss no dongui infinit amb 0.0 o 1.0
    y_prob_clipped = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    y_true_arr = np.asarray(y_true, dtype=int)
    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_clipped)),  # separa gols de no gols
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_clipped)),  # util amb classes desbalancejades
        "log_loss": float(log_loss(y_true_arr, y_prob_clipped)),  # penalitza probabilitats confiades q fallen
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_clipped)),  # error quadratic mig probabilístic
        "ece_10bins": expected_calibration_error(y_true_arr, y_prob_clipped, n_bins=10),  # error de calibracio
        "pred_mean": float(y_prob_clipped.mean()),  # xG mitja predit
        "actual_mean": float(y_true_arr.mean()),  # taxa real de gols
    }


if __name__ == "__main__":
    # Execucio de comprovacio quan es crida load_data.py directament
    shots = load_clean_shots(exclude_corners=True)
    train_idx, test_idx = get_match_grouped_split(shots)
    bench = load_or_build_statsbomb_benchmark(shots["event_id"])

    print("=== VALIDACIÓN LOAD_DATA ===")
    print(f"Tiros limpios (sin penaltis, x>=60, sin corners): {len(shots):,}")
    print(f"Goles: {shots['goal'].sum():,} ({shots['goal'].mean():.2%})")
    print(f"Partidos únicos: {shots['match_id'].nunique()}")
    print(
        f"Split por match_id -> Train: {len(train_idx):,} tiros "
        f"({shots.iloc[train_idx]['match_id'].nunique()} partidos) | "
        f"Test: {len(test_idx):,} tiros ({shots.iloc[test_idx]['match_id'].nunique()} partidos) | "
        f"Solapamiento: 0"
    )
    print(f"Benchmark statsbomb_xg disponible (solo evaluación): {bench.notna().sum():,}/{len(shots):,}")
    print("\nDistribución por position_group:")
    print(shots.groupby("position_group")["goal"].agg(["count", "sum", "mean"]).to_string())