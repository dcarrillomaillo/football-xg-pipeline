from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

GOAL_CENTER = (120.0, 40.0)
LEFT_POST = (120.0, 36.0)
RIGHT_POST = (120.0, 44.0)


def extract_shots_from_open_data(
    open_data_root: str | Path,
    match_ids: list[int] | set[int] | None = None,
) -> pd.DataFrame:
    """Extrae eventos 'Shot' desde data/events/<match_id>.json de StatsBomb open-data."""
    root = Path(open_data_root)
    events_dir = root / "data" / "events" if (root / "data" / "events").exists() else root / "events"
    if not events_dir.exists():
        raise FileNotFoundError(f"No encuentro la carpeta de eventos en: {events_dir}")

    target_ids = {int(m) for m in match_ids} if match_ids is not None else None
    rows: list[dict] = []

    for fp in sorted(events_dir.glob("*.json")):
        try:
            match_id = int(fp.stem)
        except ValueError:
            continue

        if target_ids is not None and match_id not in target_ids:
            continue

        with fp.open("r", encoding="utf-8") as f:
            events = json.load(f)

        for ev in events:
            if (ev.get("type") or {}).get("name") != "Shot":
                continue

            shot = ev.get("shot") or {}
            loc = ev.get("location") or [None, None]
            player = ev.get("player") or {}
            team = ev.get("team") or {}
            pos = ev.get("position") or {}
            shot_type = (shot.get("type") or {}).get("name")
            outcome = (shot.get("outcome") or {}).get("name")
            body_part = (shot.get("body_part") or {}).get("name")
            technique = (shot.get("technique") or {}).get("name")
            ff = shot.get("freeze_frame")

            rows.append(
                {
                    "match_id": match_id,
                    "event_id": ev.get("id"),
                    "period": ev.get("period"),
                    "minute": ev.get("minute"),
                    "second": ev.get("second"),
                    "player_id": player.get("id"),
                    "player_name": player.get("name"),
                    "team_id": team.get("id"),
                    "team_name": team.get("name"),
                    "position": pos.get("name"),
                    "x": loc[0] if len(loc) > 0 else None,
                    "y": loc[1] if len(loc) > 1 else None,
                    "shot_type": shot_type,
                    "outcome": outcome,
                    "goal": int(outcome == "Goal"),
                    "body_part": body_part,
                    "technique": technique,
                    "xg_statsbomb": shot.get("statsbomb_xg"),
                    "has_freeze_frame": bool(ff),
                    "freeze_frame": json.dumps(ff, ensure_ascii=False) if ff else None,
                }
            )

    return pd.DataFrame(rows)


def clean_shots(df: pd.DataFrame, min_x: float = 60.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excluye penaltis y tiros inválidos/fuera de rango, devolviendo (df_limpio, resumen)."""
    steps: list[dict] = [{"paso": "0_inicial", "filas": len(df)}]

    d = df.copy()
    d["x"] = pd.to_numeric(d["x"], errors="coerce")
    d["y"] = pd.to_numeric(d["y"], errors="coerce")
    d["goal"] = pd.to_numeric(d["goal"], errors="coerce")

    d = d.dropna(subset=["x", "y", "goal"])
    steps.append({"paso": "1_sin_nulos_xy_goal", "filas": len(d)})

    if "shot_type" in d.columns:
        d = d[d["shot_type"].fillna("") != "Penalty"]
    steps.append({"paso": "2_sin_penaltis", "filas": len(d)})

    d = d[(d["x"] >= min_x) & (d["x"] <= 120.0) & (d["y"] >= 0.0) & (d["y"] <= 80.0)]
    steps.append({"paso": f"3_rango_valido_x>={min_x}", "filas": len(d)})

    d["goal"] = d["goal"].astype(int)
    resumen = pd.DataFrame(steps)
    resumen["eliminadas"] = resumen["filas"].shift(1).fillna(resumen["filas"]).astype(int) - resumen["filas"]
    return d.reset_index(drop=True), resumen


def _point_in_triangle(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float = LEFT_POST[0],
    by: float = LEFT_POST[1],
    cx: float = RIGHT_POST[0],
    cy: float = RIGHT_POST[1],
    eps: float = 1e-9,
) -> bool:
    def sign(p1x: float, p1y: float, p2x: float, p2y: float, p3x: float, p3y: float) -> float:
        return (p1x - p3x) * (p2y - p3y) - (p2x - p3x) * (p1y - p3y)

    d1 = sign(px, py, ax, ay, bx, by)
    d2 = sign(px, py, bx, by, cx, cy)
    d3 = sign(px, py, cx, cy, ax, ay)
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def add_geometry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade distancia a portería, ángulo entre palos (120,36)-(120,44) y conteos en triángulo."""
    out = df.copy()
    x = out["x"].to_numpy(dtype=float)
    y = out["y"].to_numpy(dtype=float)

    out["dist_goal"] = np.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)

    v1x, v1y = LEFT_POST[0] - x, LEFT_POST[1] - y
    v2x, v2y = RIGHT_POST[0] - x, RIGHT_POST[1] - y
    dot = v1x * v2x + v1y * v2y
    denom = np.maximum(np.hypot(v1x, v1y) * np.hypot(v2x, v2y), 1e-9)
    cos_a = np.clip(dot / denom, -1.0, 1.0)
    out["angle_rad"] = np.arccos(cos_a)
    out["angle_deg"] = np.degrees(out["angle_rad"])

    rivals_list: list[float] = []
    mates_list: list[float] = []
    gk_list: list[float] = []

    for _, row in out.iterrows():
        ff_raw = row.get("freeze_frame")
        if ff_raw is None or (isinstance(ff_raw, float) and np.isnan(ff_raw)) or ff_raw == "":
            rivals_list.append(np.nan)
            mates_list.append(np.nan)
            gk_list.append(np.nan)
            continue

        players = json.loads(ff_raw) if isinstance(ff_raw, str) else ff_raw
        sx, sy = float(row["x"]), float(row["y"])
        rivals = 0
        mates = 0
        gk_tri = 0

        for item in players:
            loc = item.get("location")
            if not loc or len(loc) < 2:
                continue
            px, py = float(loc[0]), float(loc[1])
            if _point_in_triangle(px, py, sx, sy):
                is_mate = bool(item.get("teammate", False))
                pos_name = (item.get("position") or {}).get("name", "")
                if is_mate:
                    mates += 1
                else:
                    rivals += 1
                    if pos_name == "Goalkeeper":
                        gk_tri = 1

        rivals_list.append(rivals)
        mates_list.append(mates)
        gk_list.append(gk_tri)

    out["rivals_in_triangle"] = rivals_list
    out["teammates_in_triangle"] = mates_list
    out["gk_in_triangle"] = gk_list
    return out


def run_pipeline(
    open_data_root: str | Path,
    laliga_matches_csv: str | Path,
    output_csv: str | Path = "data/processed/shots_laliga_features.csv",
) -> pd.DataFrame:
    matches_df = pd.read_csv(laliga_matches_csv)
    laliga_ids = matches_df["match_id"].dropna().astype(int).unique().tolist()

    raw_shots = extract_shots_from_open_data(open_data_root=open_data_root, match_ids=laliga_ids)
    clean_df, summary_df = clean_shots(raw_shots)
    feat_df = add_geometry_features(clean_df)

    # No usamos xg_statsbomb como input del modelo; lo apartamos si está presente
    model_cols = [c for c in feat_df.columns if c not in {"xg_statsbomb", "freeze_frame"}]
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df[model_cols].to_csv(out_path, index=False)

    print("=== RESUMEN LIMPIEZA TIROS LA LIGA ===")
    print(summary_df.to_string(index=False))
    print(f"\nGuardado en: {out_path} | Filas: {len(feat_df)} | Con freeze_frame: {feat_df['rivals_in_triangle'].notna().sum()}")
    return feat_df


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent
    OPEN_DATA_DIR = ROOT / "data" / "raw_data"
    PARTIDOS_CSV = ROOT / "data" / "processed" / "partidos.csv"
    run_pipeline(open_data_root=OPEN_DATA_DIR, laliga_matches_csv=PARTIDOS_CSV)