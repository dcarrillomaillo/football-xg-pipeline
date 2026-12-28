"""Features de posición (portero, rival cercano y ángulo libre) desde shot.freeze_frame de events.

Salidas (data/processed/):
  - shots_ff_features.csv : 1 fila por tiro
  - shots_ff_long.csv     : solo si se ejecuta con --save-long
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import DATA_PROCESSED, DATA_RAW, SHOTS_FEATURES_CSV  # noqa: E402

EVENTS_DIR = DATA_RAW / "events"
GOAL_X, POST_L, POST_R = 120.0, 36.0, 44.0


def free_angle(sx, sy, blockers, r):
    """Grados de portería no tapados por círculos de radio r (unión de sombras angulares)."""
    a1 = np.arctan2(POST_L - sy, GOAL_X - sx)
    a2 = np.arctan2(POST_R - sy, GOAL_X - sx)
    lo, hi = min(a1, a2), max(a1, a2)
    ivs = []
    for bx, by in blockers:
        d = np.hypot(bx - sx, by - sy)
        if d < 0.5 or bx < sx:
            continue
        a, da = np.arctan2(by - sy, bx - sx), np.arcsin(min(r / d, 1.0))
        l, h = max(lo, a - da), min(hi, a + da)
        if l < h:
            ivs.append((l, h))
    blocked, cl, ch = 0.0, None, None
    for l, h in sorted(ivs):
        if ch is None or l > ch:
            if ch is not None:
                blocked += ch - cl
            cl, ch = l, h
        else:
            ch = max(ch, h)
    if ch is not None:
        blocked += ch - cl
    return float(np.degrees(hi - lo - blocked))


def process_shot(ff: list[dict], sx: float, sy: float):
    players = []
    for p in ff:
        pos = (p.get("position") or {}).get("name", "")
        players.append({
            "teammate": bool(p["teammate"]),
            "keeper": pos == "Goalkeeper",
            "position": pos,
            "px": p["location"][0], "py": p["location"][1],
        })
    opp = [p for p in players if not p["teammate"] and not p["keeper"]]
    mates = [p for p in players if p["teammate"]]
    gk = next((p for p in players if p["keeper"] and not p["teammate"]), None)

    tri = MPath([(sx, sy), (GOAL_X, POST_L), (GOAL_X, POST_R)])
    in_tri = lambda p: tri.contains_point((p["px"], p["py"]))
    dist = lambda p: float(np.hypot(p["px"] - sx, p["py"] - sy))
    opp_xy = [(p["px"], p["py"]) for p in opp]

    r = {
        "n_players_visible": len(players),
        "opp_ahead": sum(p["px"] > sx for p in opp),
        "mates_ahead": sum(p["px"] > sx for p in mates),
        "opp_in_tri": sum(in_tri(p) for p in opp),
        "mates_in_tri": sum(in_tri(p) for p in mates),
        "opp_within_2m": sum(dist(p) <= 2 for p in opp),
        "opp_within_5m": sum(dist(p) <= 5 for p in opp),
        "nearest_opp_dist": min((dist(p) for p in opp), default=np.nan),
        "nearest_mate_dist": min((dist(p) for p in mates), default=np.nan),
        "free_angle_opp": free_angle(sx, sy, opp_xy, 0.4),
        "gk_visible": int(gk is not None),
    }

    if opp:
        nr = min(opp, key=dist)
        v = np.array([GOAL_X - sx, 40.0 - sy])
        w = np.array([nr["px"] - sx, nr["py"] - sy])
        t = float(np.clip(w @ v / (v @ v), 0, 1))
        r.update(
            nr_dx=float(w[0]),                                   # >0: está delante del tirador
            nr_off_line=float(np.linalg.norm(w - t * v)),        # desviación de la línea tiro→portería
            nr_angle=float(abs(np.degrees(np.arctan2(v[0] * w[1] - v[1] * w[0], v @ w)))),  # 0° = justo en la línea
            nr_in_tri=int(in_tri(nr)),                           # dentro del triángulo de tiro
        )

    if gk is not None:
        g = np.array([gk["px"] - sx, gk["py"] - sy])
        v = np.array([GOAL_X - sx, 40.0 - sy])
        t = float(np.clip(g @ v / (v @ v), 0, 1))
        r.update(
            gk_x=gk["px"], gk_y=gk["py"],
            gk_dist=float(np.hypot(*g)),
            gk_off_line=float(np.linalg.norm(g - t * v)),
            gk_depth=GOAL_X - gk["px"],
            gk_lateral=gk["py"] - 40.0,
            free_angle_gk=free_angle(sx, sy, [(gk["px"], gk["py"])], 0.6),
            free_angle_all=free_angle(sx, sy, opp_xy + [(gk["px"], gk["py"])], 0.4),
        )
    return r, players


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrae variables del portero y rival cercano desde freeze_frame.")
    parser.add_argument(
        "--save-long",
        action="store_true",
        help="Guarda tambien shots_ff_long.csv con 1 fila por jugador.",
    )
    args = parser.parse_args()

    shots = pd.read_csv(SHOTS_FEATURES_CSV, usecols=["match_id", "event_id", "x", "y"])
    feat_rows, long_rows = [], []
    n_file_missing = n_no_ff = 0

    for mid, grp in shots.groupby("match_id"):
        fp = EVENTS_DIR / f"{int(mid)}.json"
        if not fp.exists():
            n_file_missing += 1
            continue
        with fp.open(encoding="utf-8") as f:
            by_id = {e["id"]: e for e in json.load(f) if (e.get("type") or {}).get("name") == "Shot"}
        for row in grp.itertuples(index=False):
            ev = by_id.get(row.event_id)
            ff = ((ev or {}).get("shot") or {}).get("freeze_frame")
            if not ff:
                n_no_ff += 1
                continue
            feats, players = process_shot(ff, row.x, row.y)
            feat_rows.append({"match_id": mid, "event_id": row.event_id, **feats})
            if args.save_long:
                for p in players:
                    long_rows.append({
                        "match_id": mid, "event_id": row.event_id, **p,
                        "dist_to_shooter": float(np.hypot(p["px"] - row.x, p["py"] - row.y)),
                        "ahead_of_shooter": int(p["px"] > row.x),
                    })

    if not feat_rows:
        raise SystemExit(f"0 tiros con freeze_frame. Revisa EVENTS_DIR = {EVENTS_DIR} (existe: {EVENTS_DIR.exists()})")

    feat = pd.DataFrame(feat_rows)
    feat.to_csv(DATA_PROCESSED / "shots_ff_features.csv", index=False)
    if args.save_long:
        pd.DataFrame(long_rows).to_csv(DATA_PROCESSED / "shots_ff_long.csv", index=False)

    n = len(shots)
    print("=== RESUMEN FREEZE FRAME ===")
    print(f"Tiros totales: {n:,} | con freeze frame: {len(feat):,} ({len(feat)/n:.1%})")
    print(f"Partidos sin JSON de events: {n_file_missing} | tiros sin freeze_frame: {n_no_ff:,}")
    print(f"Con portero visible: {feat['gk_visible'].mean():.1%}")
    print(f"Media jugadores por frame: {feat['n_players_visible'].mean():.1f}")


if __name__ == "__main__":
    main()