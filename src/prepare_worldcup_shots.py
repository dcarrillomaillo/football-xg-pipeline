"""Extreu i prepara els tirs nets del Mundial masculi 2018 i 2022 (StatsBomb competition_id=43).

Genera tres fitxers independents a data/processed/ seguint el mateix esquema
i les mateixes garanties anti-leakage que a La Liga (incloent les 19 variables de W3):
  - shots_worldcup_features.csv
  - shots_worldcup_ff_features.csv
  - statsbomb_xg_worldcup_benchmark.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import DATA_PROCESSED, DATA_RAW  # noqa: E402
from prepare_laliga_shots import (  # noqa: E402
    add_geometry_features,
    clean_shots,
    extract_shots_from_open_data,
)
from preper360 import process_shot  # noqa: E402

WORLDCUP_SEASONS = [3, 106]  # 3 = Mundial 2018, 106 = Mundial 2022


def collect_worldcup_match_ids(raw_dir: Path = DATA_RAW, seasons: list[int] = WORLDCUP_SEASONS) -> list[int]:
    """Llegeix els match_id oficials del Mundial masculi 2018 i 2022."""
    match_ids: list[int] = []
    for sid in seasons:
        fp = raw_dir / "matches" / "43" / f"{sid}.json"
        if not fp.exists():
            raise FileNotFoundError(f"No trobo el fitxer de partits del Mundial: {fp}")
        with fp.open("r", encoding="utf-8") as f:
            matches = json.load(f)
        for m in matches:
            match_ids.append(int(m["match_id"]))
    return sorted(set(match_ids))


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    match_ids = collect_worldcup_match_ids()

    raw_shots = extract_shots_from_open_data(open_data_root=DATA_RAW, match_ids=match_ids)
    clean_df, summary_df = clean_shots(raw_shots)

    # Comprovacio extra: cap tanda de penals (period == 5) queda al dataset
    assert not (clean_df["period"] == 5).any(), "Han quedat tirs de tanda de penals (period=5)."

    feat_df = add_geometry_features(clean_df)

    # Separem el benchmark extern d'StatsBomb abans de guardar les features
    bench_df = feat_df[["match_id", "event_id", "xg_statsbomb"]].dropna(subset=["event_id", "xg_statsbomb"]).copy()
    bench_df.to_csv(DATA_PROCESSED / "statsbomb_xg_worldcup_benchmark.csv", index=False)

    model_cols = [c for c in feat_df.columns if c not in {"xg_statsbomb", "freeze_frame"}]
    feat_df[model_cols].to_csv(DATA_PROCESSED / "shots_worldcup_features.csv", index=False)

    # Variables de posicio del porter i rival proper des del freeze_frame (mateix process_shot de W3)
    ff_rows: list[dict[str, object]] = []
    for row in feat_df.itertuples(index=False):
        if not row.freeze_frame:
            continue
        ff = json.loads(row.freeze_frame)
        feats, _ = process_shot(ff, float(row.x), float(row.y))
        ff_rows.append({"match_id": int(row.match_id), "event_id": row.event_id, **feats})

    ff_df = pd.DataFrame(ff_rows)
    ff_df.to_csv(DATA_PROCESSED / "shots_worldcup_ff_features.csv", index=False)

    n_valid = len(feat_df[feat_df["shot_type"] != "Corner"])
    print("=== EXTRACCIO MUNDIAL 2018 + 2022 COMPLETADA ===")
    print(f"Partits carregats: {len(match_ids)} | Tirs sense corners: {n_valid:,}")
    print(summary_df.to_string(index=False))
    print(f"Amb freeze_frame: {len(ff_df):,}/{len(feat_df):,} | Porter visible: {ff_df['gk_visible'].mean():.1%}")


if __name__ == "__main__":
    main()
