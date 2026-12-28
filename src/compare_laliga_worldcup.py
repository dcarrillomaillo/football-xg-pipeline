"""Comparativa controlada La Liga vs. Mundial 2018+2022 sobre les 19 variables de W3.

Avalua tres regims d'entrenament (sempre split agrupat per match_id i SimpleImputer dins Pipeline):
  1. Nomes La Liga Train -> avaluat a La Liga Test, Mundial Test i Mundial complet (128 partits)
  2. La Liga Train + Mundial Train -> avaluat a La Liga Test i Mundial Test
  3. Nomes Mundial Train -> avaluat a Mundial Test i La Liga Test
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    DATA_PROCESSED,
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    evaluate_probabilistic_predictions,
    get_match_grouped_split,
    load_clean_shots,
    load_or_build_statsbomb_benchmark,
)
from train_w3 import ALL_FEATURES, CAT_CONTEXT, NUM_BASE, NUM_FULL, NUM_GK, NUM_NR, make_preprocessor  # noqa: E402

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


def _load_competition_w3(shots_csv: Path, ff_csv: Path) -> pd.DataFrame:
    df = load_clean_shots(csv_path=shots_csv, exclude_corners=True)
    ff = pd.read_csv(ff_csv, usecols=["event_id"] + NUM_GK + NUM_NR).drop_duplicates("event_id")
    return df.merge(ff, on="event_id", how="left")


def _split_worldcup_by_match(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(splitter.split(df, df["goal"], groups=df["match_id"]))
    tr_matches = set(df.iloc[tr_idx]["match_id"].unique())
    te_matches = set(df.iloc[te_idx]["match_id"].unique())
    overlap = tr_matches.intersection(te_matches)
    assert len(overlap) == 0, f"Solapament al Mundial: {len(overlap)} partits compartits."
    return tr_idx, te_idx


def _build_models() -> list[tuple[str, list[str], object]]:
    return [
        (
            "Baseline W1",
            NUM_BASE,
            lambda: Pipeline(
                [
                    ("prep", make_preprocessor(NUM_BASE, [], scale_num=True)),
                    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "LogReg L2 (W3)",
            ALL_FEATURES,
            lambda: Pipeline(
                [
                    ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=True)),
                    ("clf", LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Random Forest (W3)",
            ALL_FEATURES,
            lambda: Pipeline(
                [
                    ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=250,
                            max_depth=10,
                            min_samples_leaf=10,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "HistGradientBoosting (W3)",
            ALL_FEATURES,
            lambda: Pipeline(
                [
                    ("prep", make_preprocessor(NUM_FULL, CAT_CONTEXT, scale_num=False, dense=True)),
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
            ),
        ),
    ]


def plot_laliga_vs_worldcup(res_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panell A: Log-Loss a La Liga Test vs Mundial Test segons regim d'entrenament
    models_order = ["Baseline W1", "LogReg L2 (W3)", "Random Forest (W3)", "HistGradientBoosting (W3)", "Benchmark: statsbomb_xg"]
    regimes = [
        ("Nomes La Liga Train", "La Liga Test", "Train: La Liga -> Eval: La Liga Test", "#1f77b4"),
        ("Nomes La Liga Train", "Mundial Test", "Train: La Liga -> Eval: Mundial Test", "#2a9d8f"),
        ("La Liga + Mundial Train", "Mundial Test", "Train: La Liga+Mundial -> Eval: Mundial Test", "#e76f51"),
        ("Nomes Mundial Train", "Mundial Test", "Train: Mundial -> Eval: Mundial Test", "#9467bd"),
    ]

    x = np.arange(len(models_order))
    width = 0.20

    for i, (reg, eval_set, label, color) in enumerate(regimes):
        vals = []
        for m in models_order:
            if m == "Benchmark: statsbomb_xg":
                sub = res_df[(res_df["model"] == m) & (res_df["eval_set"] == eval_set)]
            else:
                sub = res_df[(res_df["model"] == m) & (res_df["train_regime"] == reg) & (res_df["eval_set"] == eval_set)]
            vals.append(float(sub["log_loss"].iloc[0]) if not sub.empty else np.nan)
        bars = axes[0].bar(x + (i - 1.5) * width, vals, width=width, color=color, alpha=0.88, label=label)
        for bar, val in zip(bars, vals):
            if np.isnan(val):
                continue
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.0025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Baseline\nW1", "LogReg L2\n(W3 19v)", "Random\nForest", "HGB\n(W3 19v)", "StatsBomb\nxG"], fontsize=9)
    axes[0].set_ylabel("Log-Loss (menor es millor)")
    axes[0].set_ylim(0.24, float(res_df["log_loss"].max()) * 1.13)
    axes[0].set_title("Generalització entre competicions: Log-Loss a Test")
    axes[0].legend(fontsize=8.0, loc="upper right")

    # Panell B: xG mitja predit vs taxa real de gol a La Liga Test vs Mundial Test
    cal_models = ["LogReg L2 (W3)", "HistGradientBoosting (W3)", "Benchmark: statsbomb_xg"]
    eval_pairs = [
        ("Nomes La Liga Train", "La Liga Test", "La Liga Test\n(ent. La Liga)"),
        ("Nomes La Liga Train", "Mundial Test", "Mundial Test\n(ent. La Liga)"),
        ("La Liga + Mundial Train", "Mundial Test", "Mundial Test\n(ent. Mixt)"),
        ("Nomes Mundial Train", "Mundial Test", "Mundial Test\n(ent. Mundial)"),
    ]
    x2 = np.arange(len(eval_pairs))
    w2 = 0.21
    m_colors = ["#1f77b4", "#2a9d8f", "#222222"]
    for idx, (m, col) in enumerate(zip(cal_models, m_colors)):
        preds = []
        for reg, ev_set, _ in eval_pairs:
            if m == "Benchmark: statsbomb_xg":
                sub = res_df[(res_df["model"] == m) & (res_df["eval_set"] == ev_set)]
            else:
                sub = res_df[(res_df["model"] == m) & (res_df["train_regime"] == reg) & (res_df["eval_set"] == ev_set)]
            preds.append(float(sub["pred_mean"].iloc[0]) * 100.0)
        axes[1].bar(x2 + (idx - 1) * w2, preds, width=w2, color=col, alpha=0.88, label=m)

    for idx, (reg, ev_set, _) in enumerate(eval_pairs):
        actual = float(res_df[res_df["eval_set"] == ev_set]["actual_mean"].iloc[0]) * 100.0
        sub_ev = res_df[(res_df["eval_set"] == ev_set) & ((res_df["train_regime"] == reg) | (res_df["model"] == "Benchmark: statsbomb_xg"))]
        top_y = max(actual, float(sub_ev["pred_mean"].max()) * 100.0)
        axes[1].hlines(actual, idx - 0.36, idx + 0.36, colors="#d62728", linestyles="--", lw=2.0, label="Taxa real de gol (%)" if idx == 0 else None)
        axes[1].text(idx, top_y + 0.35, f"Real: {actual:.2f}%", ha="center", va="bottom", color="#d62728", fontsize=8.0, fontweight="bold")

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([p[2] for p in eval_pairs], fontsize=8.5)
    axes[1].set_ylabel("Probabilitat mitjana / Taxa de gol (%)")
    axes[1].set_ylim(0, 14.5)
    axes[1].set_title("Calibració global: xG predit vs. taxa real (biaix Barça vs. Mundial)")
    axes[1].legend(fontsize=8.0, loc="lower right")

    fig.suptitle("Validació externa La Liga vs. Mundial 2018+2022 (mateixes 19 variables W3)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    laliga = _load_competition_w3(DATA_PROCESSED / "shots_laliga_features.csv", DATA_PROCESSED / "shots_ff_features.csv")
    ll_tr_idx, ll_te_idx = get_match_grouped_split(laliga)
    ll_train = laliga.iloc[ll_tr_idx].reset_index(drop=True)
    ll_test = laliga.iloc[ll_te_idx].reset_index(drop=True)
    ll_sb_test = load_or_build_statsbomb_benchmark(ll_test["event_id"]).to_numpy(dtype=float)

    wc = _load_competition_w3(DATA_PROCESSED / "shots_worldcup_features.csv", DATA_PROCESSED / "shots_worldcup_ff_features.csv")
    wc_tr_idx, wc_te_idx = _split_worldcup_by_match(wc)
    wc_train = wc.iloc[wc_tr_idx].reset_index(drop=True)
    wc_test = wc.iloc[wc_te_idx].reset_index(drop=True)

    wc_bench_map = (
        pd.read_csv(DATA_PROCESSED / "statsbomb_xg_worldcup_benchmark.csv")
        .drop_duplicates("event_id")
        .set_index("event_id")["xg_statsbomb"]
        .astype(float)
    )
    wc_sb_test = pd.Series(list(wc_test["event_id"])).map(wc_bench_map).to_numpy(dtype=float)
    wc_sb_all = pd.Series(list(wc["event_id"])).map(wc_bench_map).to_numpy(dtype=float)
    assert not np.isnan(wc_sb_all).any(), "Falten valors de statsbomb_xg al Mundial."

    mixed_train = pd.concat([ll_train, wc_train], ignore_index=True)

    regimes: list[tuple[str, pd.DataFrame, list[tuple[str, pd.DataFrame]]]] = [
        ("Nomes La Liga Train", ll_train, [("La Liga Test", ll_test), ("Mundial Test", wc_test), ("Mundial complet (128 partits)", wc)]),
        ("La Liga + Mundial Train", mixed_train, [("La Liga Test", ll_test), ("Mundial Test", wc_test)]),
        ("Nomes Mundial Train", wc_train, [("Mundial Test", wc_test), ("La Liga Test", ll_test)]),
    ]

    rows: list[dict[str, object]] = []
    for reg_name, tr_df, eval_targets in regimes:
        y_tr = tr_df["goal"].to_numpy()
        for model_name, cols, make_fn in _build_models():
            est = make_fn().fit(tr_df[cols], y_tr)
            for eval_name, ev_df in eval_targets:
                p_ev = est.predict_proba(ev_df[cols])[:, 1]
                m = evaluate_probabilistic_predictions(ev_df["goal"].to_numpy(), p_ev)
                rows.append(
                    {
                        "train_regime": reg_name,
                        "eval_set": eval_name,
                        "model": model_name,
                        "n_train": len(tr_df),
                        "n_eval": len(ev_df),
                        "n_eval_matches": int(ev_df["match_id"].nunique()),
                        **{k: round(v, 5) for k, v in m.items()},
                    }
                )

    for eval_name, ev_df, sb_probs in [
        ("La Liga Test", ll_test, ll_sb_test),
        ("Mundial Test", wc_test, wc_sb_test),
        ("Mundial complet (128 partits)", wc, wc_sb_all),
    ]:
        m_sb = evaluate_probabilistic_predictions(ev_df["goal"].to_numpy(), sb_probs)
        rows.append(
            {
                "train_regime": "Referencia externa StatsBomb",
                "eval_set": eval_name,
                "model": "Benchmark: statsbomb_xg",
                "n_train": 0,
                "n_eval": len(ev_df),
                "n_eval_matches": int(ev_df["match_id"].nunique()),
                **{k: round(v, 5) for k, v in m_sb.items()},
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUTPUTS_DIR / "w3_laliga_vs_worldcup.csv", index=False)
    plot_laliga_vs_worldcup(res_df, FIGURES_DIR / "w3_laliga_vs_worldcup_logloss.png")

    print("=== COMPARATIVA LA LIGA VS MUNDIAL (2018 + 2022, 19 VARS) ===")
    print(f"La Liga -> Train: {len(ll_train):,} ({ll_train['match_id'].nunique()} partits) | Test: {len(ll_test):,} ({ll_test['match_id'].nunique()} partits)")
    print(f"Mundial -> Train: {len(wc_train):,} ({wc_train['match_id'].nunique()} partits) | Test: {len(wc_test):,} ({wc_test['match_id'].nunique()} partits) | Total: {len(wc):,}")
    cols_show = ["train_regime", "eval_set", "model", "roc_auc", "log_loss", "brier_score", "ece_10bins", "pred_mean", "actual_mean"]
    print(res_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
