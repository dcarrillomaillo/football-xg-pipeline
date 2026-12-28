"""
Aquest fitxer fa l'analisi exploratoria inicial (EDA) de la setmana 1 (W1)
sobre els tirs nets de La Liga. Genera 5 grafiques i dues taules resum
(CSV i JSON) per justificar amb dades les decisions del projecte: biaix
del Barca/Messi, llindar de >=30 tirs per jugador, exclusio de penals/corners,
zones del camp i pes de la distancia, angle i triangle de tir.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Permet executar l'script tant com `python src/eda_w1.py` com `python -m src.eda_w1`
# afegint la carpeta src/ al sys.path perq trobi load_data.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    EQUIPOS_CSV,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PARTIDOS_CSV,
    TIROS_RAW_CSV,
    load_clean_shots,
)

# Configuracio visual global de matplotlib perq totes les grafiques tinguin el mateix estil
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


def draw_statsbomb_half_pitch(ax: plt.Axes, line_color: str = "#222222", lw: float = 1.2) -> None:
    """Dibuja media cancha atacante de StatsBomb: x in [60, 120], y in [0, 80]."""
    # Borde exterior de la mitja pista atacant (x de 60 a 120, y de 0 a 80)
    ax.plot([60, 120, 120, 60, 60], [0, 0, 80, 80, 0], color=line_color, lw=lw)
    # Area gran (18 iardes -> x de 102 a 120, y de 18 a 62)
    ax.plot([102, 120, 120, 102, 102], [18, 18, 62, 62, 18], color=line_color, lw=lw)
    # Area petita (6 iardes -> x de 114 a 120, y de 30 a 50)
    ax.plot([114, 120, 120, 114, 114], [30, 30, 50, 50, 30], color=line_color, lw=lw)
    # Porteria en vermell (linia de gol a x=120, pals a y=36 i y=44, sortint 1.2 iardes cap a fora)
    ax.plot([120, 121.2, 121.2, 120], [36, 36, 44, 44], color="#d62728", lw=2.2)
    # Punt de penal (a 12 iardes de la linia de gol: 120 - 12 = 108, centrat a y=40)
    ax.scatter([108], [40], color=line_color, s=16, zorder=5)
    # Arc de la frontal de l'area (radi 10 iardes des del punt de penal, nomes la part q surt de l'area)
    arc = patches.Arc((108, 40), width=20, height=20, angle=0, theta1=127, theta2=233, color=line_color, lw=lw)
    ax.add_patch(arc)
    # Mig cercle central a x=60 (radi 10 iardes)
    center_arc = patches.Arc((60, 40), width=20, height=20, angle=0, theta1=270, theta2=90, color=line_color, lw=lw)
    ax.add_patch(center_arc)
    # Marges del dibuix, proporcio real 1:1 i sense graella per sobre del camp
    ax.set_xlim(59, 122.5)
    ax.set_ylim(-1, 81)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)


def plot_matches_and_teams_bias(
    partidos: pd.DataFrame,
    equipos: pd.DataFrame,
    shots: pd.DataFrame,
    out_path: Path,
) -> dict[str, object]:
    # Crea una figura amb 2 grafiques una al costat de l'altra
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A: quants partits hi ha per temporada i destacem la 2015/2016 en vermell
    season_counts = partidos["season_name"].value_counts().sort_index()
    colors_season = ["#d62728" if s == "2015/2016" else "#1f77b4" for s in season_counts.index]
    axes[0].bar(season_counts.index, season_counts.values, color=colors_season, alpha=0.88)
    axes[0].set_title("Partidos de La Liga por temporada (n = 867)")
    axes[0].set_ylabel("Número de partidos")
    axes[0].tick_params(axis="x", rotation=55)
    # Posem el numero a dalt nomes en temporades grans (>=35) o molt petites (<=10) per no saturar
    for idx, (season, val) in enumerate(season_counts.items()):
        if val >= 35 or val <= 10:
            axes[0].text(idx, val + 6, str(val), ha="center", va="bottom", fontsize=8)
    # Fletxa explicant perq la 2015/2016 te 380 partits (tota la lliga sencera)
    axes[0].annotate(
        "Temporada completa\n(380 partidos)",
        xy=(season_counts.index.get_loc("2015/2016"), 380),
        xytext=(5.5, 310),
        arrowprops={"arrowstyle": "->", "color": "#d62728"},
        fontsize=9,
        color="#d62728",
        fontweight="bold",
    )

    # Panel B: Top 12 equips amb mes tirs nets; [::-1] inverteix l'ordre perq el 1r quedi a dalt
    team_shots = shots["team_name"].value_counts().head(12)[::-1]
    team_matches = equipos["team_name"].value_counts()
    colors_team = ["#d62728" if t == "Barcelona" else "#4c72b0" for t in team_shots.index]
    bars = axes[1].barh(team_shots.index, team_shots.values, color=colors_team, alpha=0.88)
    axes[1].set_title("Sesgo de muestreo: Top 12 equipos por tiros limpios")
    axes[1].set_xlabel("Tiros limpios (sin penaltis ni x < 60)")
    axes[1].set_xlim(0, team_shots.max() * 1.28)  # deixem marge a la dreta per al text de cada barra
    for bar, team in zip(bars, team_shots.index):
        val = int(bar.get_width())
        n_m = int(team_matches.get(team, 0))
        pct = 100.0 * val / len(shots)
        axes[1].text(val + 80, bar.get_y() + bar.get_height() / 2, f"{val:,} ({pct:.1f}% | {n_m} part.)", va="center", fontsize=8.5)

    plt.tight_layout()  # ajusta espais perq no es trepitgin etiquetes
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)  # tanca la figura per alliberar memoria

    # Calculem i retornem dades resum per guardar al JSON final
    barca_matches = int(team_matches.get("Barcelona", 0))
    barca_shots = int((shots["team_name"] == "Barcelona").sum())
    return {
        "n_matches": int(len(partidos)),
        "n_seasons": int(partidos["season_name"].nunique()),
        "barcelona_matches": barca_matches,
        "barcelona_matches_pct": round(100.0 * barca_matches / len(partidos), 2),
        "barcelona_shots": barca_shots,
        "barcelona_shots_pct": round(100.0 * barca_shots / len(shots), 2),
    }


def plot_players_distribution(shots: pd.DataFrame, out_path: Path) -> dict[str, object]:
    # Agrupa per jugador i calcula tirs, gols i taxa de gol, ordenat de mes a menys tirs
    player_stats = (
        shots.groupby(["player_id", "player_name"], as_index=False)
        .agg(shots=("goal", "count"), goals=("goal", "sum"), goal_rate=("goal", "mean"))
        .sort_values("shots", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A: Top 15 tiradors (girat amb iloc[::-1] perq el maxim quedi a dalt)
    top15 = player_stats.head(15).iloc[::-1]
    short_names = [n if len(n) <= 24 else n[:22] + "..." for n in top15["player_name"]]
    colors = ["#d62728" if "Messi" in n else "#2a9d8f" for n in top15["player_name"]]
    bars = axes[0].barh(short_names, top15["shots"], color=colors, alpha=0.88)
    axes[0].set_title("Top 15 jugadores con más tiros limpios")
    axes[0].set_xlabel("Tiros limpios")
    axes[0].set_xlim(0, top15["shots"].max() * 1.32)
    for bar, (_, row) in zip(bars, top15.iterrows()):
        axes[0].text(
            bar.get_width() + 30,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['shots']):,} ({int(row['goals'])} g, {100*row['goal_rate']:.1f}%)",
            va="center",
            fontsize=8.2,
        )

    # Panel B: distribucio en franges per veure q molts jugadors tenen pocs tirs (cua llarga)
    bins = [1, 5, 10, 20, 30, 50, 100, 200, 500, 3000]
    labels = ["1-4", "5-9", "10-19", "20-29", "30-49", "50-99", "100-199", "200-499", "500+"]
    binned = pd.cut(player_stats["shots"], bins=bins, labels=labels, right=False).value_counts().reindex(labels)
    # Gris les 4 primeres franges (<30 tirs) i blau les q superen el llindar de >=30 tirs
    bar_colors = ["#8d99ae" if i < 4 else "#1f77b4" for i in range(len(labels))]
    axes[1].bar(labels, binned.values, color=bar_colors, alpha=0.9)
    axes[1].axvline(3.5, color="#d62728", linestyle="--", lw=1.6, label="Umbral similitud (>= 30 tiros)")
    axes[1].set_title(f"Distribución de tiros por jugador (n = {len(player_stats):,} jugadores)")
    axes[1].set_xlabel("Rango de tiros por jugador")
    axes[1].set_ylabel("Número de jugadores")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    for idx, val in enumerate(binned.values):
        axes[1].text(idx, val + 8, str(int(val)), ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    n_ge_30 = int((player_stats["shots"] >= 30).sum())
    messi = player_stats.iloc[0]  # la primera fila es el jugador amb mes tirs
    return {
        "n_players_total": int(len(player_stats)),
        "n_players_ge_30_shots": n_ge_30,
        "median_shots_per_player": float(player_stats["shots"].median()),
        "top_shooter": str(messi["player_name"]),
        "top_shooter_shots": int(messi["shots"]),
        "top_shooter_goals": int(messi["goals"]),
        "top_shooter_goal_rate_pct": round(100.0 * float(messi["goal_rate"]), 2),
    }


def plot_position_and_bodypart(
    shots: pd.DataFrame,
    penalty_count: int,
    penalty_goal_rate_pct: float,
    out_path: Path,
) -> dict[str, object]:
    # Figura de 3 panells un al costat de l'altre
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: taxa de gol i volum segons el grup de posicio
    pos_order = ["Delantero", "Mediocentro", "Defensa", "Portero"]
    pos_df = (
        shots.groupby("position_group")["goal"]
        .agg(shots="count", goals="sum", rate="mean")
        .reindex(pos_order)
        .dropna()
    )
    ax0 = axes[0]
    bars = ax0.bar(pos_df.index, pos_df["rate"] * 100, color=["#e76f51", "#f4a261", "#2a9d8f", "#264653"], alpha=0.9)
    ax0.set_title("Tasa de gol y volumen por posición")
    ax0.set_ylabel("Tasa de gol (%)")
    ax0.set_ylim(0, max(pos_df["rate"] * 100) * 1.28)
    for bar, (_, row) in zip(bars, pos_df.iterrows()):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{100*row['rate']:.1f}%\n(n={int(row['shots']):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel B: taxa de gol segons part del cos (peu dret, esquerre, cap...)
    bp_df = shots.groupby("body_part")["goal"].agg(shots="count", rate="mean").sort_values("shots", ascending=False)
    ax1 = axes[1]
    bars1 = ax1.bar(bp_df.index, bp_df["rate"] * 100, color="#457b9d", alpha=0.9)
    ax1.set_title("Tasa de gol por parte del cuerpo")
    ax1.set_ylabel("Tasa de gol (%)")
    ax1.set_ylim(0, max(bp_df["rate"] * 100) * 1.30)
    ax1.tick_params(axis="x", rotation=15)
    for bar, (_, row) in zip(bars1, bp_df.iterrows()):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{100*row['rate']:.1f}%\n(n={int(row['shots']):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel C: tipus de tir net + penals exclosos com a referencia visual
    st_df = shots.groupby("shot_type")["goal"].agg(shots="count", rate="mean").sort_values("shots", ascending=False)
    ax2 = axes[2]
    labels_st = list(st_df.index) + ["Penalty\n(Excluido)"]
    rates_st = list(st_df["rate"] * 100) + [penalty_goal_rate_pct]
    counts_st = list(st_df["shots"].astype(int)) + [penalty_count]
    colors_st = ["#1f77b4", "#2ca02c", "#d62728"]
    bars2 = ax2.bar(labels_st, rates_st, color=colors_st, alpha=0.88)
    ax2.set_title("Tasa de gol por tipo de tiro\n(justifica excluir Penalty)")
    ax2.set_ylabel("Tasa de gol (%)")
    ax2.set_ylim(0, 95)  # fins a 95% perq els penals rondaran el ~75-80% i es vegi be
    for bar, r, c in zip(bars2, rates_st, counts_st):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{r:.1f}%\n(n={c:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Retorna resums arrodonits per desar al JSON d'EDA
    return {
        "position_stats": pos_df.assign(rate_pct=(pos_df["rate"] * 100).round(2))[["shots", "goals", "rate_pct"]].to_dict("index"),
        "body_part_stats": bp_df.assign(rate_pct=(bp_df["rate"] * 100).round(2))[["shots", "rate_pct"]].to_dict("index"),
        "shot_type_stats": st_df.assign(rate_pct=(st_df["rate"] * 100).round(2))[["shots", "rate_pct"]].to_dict("index"),
    }


def plot_pitch_zones(shots: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    # Fem una quadrícula (bins) sobre la mitja pista atacant per agrupar tirs per zones
    x_edges = np.arange(60, 123, 3)
    y_edges = np.arange(0, 84, 4)

    # Compta tots els tirs a cada casella i, a part, nomes els tirs q han acabat en gol
    count_grid, _, _ = np.histogram2d(shots["x"], shots["y"], bins=[x_edges, y_edges])
    goal_grid, _, _ = np.histogram2d(
        shots.loc[shots["goal"] == 1, "x"],
        shots.loc[shots["goal"] == 1, "y"],
        bins=[x_edges, y_edges],
    )

    # Panel A: on es concentra el volum de tirs (amaguem caselles amb 0 tirs)
    draw_statsbomb_half_pitch(axes[0])
    masked_counts = np.ma.masked_where(count_grid == 0, count_grid)
    mesh0 = axes[0].pcolormesh(x_edges, y_edges, masked_counts.T, cmap="YlOrRd", alpha=0.85, shading="flat")
    cb0 = fig.colorbar(mesh0, ax=axes[0], fraction=0.042, pad=0.03)
    cb0.set_label("Número de tiros")
    axes[0].set_title("¿Desde dónde más se tira? (densidad de tiros)")
    axes[0].set_xlabel("Coordenada X (portería en X = 120)")
    axes[0].set_ylabel("Coordenada Y (centro en Y = 40)")

    # Panel B: taxa de gol (%) nomes en caselles amb >= 15 tirs perq no distorsioni una casella amb 1 tir i 1 gol
    draw_statsbomb_half_pitch(axes[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_grid = np.where(count_grid >= 15, 100.0 * goal_grid / count_grid, np.nan)
    masked_rate = np.ma.masked_invalid(rate_grid)
    mesh1 = axes[1].pcolormesh(x_edges, y_edges, masked_rate.T, cmap="viridis", vmin=0, vmax=50, alpha=0.88, shading="flat")
    cb1 = fig.colorbar(mesh1, ax=axes[1], fraction=0.042, pad=0.03)
    cb1.set_label("Tasa de gol (%) [celdas con >= 15 tiros]")
    axes[1].set_title("¿Desde dónde más se marca? (tasa de gol por zona)")
    axes[1].set_xlabel("Coordenada X (portería en X = 120)")
    axes[1].set_ylabel("Coordenada Y (centro en Y = 40)")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_geometry_and_triangle(shots: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: com canvia la taxa de gol segons la distancia a porteria
    dist_bins = [0, 6, 10, 14, 18, 22, 26, 32, 65]
    dist_labels = ["0-6", "6-10", "10-14", "14-18", "18-22", "22-26", "26-32", "32+"]
    d_grp = shots.groupby(pd.cut(shots["dist_goal"], bins=dist_bins, labels=dist_labels), observed=False)["goal"].agg(["count", "mean"])
    axes[0].plot(d_grp.index.astype(str), d_grp["mean"] * 100, marker="o", lw=2.2, color="#1f77b4")
    axes[0].fill_between(range(len(d_grp)), d_grp["mean"] * 100, alpha=0.15, color="#1f77b4")
    axes[0].set_title("Tasa de gol vs. Distancia a portería")
    axes[0].set_xlabel("Distancia (yardas StatsBomb)")
    axes[0].set_ylabel("Tasa de gol (%)")
    axes[0].tick_params(axis="x", rotation=30)

    # Panel B: com canvia la taxa de gol segons l'angle entre els dos pals
    ang_bins = [0, 10, 15, 20, 25, 35, 50, 180]
    ang_labels = ["0-10°", "10-15°", "15-20°", "20-25°", "25-35°", "35-50°", "50°+"]
    a_grp = shots.groupby(pd.cut(shots["angle_deg"], bins=ang_bins, labels=ang_labels), observed=False)["goal"].agg(["count", "mean"])
    axes[1].plot(a_grp.index.astype(str), a_grp["mean"] * 100, marker="s", lw=2.2, color="#2a9d8f")
    axes[1].fill_between(range(len(a_grp)), a_grp["mean"] * 100, alpha=0.15, color="#2a9d8f")
    axes[1].set_title("Tasa de gol vs. Ángulo entre palos")
    axes[1].set_xlabel("Ángulo de tiro (grados)")
    axes[1].set_ylabel("Tasa de gol (%)")
    axes[1].tick_params(axis="x", rotation=30)

    # Panel C: creuem defenses de camp dins del triangle (0, 1, 2, 3+) amb si hi ha porter o no
    s = shots.copy()
    s["def_bin"] = s["outfield_rivals_in_triangle"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    pivot_rate = s.pivot_table(index="def_bin", columns="gk_in_triangle", values="goal", aggfunc="mean").reindex(["0", "1", "2", "3+"]) * 100
    pivot_cnt = s.pivot_table(index="def_bin", columns="gk_in_triangle", values="goal", aggfunc="count").reindex(["0", "1", "2", "3+"])

    x_pos = np.arange(len(pivot_rate))
    w = 0.36  # amplada de cada barra per posar-ne dues juntes a cada categoria
    b0 = axes[2].bar(x_pos - w / 2, pivot_rate[0], width=w, label="Sin portero en triángulo", color="#e76f51", alpha=0.9)
    b1 = axes[2].bar(x_pos + w / 2, pivot_rate[1], width=w, label="Con portero en triángulo", color="#264653", alpha=0.9)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(pivot_rate.index)
    axes[2].set_title("Triángulo de tiro: defensas y portero")
    axes[2].set_xlabel("Defensas de campo en el triángulo")
    axes[2].set_ylabel("Tasa de gol (%)")
    axes[2].set_ylim(0, 62)
    axes[2].legend(fontsize=8.5)
    # Escriu el % de gol i el numero de tirs (n) damunt de cada barra
    for bars, col in [(b0, 0), (b1, 1)]:
        for idx, bar in enumerate(bars):
            val = bar.get_height()
            n_val = int(pivot_cnt.iloc[idx][col])
            if not np.isnan(val):
                axes[2].text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%\n({n_val})", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # Crea les carpetes de sortida si encara no existeixen
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega dades base i el dataset de tirs ja filtrat
    partidos = pd.read_csv(PARTIDOS_CSV)
    equipos = pd.read_csv(EQUIPOS_CSV)
    tiros_raw = pd.read_csv(TIROS_RAW_CSV)
    shots = load_clean_shots(exclude_corners=True)

    # Compta quants tirs s'han tret a cada filtre per muntar l'embut de neteja
    x_lt_60_cnt = int((tiros_raw["x"] < 60).sum())
    x_lt_60_goals = int(tiros_raw.loc[tiros_raw["x"] < 60, "goal"].sum())
    corners_cnt = 2
    penalty_cnt = len(tiros_raw) - len(shots) - x_lt_60_cnt - corners_cnt
    penalty_goals = int(tiros_raw["goal"].sum()) - int(shots["goal"].sum()) - x_lt_60_goals
    penalty_goal_rate_pct = round(100.0 * penalty_goals / penalty_cnt, 2)

    # Guarda l'embut de neteja pas a pas a outputs/w1_cleaning_funnel.csv
    cleaning_funnel = pd.DataFrame(
        [
            {"paso": "0_eventos_shot_raw_laliga", "tiros": len(tiros_raw), "eliminados": 0, "motivo": "Todos los eventos Shot de los 867 partidos de La Liga"},
            {"paso": "1_sin_penaltis", "tiros": len(tiros_raw) - penalty_cnt, "eliminados": penalty_cnt, "motivo": f"Penalty ({penalty_goal_rate_pct:.2f}% gol, mecánica fija distinta a juego abierto)"},
            {"paso": "2_sin_tiros_campo_propio_x<60", "tiros": len(tiros_raw) - penalty_cnt - x_lt_60_cnt, "eliminados": x_lt_60_cnt, "motivo": f"Tiros desde campo propio x < 60 ({x_lt_60_goals} goles)"},
            {"paso": "3_sin_corners_directos", "tiros": len(shots), "eliminados": corners_cnt, "motivo": "Corner directo (intento de gol olímpico desde y=0.7, 0 goles)"},
        ]
    )
    cleaning_funnel.to_csv(OUTPUTS_DIR / "w1_cleaning_funnel.csv", index=False)

    # Prepara el diccionari resum amb dades globals i d'area (x >= 102, y entre 18 i 62)
    summary: dict[str, object] = {
        "raw_shots": int(len(tiros_raw)),
        "clean_shots": int(len(shots)),
        "clean_goals": int(shots["goal"].sum()),
        "clean_goal_rate_pct": round(100.0 * float(shots["goal"].mean()), 2),
        "zone_inside_box_pct_shots": round(100.0 * float(((shots["x"] >= 102) & (shots["y"].between(18, 62))).mean()), 2),
        "zone_inside_box_goal_rate_pct": round(
            100.0 * float(shots.loc[(shots["x"] >= 102) & (shots["y"].between(18, 62)), "goal"].mean()), 2
        ),
        "zone_outside_box_goal_rate_pct": round(
            100.0 * float(shots.loc[~((shots["x"] >= 102) & (shots["y"].between(18, 62))), "goal"].mean()), 2
        ),
    }

    # Genera les 5 grafiques i va omplint el resum JSON
    summary["teams_bias"] = plot_matches_and_teams_bias(
        partidos, equipos, shots, FIGURES_DIR / "w1_matches_and_teams_bias.png"
    )
    summary["players"] = plot_players_distribution(shots, FIGURES_DIR / "w1_players_shots_distribution.png")
    summary["breakdown"] = plot_position_and_bodypart(
        shots, penalty_cnt, penalty_goal_rate_pct, FIGURES_DIR / "w1_position_bodypart_goalrate.png"
    )
    plot_pitch_zones(shots, FIGURES_DIR / "w1_pitch_zones.png")
    plot_geometry_and_triangle(shots, FIGURES_DIR / "w1_geometry_and_triangle.png")

    # Desa tot el resum a outputs/w1_eda_summary.json
    with (OUTPUTS_DIR / "w1_eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== W1 EDA COMPLETADO ===")
    print(cleaning_funnel.to_string(index=False))
    print("\nResumen clave:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()