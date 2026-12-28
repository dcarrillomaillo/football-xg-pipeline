"""
Aquest fitxer fa la versio refinada de similitud i agrupacio de jugadors
per estil de tir (W2). Filtra jugadors amb >= 30 tirs, treu el volum total
de tirs (shots) per evitar el biaix de temporades del Barca/Messi, afegeix
el rol principal de cada jugador i busca els jugadors mes semblants tant a
nivell global com dins de la mateixa posicio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import (  # noqa: E402
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    load_clean_shots,
)

# Variables d'estil pur (sense volum acumulat de tirs) per comparar com tira cada jugador
STYLE_FEATURES = [
    "mean_dist",
    "mean_angle",
    "pct_inside_box",
    "mean_outfield_rivals",
    "gk_tri_rate",
    "head_share",
    "free_kick_share",
    "goal_rate",
]

# Etiquetes curtes per posar als eixos de la grafica de centroides
FEATURE_LABELS = {
    "mean_dist": "Distancia media",
    "mean_angle": "Ángulo medio",
    "pct_inside_box": "% dentro área",
    "mean_outfield_rivals": "Defensas triángulo",
    "gk_tri_rate": "% GK en triángulo",
    "head_share": "% cabeza",
    "free_kick_share": "% falta directa",
    "goal_rate": "Tasa de gol",
}

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def build_refined_player_profiles(df_shots: pd.DataFrame, min_shots: int = 30) -> pd.DataFrame:
    d = df_shots.copy()
    d["is_head"] = (d["body_part"] == "Head").astype(float)
    d["is_fk"] = (d["shot_type"] == "Free Kick").astype(float)
    # Dins de l'area gran d'StatsBomb: x >= 102 i y entre 18 i 62
    d["inside_box"] = ((d["x"] >= 102.0) & (d["y"].between(18.0, 62.0))).astype(float)

    # Troba la posicio mes habitual (moda) de cada jugador
    primary_role = (
        d.groupby(["player_id", "position_group"])
        .size()
        .reset_index(name="n")
        .sort_values(["player_id", "n"], ascending=[True, False])
        .drop_duplicates("player_id")
        .set_index("player_id")["position_group"]
    )

    # Troba l'equip on ha fet mes tirs cada jugador
    primary_team = (
        d.groupby(["player_id", "team_name"])
        .size()
        .reset_index(name="n")
        .sort_values(["player_id", "n"], ascending=[True, False])
        .drop_duplicates("player_id")
        .set_index("player_id")["team_name"]
    )

    # Agrega per jugador i filtra els q tinguin com a minim min_shots (30) tirs nets
    agg = d.groupby(["player_id", "player_name"], as_index=False).agg(
        shots=("goal", "count"),
        goals=("goal", "sum"),
        goal_rate=("goal", "mean"),
        mean_dist=("dist_goal", "mean"),
        mean_angle=("angle_deg", "mean"),
        pct_inside_box=("inside_box", "mean"),
        mean_outfield_rivals=("outfield_rivals_in_triangle", "mean"),
        gk_tri_rate=("gk_in_triangle", "mean"),
        head_share=("is_head", "mean"),
        free_kick_share=("is_fk", "mean"),
    )
    agg["position_group"] = agg["player_id"].map(primary_role)
    agg["primary_team"] = agg["player_id"].map(primary_team)
    return agg[agg["shots"] >= min_shots].copy().reset_index(drop=True)


def find_similar_players(
    player_query: str,
    profiles_df: pd.DataFrame,
    X_scaled: np.ndarray,
    n: int = 5,
    same_position: bool = False,
) -> pd.DataFrame:
    # Busca el jugador q coincideixi amb player_query (si n'hi ha varis, agafa el q te mes tirs)
    mask = profiles_df["player_name"].str.contains(player_query, case=False, na=False)
    matches = profiles_df[mask].sort_values("shots", ascending=False)
    if matches.empty:
        raise ValueError(f"No se encontró ningún jugador con '{player_query}'.")

    idx = int(matches.index[0])
    target = profiles_df.loc[idx]
    dists = pairwise_distances(X_scaled, X_scaled[idx : idx + 1], metric="euclidean").ravel()

    cand = profiles_df.copy()
    cand["euclidean_dist"] = dists
    cand["similarity_score"] = 1.0 / (1.0 + dists)  # passa distancia a un score entre 0 i 1 (1 = identic)
    cand = cand[cand.index != idx]  # treu el mateix jugador
    # Si same_position=True, filtra nomes companys del mateix rol (p.ex. Delantero amb Delantero)
    if same_position:
        cand = cand[cand["position_group"] == target["position_group"]]

    out = cand.sort_values("euclidean_dist", ascending=True).head(n).copy()
    out.insert(0, "query_player", target["player_name"])
    out.insert(1, "query_role", target["position_group"])
    out.insert(2, "scope", "Misma posición" if same_position else "Global")
    cols = [
        "query_player",
        "query_role",
        "scope",
        "player_name",
        "primary_team",
        "position_group",
        "shots",
        "goal_rate",
        "mean_dist",
        "pct_inside_box",
        "head_share",
        "free_kick_share",
        "cluster",
        "euclidean_dist",
        "similarity_score",
    ]
    return out[cols].reset_index(drop=True)


def label_clusters(centroids_z: pd.DataFrame) -> dict[int, str]:
    # Posa un nom descriptiu a cada cluster segons quines variables destaquen en el seu centroide (z-score)
    labels: dict[int, str] = {}
    used: set[str] = set()
    for cid, row in centroids_z.iterrows():
        if row["head_share"] > 0.9:
            name = "Rematadores aéreos / área"
        elif row["free_kick_share"] > 0.8:
            name = "Especialistas balón parado / media distancia"
        elif row["mean_dist"] > 0.5 and row["pct_inside_box"] < -0.5:
            name = "Tiradores exteriores / mediocentros"
        elif row["pct_inside_box"] > 0.3 and row["goal_rate"] > 0.3:
            name = "Finalizadores de área (alto xG)"
        else:
            name = "Atacantes mixtos / polivalentes"
        if name in used:
            name = f"{name} ({cid})"
        used.add(name)
        labels[int(cid)] = name
    return labels


def plot_refined_similarity(
    profiles_df: pd.DataFrame,
    pca: PCA,
    centroids_z: pd.DataFrame,
    cluster_names: dict[int, str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: dibuixa cada jugador al pla PCA; el color es el cluster i la forma es la posicio
    palette = ["#1f77b4", "#e76f51", "#2a9d8f", "#9467bd", "#f4a261"]
    role_markers = {"Delantero": "o", "Mediocentro": "s", "Defensa": "^", "Portero": "D"}

    for cid in sorted(profiles_df["cluster"].unique()):
        sub_c = profiles_df[profiles_df["cluster"] == cid]
        color = palette[cid % len(palette)]
        for role, marker in role_markers.items():
            sub_cr = sub_c[sub_c["position_group"] == role]
            if sub_cr.empty:
                continue
            axes[0].scatter(
                sub_cr["pc1"],
                sub_cr["pc2"],
                c=color,
                marker=marker,
                s=55,
                alpha=0.82,
                edgecolors="white",
                linewidth=0.5,
            )
        # Punt buit nomes per afegir una entrada neta del cluster a la llegenda
        axes[0].scatter(
            [],
            [],
            c=color,
            s=65,
            label=f"C{cid}: {cluster_names[cid]} (n={len(sub_c)})",
        )

    # Etiqueta jugadors coneguts per ubicar-los visualment al mapa d'estils
    annotate_queries = [
        ("Lionel Andrés Messi", "Messi", (8, -10)),
        ("Luis Alberto Suárez", "L. Suárez", (8, 5)),
        ("Cristiano Ronaldo", "C. Ronaldo", (8, 5)),
        ("Andrés Iniesta", "Iniesta", (8, -10)),
        ("Xavier Hernández", "Xavi", (8, 6)),
        ("Gerard Piqué", "Piqué", (-38, 8)),
        ("Samuel Eto", "Eto'o", (8, -10)),
        ("Neymar da Silva", "Neymar", (8, 5)),
    ]
    for q, short_lbl, offset in annotate_queries:
        m = profiles_df[profiles_df["player_name"].str.contains(q, case=False, na=False)]
        if not m.empty:
            r = m.iloc[0]
            axes[0].annotate(
                short_lbl,
                xy=(r["pc1"], r["pc2"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7},
            )

    var1, var2 = pca.explained_variance_ratio_ * 100
    axes[0].set_title(
        f"PCA de estilo de tiro (n = {len(profiles_df)} jugadores >= 30 tiros, sin sesgo de volumen)\n"
        "Forma: círculo=Delantero, cuadrado=Mediocentro, triángulo=Defensa"
    )
    axes[0].set_xlabel(f"PC1 ({var1:.1f}% varianza explicada)")
    axes[0].set_ylabel(f"PC2 ({var2:.1f}% varianza explicada)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8.2, loc="best")

    # Panel B: heatmap amb els valors mitjos estandaritzats (z-score) de cada cluster
    heat_df = centroids_z.copy()
    heat_df.index = [f"C{cid}: {cluster_names[cid]}" for cid in heat_df.index]
    heat_df.columns = [FEATURE_LABELS[c] for c in heat_df.columns]
    vals = heat_df.to_numpy(dtype=float)
    im = axes[1].imshow(vals, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    axes[1].set_xticks(np.arange(len(heat_df.columns)))
    axes[1].set_xticklabels(heat_df.columns, rotation=35, ha="right")
    axes[1].set_yticks(np.arange(len(heat_df.index)))
    axes[1].set_yticklabels(heat_df.index)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            txt_color = "white" if abs(v) > 1.0 else "#111827"
            axes[1].text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)
    axes[1].set_xticks(np.arange(-0.5, vals.shape[1], 1), minor=True)
    axes[1].set_yticks(np.arange(-0.5, vals.shape[0], 1), minor=True)
    axes[1].grid(which="minor", color="white", linestyle="-", linewidth=1.0, alpha=0.8)
    axes[1].grid(which="major", visible=False)
    axes[1].tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(im, ax=axes[1], label="Z-score medio del clúster")
    axes[1].set_title("Perfil estandarizado (Z-score) de cada arquetipo de tiro")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    shots = load_clean_shots(exclude_corners=True)
    profiles = build_refined_player_profiles(shots, min_shots=30)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(profiles[STYLE_FEATURES])

    # Prova K de 2 a 6 i mesura el Silhouette Score per veure com queden de compactes i separats els grups
    sil_scores: dict[int, float] = {}
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=30)
        lbls = km_tmp.fit_predict(X_scaled)
        sil_scores[k] = round(float(silhouette_score(X_scaled, lbls)), 4)

    # Ens quedem amb K=4 per equilibrio entre bona separacio i interpretacio futbolistica clara
    k_chosen = 4
    km = KMeans(n_clusters=k_chosen, random_state=RANDOM_STATE, n_init=30)
    profiles["cluster"] = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    profiles["pc1"] = coords[:, 0]
    profiles["pc2"] = coords[:, 1]

    # Calcula els centroides en z-score i posa nom a cada arquetip
    z_df = pd.DataFrame(X_scaled, columns=STYLE_FEATURES)
    z_df["cluster"] = profiles["cluster"].values
    centroids_z = z_df.groupby("cluster").mean()
    cluster_names = label_clusters(centroids_z)
    profiles["archetype"] = profiles["cluster"].map(cluster_names)

    profiles.to_csv(OUTPUTS_DIR / "w2_player_profiles_refined.csv", index=False)

    # Busca jugadors semblants (tant a nivell global com dins de la mateixa posicio) per a 5 referencies
    queries = [
        "Lionel Andrés Messi",
        "Luis Alberto Suárez",
        "Cristiano Ronaldo",
        "Andrés Iniesta",
        "Gerard Piqué",
    ]
    sim_tables = []
    for q in queries:
        sim_tables.append(find_similar_players(q, profiles, X_scaled, n=5, same_position=False))
        sim_tables.append(find_similar_players(q, profiles, X_scaled, n=5, same_position=True))
    sim_df = pd.concat(sim_tables, ignore_index=True)
    sim_df.to_csv(OUTPUTS_DIR / "w2_similar_players_examples.csv", index=False)

    plot_refined_similarity(
        profiles,
        pca,
        centroids_z,
        cluster_names,
        FIGURES_DIR / "w2_player_similarity_refined.png",
    )

    cluster_sizes = profiles["cluster"].value_counts().sort_index().to_dict()
    role_cluster_ct = pd.crosstab(profiles["archetype"], profiles["position_group"])

    meta = {
        "n_players_filtered_ge_30": int(len(profiles)),
        "silhouette_by_k": sil_scores,
        "k_chosen": k_chosen,
        "cluster_sizes": {str(k): int(v) for k, v in cluster_sizes.items()},
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "pca_var_explained_pct": [round(float(x * 100), 2) for x in pca.explained_variance_ratio_],
    }
    with (OUTPUTS_DIR / "w2_similarity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("=== W2 SIMILITUD DE JUGADORES REFINADA COMPLETADA ===")
    print(f"Jugadores analizados (>= 30 tiros): {len(profiles)}")
    print(f"Silhouette Score por K: {sil_scores} | K elegido: {k_chosen}")
    print("\nDistribución Arquetipo x Posición:")
    print(role_cluster_ct.to_string())
    print("\nEjemplos Top-3 jugadores similares (misma posición):")
    for q in queries:
        sub = sim_df[(sim_df["query_player"].str.contains(q, case=False)) & (sim_df["scope"] == "Misma posición")].head(3)
        q_name = sub["query_player"].iloc[0]
        q_role = sub["query_role"].iloc[0]
        peers = ", ".join(f"{r['player_name']} (dist={r['euclidean_dist']:.2f})" for _, r in sub.iterrows())
        print(f"  - {q_name} [{q_role}]: {peers}")


if __name__ == "__main__":
    main()