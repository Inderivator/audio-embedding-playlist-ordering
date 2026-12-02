# %% [markdown]
# # Benchmark metrics
#
# Metriques et visualisations **sans dependance aux modeles**.
#
#   - Cellule A : qualite de la geometrie (kNN-genre, AUC-genre, matrice de
#     confusion) - cf. cellule 13-A de `Traitement_Playlist.py`.
#   - Cellule B : heatmap cosinus + radial plot top-k (cellule 14).
#
# Utilise `parse_name` / `find_track` de `data_prep` (meme dossier).

# %% Cellule 1 - Imports
import numpy as np
from scipy.stats import rankdata

from data_prep import parse_name, find_track


# %% Cellule 2 - Qualite de la geometrie (Section A)
def knn_same_genre(labels, sim, k=1):
    """Fraction des k plus proches voisins (embedding) qui partagent le genre."""
    labels = np.asarray(labels)
    kk = min(k, len(labels) - 1)
    neigh = np.argsort(-sim, axis=1)[:, 1:kk + 1]
    return float((labels[neigh] == labels[:, None]).mean())


def auc_same_genre(labels, sim):
    """AUC "meme genre" (Mann-Whitney). 1.0 = parfait, 0.5 = hasard."""
    labels = np.asarray(labels)
    iu = np.triu_indices(len(labels), k=1)
    same = (labels[:, None] == labels[None, :])[iu]
    sim_pairs = sim[iu]
    n_pos = int(same.sum())
    n_neg = int((~same).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(sim_pairs)
    r_pos = float(ranks[same].sum())
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def confusion_matrix(labels, sim):
    """Matrice genre reel x genre du + proche voisin."""
    labels = np.asarray(labels)
    genres = sorted(set(labels))
    idx = {g: i for i, g in enumerate(genres)}
    cm = np.zeros((len(genres), len(genres)), dtype=int)
    neigh1 = np.argsort(-sim, axis=1)[:, 1]
    for i, g in enumerate(labels):
        cm[idx[g], idx[labels[neigh1[i]]]] += 1
    return genres, cm


def geometry_report(model_name, names, sim):
    """Imprime le bloc A pour un modele et renvoie un dict de metriques."""
    labels = np.array([parse_name(nm)[0] for nm in names])
    genres = sorted(set(labels))
    chance = 1.0 / len(genres)

    print(f"\n=== {model_name} : qualite de la geometrie ===")
    print("Repartition par genre :")
    for g in genres:
        print(f"  {g:15s}: {(labels == g).sum()} morceaux")
    print(f"Baseline hasard : AUC = 0.5, kNN@1 ~ {chance:.3f}")

    k1 = knn_same_genre(labels, sim, 1)
    k5 = knn_same_genre(labels, sim, 5)
    auc = auc_same_genre(labels, sim)
    print(f"  kNN@1 : {k1:.3f}   kNN@5 : {k5:.3f}   AUC : {auc:.3f}")

    gs, cm = confusion_matrix(labels, sim)
    print("Matrice de confusion (lignes = reel, cols = + proche voisin) :")
    print("  " + " " * 15 + "".join(f"{g[:8]:>9s}" for g in gs))
    for i, g in enumerate(gs):
        row = "".join(f"{cm[i, j]:>9d}" for j in range(len(gs)))
        print(f"  {g:15s}{row}")

    return {"knn@1": k1, "knn@5": k5, "auc": auc}


def compute_sim(embeddings):
    """Similarite cosinus = produit scalaire (embeddings deja normalisees)."""
    return embeddings @ embeddings.T


# %% Cellule 3 - Heatmap globale
def plot_heatmap(names, sim, title=None):
    import plotly.graph_objects as go

    labels = np.array([parse_name(nm)[0] for nm in names])
    perm = np.argsort(labels, kind="stable")
    S = sim[np.ix_(perm, perm)]
    names_sorted = [names[i] for i in perm]

    fig = go.Figure(go.Heatmap(
        z=S, x=names_sorted, y=names_sorted, colorscale="Viridis",
        zmin=float(S.min()), zmax=float(S.max()),
        hovertemplate="%{x} <-> %{y}<br>sim = %{z:.3f}<extra></extra>"))
    fig.update_layout(
        title=title or "Similarite cosinus (triee par genre)",
        template="plotly_white", width=1000, height=950,
        xaxis=dict(tickangle=-90, tickfont=dict(size=8)),
        yaxis=dict(visible=False, autorange="reversed", tickfont=dict(size=8)))
    fig.show()


# %% Cellule 4 - Radial plot des k plus proches voisins
def _build_radial(names, sim, query, k=15, model_label=None):
    import plotly.graph_objects as go

    i = find_track(query, names)
    labels = np.array([parse_name(nm)[0] for nm in names])
    order = np.array(
        [j for j in np.argsort(-sim[i]) if j != i][:k], dtype=int)

    angles = np.pi / 2 - np.linspace(0, 2 * np.pi, len(order), endpoint=False)
    rs = 1.0 - sim[i, order]
    xs, ys = rs * np.cos(angles), rs * np.sin(angles)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
               "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    genres = sorted(set(labels[order]))
    color = {g: palette[gi % len(palette)] for gi, g in enumerate(genres)}

    traces = []
    for s in (0.2, 0.4, 0.6, 0.8):
        r = 1.0 - s
        th = np.linspace(0, 2 * np.pi, 128)
        traces.append(go.Scatter(
            x=r * np.cos(th), y=r * np.sin(th), mode="lines",
            line=dict(color="lightgray", width=0.6, dash="dot"),
            hoverinfo="skip", showlegend=False))
        traces.append(go.Scatter(
            x=[0], y=[r], mode="text", text=[f"sim={s:.1f}"],
            textposition="middle right", textfont=dict(size=9, color="gray"),
            hoverinfo="skip", showlegend=False))

    traces.append(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(size=18, color="black", symbol="star"),
        name="REFERENCE",
        hovertemplate=f"<b>{names[i]}</b><extra></extra>"))

    for g in genres:
        mask = labels[order] == g
        sel = order[mask]
        traces.append(go.Scatter(
            x=xs[mask], y=ys[mask], mode="markers",
            marker=dict(size=12, color=color[g],
                        line=dict(width=1, color="white")),
            name=g,
            text=[parse_name(names[o])[1] for o in sel],
            customdata=sim[i, sel],
            hovertemplate=("<b>%{text}</b><br>sim = %{customdata:.3f}"
                           "<extra></extra>")))

    prefix = f"[{model_label}] " if model_label else ""
    layout = go.Layout(
        title=(f"{prefix}Voisins de <b>{names[i]}</b><br>"
               "<sup>rayon = 1 - similarite (fidele a la distance)</sup>"),
        template="plotly_white",
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        width=850, height=850)
    return traces, layout


def neighbors_widget(names, sim, k0=15, model_label=None):
    """Dropdown reference + slider k, mise a jour EN PLACE (pas d'empilement)."""
    import ipywidgets as widgets
    from IPython.display import display
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"

    w_song = widgets.Dropdown(
        options=names, value=names[0],
        description="Reference :", layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=min(40, len(names) - 1),
        description="Top k :", continuous_update=False)

    out = widgets.Output()

    def render(*_):
        traces, layout = _build_radial(
            names, sim, w_song.value, w_k.value, model_label=model_label)
        fig = go.Figure(data=traces, layout=layout)
        with out:
            out.clear_output(wait=True)
            display(fig)

    w_song.observe(render, names="value")
    w_k.observe(render, names="value")
    render()
    display(widgets.VBox([w_song, w_k, out]))


def explore_model(model_name, names, sim, k0=15):
    """Heatmap + widget top-k pour UN modele."""
    plot_heatmap(
        names, sim,
        title=f"Similarite cosinus - {model_name} (triee par genre)")
    neighbors_widget(names, sim, k0=k0, model_label=model_name)
