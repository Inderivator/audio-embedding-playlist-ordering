# %% [markdown]
# # Benchmark metrics
#
# Metriques et visualisations **sans dependance aux modeles**.
#
#   - Cellule A : qualite de la geometrie (kNN-genre, AUC-genre, matrice de
#     confusion) - cf. cellule 13-A de `Traitement_Playlist.py`.
#   - Cellule B : heatmap cosinus + radial plot top-k (cellule 14).
#   - Cellule C : sweep de layer (metriques par couche a partir d'embeddings
#     multi-layers produits par `model_zoo.get_embeddings_all_layers`).
#
# Utilise `parse_name` / `find_track` de `data_prep` (meme dossier).
#
# Pour l'exploration interactive, preferer `build_explorer(results)` : il
# construit un arbre de widgets stable (modele + reference + k) qui met a jour
# deux `go.FigureWidget` EN PLACE (aucun `Output`, aucune sortie recreee), ce
# qui evite le bug "reference figee" ET l'empilement de figures.

# %% Cellule 1 - Imports
import numpy as np
from scipy.stats import rankdata
from IPython.display import display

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
    names = [str(n) for n in names]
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


def center_l2(embeddings):
    """x -> (x - mean(x)) / ||x - mean(x)||, ligne par ligne.

    Protection contre les vecteurs centres nuls (cas degenere) : le denominateur
    est force a 1 pour ces lignes plutot que de produire des NaN.
    Utilitaire partage : utilise par `sweep_layers_report` et par les cellules
    du point d'entree (`Benchmark_Modeles.py`) pour comparer brut vs centre.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


# %% Cellule 3 - Heatmap globale
def _build_heatmap_figure(names, sim, title=None):
    """Construit la heatmap et retourne le `go.Figure` (sans l'afficher)."""
    import plotly.graph_objects as go

    names = [str(n) for n in names]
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
    return fig


def plot_heatmap(names, sim, title=None):
    # `display(fig)` (et non `fig.show()`) : respecte un contexte
    # `with output:` / `widgets.Output`, indispensable pour les widgets.
    display(_build_heatmap_figure(names, sim, title=title))


# %% Cellule 4 - Radial plot des k plus proches voisins
def _build_radial(names, sim, query, k=15, model_label=None):
    import plotly.graph_objects as go

    names = [str(n) for n in names]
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
    """Dropdown reference + slider k, mise a jour EN PLACE (pas d'empilement).

    Affiche directement (a appeler au niveau racine, PAS dans un autre
    `widgets.Output`). Pour le benchmark multi-modeles, preferer
    `build_explorer`.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"
    names = [str(n) for n in names]

    w_song = widgets.Dropdown(
        options=names, value=names[0],
        description="Reference :", layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(names) - 1)),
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
    """Heatmap + widget top-k pour UN modele (a appeler au niveau racine)."""
    plot_heatmap(
        names, sim,
        title=f"Similarite cosinus - {model_name} (triee par genre)")
    neighbors_widget(names, sim, k0=k0, model_label=model_name)


# %% Cellule 5 - Explorateur complet multi-modeles (widget unique et stable)
def build_explorer(results, k0=15):
    """Construit UN arbre de widgets stable pour explorer plusieurs modeles.

    `results` : {model_name: {"names": [...], "sim": ndarray, ...}}.

    Structure (tous au niveau racine, AUCUN `Output` imbrique) :

        [ Modele ]                         <- Dropdown
        [ heatmap du modele courant ]      <- FigureWidget (maj en place)
        [ Reference (morceau) ]            <- Dropdown
        [ Top k ]                          <- IntSlider
        [ radial des voisins ]             <- FigureWidget (maj en place)

    - Changer de modele redessine heatmap + radial et met a jour les options
      du Dropdown "Reference". La selection courante est CONSERVEE si la piste
      existe encore dans le nouveau modele (cas normal : tous les modeles
      portent sur la meme playlist, donc les noms sont identiques) ; on ne
      retombe sur la premiere piste que si elle est absente, afin de ne pas
      perdre le morceau qu'on etait en train d'inspecter.
    - Changer de morceau / de k redessine uniquement le radial.

    Les deux figures sont des `go.FigureWidget` creees UNE SEULE FOIS puis
    mises a jour EN PLACE. Cote traces, on n'assigne PAS `.data = fig.data`
    (plotly valide les `uid` et refuse des traces qu'il ne connait pas) : on
    vide `.data` puis on `add_trace(...)` chaque trace, le tout dans un
    `batch_update()` (rendu atomique, rien ne s'empile). Cote layout, on
    remplace `.layout` pour effacer les options du rendu precedent (ex.
    `autorange="reversed"` de la heatmap). Aucune nouvelle sortie n'est
    emise a chaque interaction : les menus ne bougent pas (pas de "drift").

    Si l'extension widget plotly est indisponible (IDE restreint), on retombe
    sur un `Output` reutilise, vide a chaque rendu via `clear_output(wait=True)`.

    Renvoie le `VBox` a passer a `display(...)`.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"

    models = list(results.keys())
    if not models:
        raise ValueError("`results` est vide : rien a explorer.")

    first = models[0]
    first_names = [str(n) for n in results[first]["names"]]

    w_model = widgets.Dropdown(
        options=models, value=first, description="Modele :",
        layout=widgets.Layout(width="400px"))
    w_song = widgets.Dropdown(
        options=first_names, value=first_names[0], description="Reference :",
        layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(first_names) - 1)),
        description="Top k :", continuous_update=False)

    state = {
        "names": first_names,
        "sim": results[first]["sim"],
        "updating": False,
    }

    def _heat_figure():
        return _build_heatmap_figure(
            state["names"], state["sim"],
            title=(f"Similarite cosinus - {w_model.value} "
                   "(triee par genre)"))

    def _radial_figure():
        traces, layout = _build_radial(
            state["names"], state["sim"], w_song.value, w_k.value,
            model_label=w_model.value)
        return go.Figure(data=traces, layout=layout)

    class _LiveFigure:
        """Figure mise a jour EN PLACE (aucun empilement de sorties).

        Voie nominale : `go.FigureWidget`. On ne fait PAS `.data = fig.data`
        (plotly refuse les traces dont les `uid` ne sont pas deja connus du
        widget -> `ValueError` des que le nombre de traces change). On passe
        par la sequence officielle, atomique grace a `batch_update()` :

            data = ()                      # vidage accepte (cas trivial)
            add_trace(trace) * N           # ajout des nouvelles traces
            layout = fig.layout            # remplacement du layout

        Repli si `FigureWidget` ne peut pas etre construit : un `Output`
        reutilise, vide a chaque rendu via `clear_output(wait=True)`.
        """

        def __init__(self, fig):
            self._widget = None
            self._out = None
            try:
                self._widget = go.FigureWidget(fig)
            except Exception:
                self._out = widgets.Output()
                with self._out:
                    display(fig)

        def update(self, fig):
            if self._widget is not None:
                # Vidage + re-ajout dans un seul batch : rendu atomique,
                # aucun empilement, les menus restent en place.
                with self._widget.batch_update():
                    self._widget.data = ()
                    for trace in fig.data:
                        self._widget.add_trace(trace)
                    # Remplacement du layout (pas un update) pour effacer
                    # les proprietes du rendu precedent (ex. axes reverses).
                    self._widget.layout = fig.layout
            else:
                with self._out:
                    self._out.clear_output(wait=True)
                    display(fig)

        @property
        def element(self):
            return (self._widget if self._widget is not None
                    else self._out)

    heat_live = _LiveFigure(_heat_figure())
    radial_live = _LiveFigure(_radial_figure())

    def _render_heatmap():
        heat_live.update(_heat_figure())

    def _render_radial():
        if w_song.value is None:
            return
        radial_live.update(_radial_figure())

    def _on_track(*_):
        if state["updating"]:
            return
        _render_radial()

    def _on_model(*_):
        state["updating"] = True
        try:
            r = results[w_model.value]
            # Piste courante conservee si elle existe dans le nouveau modele
            # (cas normal : la playlist est identique pour tous les modeles).
            _prev = w_song.value
            state["names"] = [str(n) for n in r["names"]]
            state["sim"] = r["sim"]
            w_k.max = max(3, min(40, len(state["names"]) - 1))
            # Affecter `options` peut reinitialiser `value` (si l'ancienne
            # piste n'existe plus) : on force explicitement la selection
            # voulue APRES, en gardant `updating=True` pour que `_on_track`
            # ne re-render pas le radial entre-temps.
            w_song.options = state["names"]
            if _prev in state["names"]:
                w_song.value = _prev
            else:
                w_song.value = state["names"][0]
        finally:
            state["updating"] = False
        _render_heatmap()
        _render_radial()

    w_model.observe(_on_model, names="value")
    w_song.observe(_on_track, names="value")
    w_k.observe(_on_track, names="value")

    return widgets.VBox([
        w_model, heat_live.element, w_song, w_k, radial_live.element])


# %% Cellule 6 - Sweep de layer
# Evalue chaque couche via les MEMES metriques que `geometry_report`
# (kNN-genre / AUC-genre), a partir d'embeddings multi-layers produits par
# `model_zoo.get_embeddings_all_layers`. Aucun forward n'est effectue ici :
# tout est deja en memoire (ou lu du cache disque en un `np.load()`).
def sweep_layers_report(model_name, embeddings_by_layer, names,
                        use_centered=True, metric="knn@1", verbose=True):
    """Evalue chaque layer et retourne {layer_idx: {"knn@1","knn@5","auc"}}.

    - `embeddings_by_layer` : {layer_idx: (n_tracks, dim) array}. Les lignes
      sont supposees deja L2-normalisees (sortie de `get_embeddings_all_layers`).
    - `use_centered=True` : applique `center_l2` avant `compute_sim`
      (centrage + renormalisation L2). Utile pour les modeles anisotropes.
    - `metric` : metrique utilisee pour designer le "meilleur layer".
    """
    names = [str(n) for n in names]
    labels = np.array([parse_name(nm)[0] for nm in names])

    results = {}
    for layer_idx in sorted(embeddings_by_layer.keys()):
        emb = embeddings_by_layer[layer_idx]
        if use_centered:
            emb = center_l2(emb)
        sim = compute_sim(emb)
        results[layer_idx] = {
            "knn@1": knn_same_genre(labels, sim, 1),
            "knn@5": knn_same_genre(labels, sim, 5),
            "auc": auc_same_genre(labels, sim),
        }

    if verbose:
        tag = "centre + L2" if use_centered else "brut"
        print(f"\n=== Sweep layer - {model_name} ({tag}) ===")
        print(
            f"{'layer':>6s} {'kNN@1':>8s} {'kNN@5':>8s} {'AUC':>8s}")
        for l in sorted(results):
            m = results[l]
            print(f"{l:>6d} {m['knn@1']:>8.3f} {m['knn@5']:>8.3f} "
                  f"{m['auc']:>8.3f}")

        best = max(results, key=lambda l: results[l][metric])
        m = results[best]
        print(f"\nMeilleur layer ({metric}) : layer {best} "
              f"(kNN@1={m['knn@1']:.3f}, kNN@5={m['knn@5']:.3f}, "
              f"AUC={m['auc']:.3f})")
        print("Note : 'layer 0' = sortie du feature extractor ; le dernier "
              "index correspond a `layer=-1`.")

    return results


def plot_sweep_layers(results, model_name, display_=True):
    """Trace kNN@1 / kNN@5 / AUC en fonction du layer (plotly)."""
    import plotly.graph_objects as go

    layers = sorted(results)
    fig = go.Figure()
    for m_name, color in [("knn@1", "#1f77b4"),
                          ("knn@5", "#2ca02c"),
                          ("auc", "#d62728")]:
        fig.add_trace(go.Scatter(
            x=layers, y=[results[l][m_name] for l in layers],
            mode="lines+markers", name=m_name,
            line=dict(color=color, width=2),
            marker=dict(size=8)))

    fig.update_layout(
        title=f"Sweep layer - {model_name}",
        xaxis_title="Layer",
        yaxis_title="Metrique (plus haut = mieux)",
        template="plotly_white",
        width=850, height=450)
    if display_:
        display(fig)
    return fig
