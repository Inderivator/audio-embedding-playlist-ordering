# %% [markdown]
# # Benchmark metrics
#
# Model-free metrics and visualisations for a single playlist:
#
# - Cell 2   : tolerant name parsing and natural sorting.
# - Cell 3   : genre metrics (kNN-genre, AUC-genre, confusion matrix).
# - Cell 4   : geometry quality report.
# - Cell 4-B : PCA / ZCA whitening diagnostics.
# - Cell 4-C : chunk-level similarity variants.
# - Cell 5   : cosine heatmap.
# - Cell 6   : radial top-k neighbours plot.
# - Cell 7   : multi-model explorer widget.
# - Cell 8   : layer sweep.
#
# Genre metrics require a labelled playlist (names formatted as
# `genre__title`, at least two distinct genres). Order-based metrics are
# not used (see docs/methodology.md and docs/evaluation_protocol.md).

# %% Cell 1 - Imports
import re
import numpy as np
from scipy.stats import rankdata
from IPython.display import display

try:
    from .data_prep import find_track
except ImportError:  # flat layout (notebook / ad hoc usage)
    from data_prep import find_track


# %% Cell 2 - Tolerant parsing and natural sorting
def split_name(name):
    """Split `name` into (genre, title), tolerating a missing separator.

    - `'genre__title'` -> `('genre', 'title')`
    - `'title'`        -> `('', 'title')`

    Same convention as `data_prep.parse_name` when `__` is present, but
    never raises when it is missing.
    """
    genre, sep, title = str(name).partition("__")
    if not sep:
        return "", str(name)
    return genre, title


def _genre_labels(names):
    """Return an array of genres, '' for unlabelled tracks."""
    return np.array([split_name(nm)[0] for nm in names])


def has_genre_labels(names):
    """True if at least two distinct non-empty genres are present."""
    labels = [g for g in (split_name(nm)[0] for nm in names) if g]
    return len(set(labels)) >= 2


def natural_key(name):
    """Sort key using the first integer in the title, alpha otherwise.

    The title is the part after the last `__` if it exists, else the full
    name.
    """
    _, title = split_name(name)
    target = title if title else str(name)
    m = re.search(r"\d+", target)
    if m is None:
        return (1, 0, str(name))
    return (0, int(m.group()), str(name))


def sorted_index(names, by="auto"):
    """Return the display order of indices 0..n-1.

    - `by='auto'`  : (genre, natural_key(title)) if labelled, else natural
      order of the title.
    - `by='genre'` : (genre, natural_key(title)).
    - `by='name'`  : natural_key(name).

    Purely for display; not used by any metric.
    """
    names = [str(n) for n in names]
    if by == "auto":
        by = "genre" if has_genre_labels(names) else "name"
    if by == "genre":
        keys = []
        for nm in names:
            g, t = split_name(nm)
            keys.append((g, natural_key(t if t else nm)))
    else:
        keys = [natural_key(nm) for nm in names]
    return np.array(sorted(range(len(names)), key=lambda i: keys[i]),
                    dtype=int)


# %% Cell 3 - Genre metrics (labelled playlists only)
def knn_same_genre(labels, sim, k=1):
    """Fraction of the k nearest neighbours sharing the reference genre."""
    labels = np.asarray(labels)
    if len(labels) < 2:
        return float("nan")
    kk = min(k, len(labels) - 1)
    neigh = np.argsort(-sim, axis=1)[:, 1:kk + 1]
    return float((labels[neigh] == labels[:, None]).mean())


def auc_same_genre(labels, sim):
    """AUC for same-genre pairs (Mann-Whitney). 1.0 = perfect, 0.5 = chance."""
    labels = np.asarray(labels)
    if len(labels) < 2:
        return float("nan")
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
    """Genre x genre confusion matrix of the nearest neighbour."""
    labels = np.asarray(labels)
    genres = sorted(set(labels))
    idx = {g: i for i, g in enumerate(genres)}
    cm = np.zeros((len(genres), len(genres)), dtype=int)
    neigh1 = np.argsort(-sim, axis=1)[:, 1]
    for i, g in enumerate(labels):
        cm[idx[g], idx[labels[neigh1[i]]]] += 1
    return genres, cm


def compute_sim(embeddings):
    """Cosine similarity as dot product (rows already L2-normalised)."""
    return embeddings @ embeddings.T


def center_l2(embeddings):
    """(x - mean(x)) / ||x - mean(x)||, row-wise.

    Zero-norm rows are left untouched (denominator forced to 1) to avoid
    producing NaNs.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


# %% Cell 4 - Geometry quality report
def geometry_report(model_name, names, sim):
    """Print and return genre metrics for a labelled playlist.

    Returns `{knn@1, knn@5, auc}` on a labelled playlist, `{}` otherwise.
    """
    names = [str(n) for n in names]

    if not has_genre_labels(names):
        print(f"\n=== {model_name} : playlist without genre labels ===")
        print("Genre metrics are undefined; evaluation is done by listening "
              "(see docs/evaluation_protocol.md).")
        return {}

    labels = _genre_labels(names)
    genres = sorted(set(labels))
    chance = 1.0 / len(genres)

    print(f"\n=== {model_name} : geometry quality ===")
    print("Tracks per genre:")
    for g in genres:
        print(f"  {g:15s}: {(labels == g).sum()} tracks")
    print(f"Chance baseline: AUC = 0.5, kNN@1 ~ {chance:.3f}")

    k1 = knn_same_genre(labels, sim, 1)
    k5 = knn_same_genre(labels, sim, 5)
    auc = auc_same_genre(labels, sim)
    print(f"  kNN@1: {k1:.3f}   kNN@5: {k5:.3f}   AUC: {auc:.3f}")

    gs, cm = confusion_matrix(labels, sim)
    print("Confusion matrix (rows = true, cols = nearest neighbour):")
    print("  " + " " * 15 + "".join(f"{g[:8]:>9s}" for g in gs))
    for i, g in enumerate(gs):
        row = "".join(f"{cm[i, j]:>9d}" for j in range(len(gs)))
        print(f"  {g:15s}{row}")

    return {"knn@1": k1, "knn@5": k5, "auc": auc}


# %% Cell 4-B - PCA / ZCA whitening diagnostics
def _l2_normalize_rows(x, dtype=np.float32):
    """Row-wise L2 normalisation, zero-norm safe."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(dtype)


def whiten_pca(embeddings, n_components=None, eps=1e-8):
    """PCA whitening followed by L2 renormalisation.

    `n_components=None` defaults to `min(n_samples - 1, n_features, 128)`,
    capping the number of whitened directions because whitening every
    direction amplifies estimation noise when `n_samples` is small.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n, d = x.shape
    if n < 2 or d < 1:
        return _l2_normalize_rows(x)

    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if n_components is None:
        n_components = min(n - 1, d, 128)
    k = int(max(1, min(n_components, vt.shape[0], d)))

    z = x @ vt[:k].T
    var = (s[:k] ** 2) / float(max(1, n - 1))
    z = z / np.sqrt(np.maximum(var, eps))
    return _l2_normalize_rows(z)


def whiten_zca(embeddings, eps=1e-8):
    """ZCA whitening followed by L2 renormalisation.

    `eps` floors the eigenvalues so near-null directions (common when
    `n_samples < n_features`) are not amplified to infinity.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n, d = x.shape
    if n < 2 or d < 1:
        return _l2_normalize_rows(x)

    cov = (x.T @ x) / float(max(1, n - 1))
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.maximum(eigval, eps)
    w = (eigvec / np.sqrt(eigval)) @ eigvec.T
    z = x @ w
    return _l2_normalize_rows(z)


def _fmt_metric(x, width=10, prec=3):
    """Right-aligned float formatting; `--` for NaN or non-numeric."""
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return f"{'--':>{width}s}"
    if xv != xv:
        return f"{'--':>{width}s}"
    return f"{xv:>{width}.{prec}f}"


def whitening_report(model_name, embeddings, names,
                     n_components=None, verbose=True):
    """Compare raw / centered / PCA / ZCA on the same embeddings.

    Returns `{variant: {metric: value}}` on a labelled playlist, `{}`
    otherwise.
    """
    names = [str(n) for n in names]
    if not has_genre_labels(names):
        if verbose:
            print(f"\n=== Whitening - {model_name} ===")
            print("Playlist without genre labels: no automatic metric "
                  "(see docs/evaluation_protocol.md).")
        return {}

    labels = _genre_labels(names)

    variants = {
        "raw": np.asarray(embeddings, dtype=np.float32),
        "centered": center_l2(embeddings),
        "pca": whiten_pca(embeddings, n_components=n_components),
        "zca": whiten_zca(embeddings),
    }

    out = {}
    for tag, emb in variants.items():
        sim = compute_sim(emb)
        out[tag] = {
            "knn@1": knn_same_genre(labels, sim, 1),
            "knn@5": knn_same_genre(labels, sim, 5),
            "auc": auc_same_genre(labels, sim),
        }

    if verbose:
        print(f"\n=== Whitening - {model_name} (genre) ===")
        keys = list(next(iter(out.values())).keys())

        print(f"{'variant':>10s} " + " ".join(f"{k:>10s}" for k in keys))
        for tag in ("raw", "centered", "pca", "zca"):
            row = " ".join(_fmt_metric(out[tag][k]) for k in keys)
            print(f"{tag:>10s} {row}")

        print("\nDelta vs raw:")
        print(f"{'variant':>10s} "
              + " ".join(f"{'d_' + k:>10s}" for k in keys))
        for tag in ("centered", "pca", "zca"):
            row = []
            for k in keys:
                try:
                    d = float(out[tag][k]) - float(out["raw"][k])
                except (TypeError, ValueError):
                    d = float("nan")
                row.append(_fmt_metric(d))
            print(f"{tag:>10s} " + " ".join(row))

    return out


# %% Cell 4-C - Chunk-level similarity variants
# Each variant aggregates the inter-chunk similarity matrix S (m x n)
# differently:
#
#   - chunks_meank           : mean of the top-k entries of S (k = ceil(r*m*n)).
#   - chunks_maxsim          : ColBERT-style MaxSim, symmetrised.
#   - chunks_centered_*      : same, after removing each track's mean chunk.
#                              Chunks are NOT renormalised: renormalising
#                              would amplify the noise of chunks close to
#                              the track's centre.
#   - chunks_nointro_maxsim  : MaxSim after dropping the first 2 chunks.
#
# All variants consume chunks produced by
# `model_zoo.get_embeddings_with_chunks` (L2-normalised per row).

CHUNK_VARIANTS = (
    "chunks_meank",
    "chunks_centered_meank",
    "chunks_maxsim",
    "chunks_centered_maxsim",
    "chunks_nointro_maxsim",
)


def _chunks_normalize(chunks):
    """Row-wise L2 normalisation; no-op if `chunks` is None or empty."""
    if chunks is None:
        return chunks
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _center_chunks(chunks):
    """Remove the track's mean chunk without renormalising."""
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.size == 0 or arr.shape[0] == 0:
        return arr
    mean = arr.mean(axis=0, keepdims=True)
    return arr - mean


def _chunks_drop_intro(chunks, n_skip=2):
    """Drop the first `n_skip` chunks (generic intros). Keeps >= 1 chunk."""
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.shape[0] <= n_skip:
        return arr
    return arr[n_skip:]


def _chunks_prepare(chunks, centered=False, skip_intro=0):
    """Prepare a track's chunks for a variant: skip, normalize, center."""
    arr = np.asarray(chunks, dtype=np.float32)
    if skip_intro:
        arr = _chunks_drop_intro(arr, n_skip=skip_intro)
    arr = _chunks_normalize(arr)
    if centered:
        arr = _center_chunks(arr)
    return arr


def _chunk_sim_meank(A, B, r=0.1):
    """Mean of the top-k entries of the inter-chunk matrix S."""
    if A.shape[0] == 0 or B.shape[0] == 0:
        return float("nan")
    S = A @ B.T
    flat = S.ravel()
    total = flat.size
    k = max(1, int(np.ceil(r * total)))
    if k >= total:
        return float(flat.mean())
    top = np.partition(flat, -k)[-k:]
    return float(top.mean())


def _chunk_sim_maxsim(A, B):
    """Symmetric MaxSim (ColBERT-style): mean of (a->b + b->a) / 2."""
    if A.shape[0] == 0 or B.shape[0] == 0:
        return float("nan")
    S = A @ B.T
    a2b = float(S.max(axis=1).mean())
    b2a = float(S.max(axis=0).mean())
    return 0.5 * (a2b + b2a)


def _chunks_pair_sim_matrix(chunks_list, kind, r=0.1):
    """Build the (n, n) similarity matrix from per-track chunks.

    The diagonal is 1.0 so a track is never its own nearest neighbour.
    """
    kind_l = str(kind).lower()
    if kind_l not in CHUNK_VARIANTS:
        raise ValueError(
            f"unknown chunk variant: {kind!r}. "
            f"Expected one of {CHUNK_VARIANTS}.")

    n = len(chunks_list)
    centered = "centered" in kind_l
    use_maxsim = "maxsim" in kind_l
    use_meank = "meank" in kind_l
    skip_intro = 2 if kind_l.startswith("chunks_nointro") else 0

    prepared = [
        _chunks_prepare(c, centered=centered, skip_intro=skip_intro)
        for c in chunks_list
    ]

    sim = np.eye(n, dtype=np.float32)
    for i in range(n):
        Ai = prepared[i]
        if Ai.shape[0] == 0:
            continue
        for j in range(i + 1, n):
            Aj = prepared[j]
            if Aj.shape[0] == 0:
                continue
            if use_meank:
                s = _chunk_sim_meank(Ai, Aj, r=r)
            elif use_maxsim:
                s = _chunk_sim_maxsim(Ai, Aj)
            else:
                s = float("nan")
            sim[i, j] = s
            sim[j, i] = s
    return sim


def get_sim_variant(embeddings, variant="raw", n_components=None,
                    chunks=None, chunks_topk_r=0.1):
    """Return the similarity matrix for a representation variant.

    Embedding variants: 'raw', 'centered', 'pca', 'zca'.
    Chunk variants: any name in `CHUNK_VARIANTS` (requires `chunks`).
    """
    v = str(variant).lower()
    if v in ("raw", "centered", "pca", "zca"):
        if v == "raw":
            emb = embeddings
        elif v == "centered":
            emb = center_l2(embeddings)
        elif v == "pca":
            emb = whiten_pca(embeddings, n_components=n_components)
        else:
            emb = whiten_zca(embeddings)
        return compute_sim(emb)

    if v in CHUNK_VARIANTS:
        if chunks is None:
            raise ValueError(
                f"variant {variant!r} requires `chunks=` "
                "(see `model_zoo.get_embeddings_with_chunks`).")
        return _chunks_pair_sim_matrix(chunks, v, r=chunks_topk_r)

    raise ValueError(
        f"unknown variant {variant!r} "
        f"(expected 'raw', 'centered', 'pca', 'zca', or one of "
        f"{CHUNK_VARIANTS})")


# %% Cell 5 - Cosine heatmap
def _build_heatmap_figure(names, sim, title=None):
    """Build the heatmap figure without displaying it."""
    import plotly.graph_objects as go

    names = [str(n) for n in names]
    perm = sorted_index(names, by="auto")
    S = sim[np.ix_(perm, perm)]
    names_sorted = [names[i] for i in perm]

    if title is None:
        if has_genre_labels(names):
            title = "Cosine similarity (sorted by genre and title)"
        else:
            title = "Cosine similarity (sorted by numeric title)"

    fig = go.Figure(go.Heatmap(
        z=S, x=names_sorted, y=names_sorted, colorscale="Viridis",
        zmin=float(S.min()), zmax=float(S.max()),
        hovertemplate="%{x} <-> %{y}<br>sim = %{z:.3f}<extra></extra>"))
    fig.update_layout(
        title=title,
        template="plotly_white", width=1000, height=950,
        xaxis=dict(tickangle=-90, tickfont=dict(size=8)),
        yaxis=dict(visible=False, autorange="reversed", tickfont=dict(size=8)))
    return fig


def plot_heatmap(names, sim, title=None):
    """Display the cosine heatmap."""
    display(_build_heatmap_figure(names, sim, title=title))


# %% Cell 6 - Radial top-k neighbours plot
def _build_radial(names, sim, query, k=15, model_label=None):
    import plotly.graph_objects as go

    names = [str(n) for n in names]
    i = find_track(query, names)
    labels = _genre_labels(names)
    order = np.array(
        [j for j in np.argsort(-sim[i]) if j != i][:k], dtype=int)

    angles = np.pi / 2 - np.linspace(0, 2 * np.pi, len(order), endpoint=False)
    rs = 1.0 - sim[i, order]
    xs, ys = rs * np.cos(angles), rs * np.sin(angles)

    genres = sorted(set(labels[order]))
    if genres == [""]:
        color = {"": "#1f77b4"}
        legend_name = {"": "neighbours"}
    else:
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                   "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
        color = {g: palette[gi % len(palette)]
                 for gi, g in enumerate(genres)}
        legend_name = {g: g for g in genres}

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
            name=legend_name[g],
            text=[split_name(names[o])[1] for o in sel],
            customdata=sim[i, sel],
            hovertemplate=("<b>%{text}</b><br>sim = %{customdata:.3f}"
                           "<extra></extra>")))

    prefix = f"[{model_label}] " if model_label else ""
    layout = go.Layout(
        title=(f"{prefix}Neighbours of <b>{names[i]}</b><br>"
               "<sup>radius = 1 - similarity</sup>"),
        template="plotly_white",
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        width=850, height=850)
    return traces, layout


def neighbors_widget(names, sim, k0=15, model_label=None):
    """Dropdown + slider to explore the k nearest neighbours."""
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"
    names = [str(n) for n in names]

    w_song = widgets.Dropdown(
        options=names, value=names[0],
        description="Reference:", layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(names) - 1)),
        description="Top k:", continuous_update=False)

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
    """Heatmap + widget for a single model."""
    plot_heatmap(
        names, sim,
        title=f"Cosine similarity - {model_name}")
    neighbors_widget(names, sim, k0=k0, model_label=model_name)


# %% Cell 7 - Multi-model explorer widget
def build_explorer(results, k0=15):
    """Build a single stable widget tree for multi-model exploration.

    `results` maps model names to `{"names": [...], "sim": ndarray}`.
    The layout is:

        [ Model ] -> [ heatmap ] -> [ Reference ] -> [ Top k ] -> [ radial ]

    Figures are `FigureWidget` objects updated in place (through
    `batch_update`) so nothing is ever stacked. If `FigureWidget` cannot be
    built, an `Output` is reused instead and cleared on every render.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"

    models = list(results.keys())
    if not models:
        raise ValueError("`results` is empty: nothing to explore.")

    first = models[0]
    first_names = [str(n) for n in results[first]["names"]]

    w_model = widgets.Dropdown(
        options=models, value=first, description="Model:",
        layout=widgets.Layout(width="400px"))
    w_song = widgets.Dropdown(
        options=first_names, value=first_names[0], description="Reference:",
        layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(first_names) - 1)),
        description="Top k:", continuous_update=False)

    state = {
        "names": first_names,
        "sim": results[first]["sim"],
        "updating": False,
    }

    def _heat_title():
        suffix = ("sorted by genre"
                  if has_genre_labels(state["names"])
                  else "sorted by numeric title")
        return f"Cosine similarity - {w_model.value} ({suffix})"

    def _heat_figure():
        return _build_heatmap_figure(
            state["names"], state["sim"], title=_heat_title())

    def _radial_figure():
        traces, layout = _build_radial(
            state["names"], state["sim"], w_song.value, w_k.value,
            model_label=w_model.value)
        return go.Figure(data=traces, layout=layout)

    class _LiveFigure:
        """Figure updated in place; falls back to an `Output` if needed."""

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
                with self._widget.batch_update():
                    self._widget.data = ()
                    for trace in fig.data:
                        self._widget.add_trace(trace)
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
            _prev = w_song.value
            state["names"] = [str(n) for n in r["names"]]
            state["sim"] = r["sim"]
            w_k.max = max(3, min(40, len(state["names"]) - 1))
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


# %% Cell 8 - Layer sweep
def sweep_layers_report(model_name, embeddings_by_layer, names,
                        use_centered=True, metric=None, verbose=True):
    """Evaluate every layer with the same genre metrics as geometry_report.

    `embeddings_by_layer` maps layer indices to `(n_tracks, dim)` arrays
    whose rows are already L2-normalised. Returns `{layer_idx: metrics}` or
    `{}` on an unlabelled playlist.
    """
    names = [str(n) for n in names]
    if not has_genre_labels(names):
        if verbose:
            print(f"\n=== Layer sweep - {model_name} ===")
            print("Playlist without genre labels: no automatic metric "
                  "(see docs/evaluation_protocol.md).")
        return {}

    labels = _genre_labels(names)
    if metric is None:
        metric = "knn@1"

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

    if verbose and results:
        tag = "centered + L2" if use_centered else "raw"
        print(f"\n=== Layer sweep - {model_name} ({tag}, genre) ===")
        keys = list(next(iter(results.values())).keys())
        header = " ".join(f"{k:>10s}" for k in keys)
        print(f"{'layer':>6s} {header}")
        for l in sorted(results):
            row = " ".join(f"{results[l][k]:>10.3f}" for k in keys)
            print(f"{l:>6d} {row}")

        if metric in next(iter(results.values())):
            best = max(results, key=lambda l: results[l][metric])
            m = results[best]
            extras = ", ".join(f"{k}={m[k]:.3f}" for k in keys if k != metric)
            print(f"\nBest layer ({metric}): layer {best} "
                  f"({metric}={m[metric]:.3f}, {extras})")
        else:
            print(f"\n[no labels] best layer not selected "
                  f"(metric {metric!r} absent).")
        print("Note: 'layer 0' is the feature extractor output; the last "
              "index is `layer=-1`.")

    return results


def plot_sweep_layers(results, model_name, display_=True):
    """Plot genre metrics across layers; skips series that are all NaN."""
    import plotly.graph_objects as go

    layers = sorted(results)
    if not layers:
        print(f"[sweep] no layer to plot for {model_name}.")
        return None

    series_spec = [
        ("knn@1",      "#1f77b4", "kNN@1"),
        ("knn@5",      "#2ca02c", "kNN@5"),
        ("auc",        "#d62728", "AUC"),
    ]

    fig = go.Figure()
    for key, color, label in series_spec:
        ys = [results[l].get(key, float("nan")) for l in layers]
        ys_arr = np.array(ys, dtype=float)
        if np.all(np.isnan(ys_arr)):
            continue
        fig.add_trace(go.Scatter(
            x=layers, y=ys_arr, mode="lines+markers", name=label,
            line=dict(color=color, width=2), marker=dict(size=8)))

    if len(fig.data) == 0:
        print(f"[sweep] no numeric series for {model_name}.")
        return None

    fig.update_layout(
        title=f"Layer sweep - {model_name}",
        xaxis_title="Layer",
        yaxis_title="Metric (higher is better)",
        template="plotly_white",
        width=850, height=450)
    if display_:
        display(fig)
    return fig
