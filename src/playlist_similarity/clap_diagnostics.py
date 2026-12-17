# %% [markdown]
# # Diagnostics for `larger_clap_music`
#
# Three levels, from cheapest to most expensive: instant geometry (reads the
# cached similarity matrix only), CLAP config diff (no weights loaded), and
# optional targeted probe / pooling ablation.

from __future__ import annotations

import numpy as np


__all__ = [
    # Level 1
    "similarity_stats", "similarity_stats_table",
    "hubness_scores", "hubness_table", "hubness_report",
    "degeneracy_report",
    "genre_similarity_matrix", "genre_separation_report",
    "run_all_instant",
    # Level 2
    "clap_config_diff",
    # Level 3 / ablation
    "probe_forward", "probe_report",
    "clap_pool_ablation", "clap_pool_ablation_report",
]


# %% Utilities
def off_diagonal(sim):
    """Upper-triangle (strictly off-diagonal) similarities as a flat vector."""
    sim = np.asarray(sim)
    iu = np.triu_indices(len(sim), k=1)
    return sim[iu]


def _attr(obj, *names):
    """Return the first existing attribute among `names` (or None)."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


# %% Level 1 - similarity distribution
def similarity_stats(sim):
    """Summary statistics of off-diagonal similarities."""
    off = off_diagonal(sim)
    if off.size == 0:
        return {}
    q = np.quantile(off, [0.05, 0.5, 0.95])
    return {
        "n": int(off.size),
        "min": float(off.min()),
        "p05": float(q[0]),
        "median": float(q[1]),
        "p95": float(q[2]),
        "max": float(off.max()),
        "mean": float(off.mean()),
        "std": float(off.std()),
        "range": float(off.max() - off.min()),
        "coef_var": float(off.std() / (abs(off.mean()) + 1e-12)),
    }


def similarity_stats_table(results):
    """Print and return a per-model summary table."""
    if not results:
        print("(empty results)")
        return {}
    keys = ["min", "p05", "median", "p95", "max", "mean", "std", "range"]
    print("\n=== off-diagonal similarity distribution ===")
    print(f"{'model':22s} " + " ".join(f"{k:>8s}" for k in keys))
    out = {}
    for name, r in results.items():
        s = similarity_stats(r["sim"])
        out[name] = s
        print(f"{name:22s} " + " ".join(f"{s[k]:8.3f}" for k in keys))
    return out


# %% Level 1 - hubness
def hubness_scores(sim, k=10):
    """For each track, number of other tracks for which it is a kNN."""
    S = np.array(sim, dtype=float, copy=True)
    np.fill_diagonal(S, -np.inf)
    kk = min(int(k), len(S) - 1)
    if kk <= 0:
        return np.zeros(len(S), dtype=int)
    neigh = np.argsort(-S, axis=1)[:, :kk]
    return np.bincount(neigh.ravel(), minlength=len(S))


def hubness_table(results, k=10):
    """Print hubness summary per model."""
    if not results:
        return
    print(f"\n=== hubness @k={k} ===")
    print(f"{'model':22s} {'mean':>6s} {'std':>6s} {'max':>5s}")
    for name, r in results.items():
        c = hubness_scores(r["sim"], k=k)
        print(f"{name:22s} {c.mean():6.2f} {c.std():6.2f} {c.max():5d}")


def hubness_report(name, names, sim, k=10):
    """Print the top hubs for a single model."""
    counts = hubness_scores(sim, k=k)
    order = np.argsort(-counts)
    names = [str(n) for n in names]
    print(f"\n--- top hubs for {name} (k={k}) ---")
    for i in order[:10]:
        if counts[i] == 0:
            break
        print(f"  {counts[i]:>4d}x  {names[i]}")
    return counts


# %% Level 1 - collapse / effective rank
def _effective_rank_from_gram(G):
    """Effective rank = exp(entropy of non-negative eigenvalues)."""
    w = np.linalg.eigvalsh(np.asarray(G, dtype=float))
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s <= 0:
        return 0.0
    p = w / s
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def degeneracy_report(results):
    """Print effective rank and first-eigenvalue share per model."""
    if not results:
        return
    print("\n=== collapse / effective rank ===")
    print(f"{'model':22s} {'n':>4s} {'dim':>4s} "
          f"{'erank':>7s} {'erank_off':>9s} {'top1_eig':>9s} "
          f"{'|mean_emb|':>10s}")
    for name, r in results.items():
        sim = np.asarray(r["sim"], dtype=float)
        E = r.get("embeddings")
        n = sim.shape[0]
        dim = E.shape[1] if E is not None else "?"
        erank = _effective_rank_from_gram(sim)
        eig = np.linalg.eigvalsh(sim)
        top1 = float(eig[-1] / max(eig.sum(), 1e-12))

        if E is not None:
            E = np.asarray(E, dtype=float)
            Ec = E - E.mean(axis=0, keepdims=True)
            erank_off = _effective_rank_from_gram(Ec @ Ec.T)
            mean_norm = float(np.linalg.norm(E.mean(axis=0)))
        else:
            erank_off, mean_norm = float("nan"), float("nan")

        print(f"{name:22s} {n:4d} {str(dim):>4s} {erank:7.2f} "
              f"{erank_off:9.2f} {top1:9.3f} {mean_norm:10.3f}")


# %% Level 1 - intra/inter-genre separation
def genre_similarity_matrix(names, sim):
    """Mean similarity per genre pair; diagonal = off-diagonal of the block."""
    # Lazy import: works both in package mode and notebook mode.
    try:
        from .data_prep import parse_name
    except ImportError:
        from data_prep import parse_name
    names = [str(n) for n in names]
    labels = np.array([parse_name(nm)[0] for nm in names])
    genres = sorted(set(labels))
    M = np.full((len(genres), len(genres)), np.nan)
    sim = np.asarray(sim)
    for i, gi in enumerate(genres):
        ii = np.where(labels == gi)[0]
        for j, gj in enumerate(genres):
            jj = np.where(labels == gj)[0]
            if i == j:
                if len(ii) < 2:
                    continue
                sub = sim[np.ix_(ii, ii)]
                iu = np.triu_indices(len(ii), k=1)
                M[i, j] = float(sub[iu].mean())
            else:
                M[i, j] = float(sim[np.ix_(ii, jj)].mean())
    return genres, M


def genre_separation_report(results, show_matrix=False):
    """Print intra/inter-genre gap per model."""
    if not results:
        return
    print("\n=== intra vs inter-genre separation ===")
    print(f"{'model':22s} {'intra':>7s} {'inter':>7s} {'gap':>7s}")
    out = {}
    for name, r in results.items():
        genres, M = genre_similarity_matrix(r["names"], r["sim"])
        n = len(genres)
        intra = float(np.nanmean(np.diag(M)))
        mask = ~np.eye(n, dtype=bool)
        inter = float(np.nanmean(M[mask]))
        out[name] = {"intra": intra, "inter": inter, "gap": intra - inter,
                     "matrix": M, "genres": genres}
        print(f"{name:22s} {intra:7.3f} {inter:7.3f} {intra - inter:7.3f}")

        if show_matrix:
            print(f"\n  {name} mean-similarity matrix by genre pair:")
            print("  " + " " * 14 + " ".join(f"{g[:6]:>8s}" for g in genres))
            for i, gi in enumerate(genres):
                row = " ".join(f"{M[i, j]:8.3f}" for j in range(n))
                print(f"  {gi:14s} {row}")
    return out


# %% Level 1 - run all instant diagnostics
def run_all_instant(results, show_matrix=False):
    """Run all Level-1 diagnostics (no forward pass, no cache writes)."""
    sims = similarity_stats_table(results)
    hubness_table(results)
    degeneracy_report(results)
    gen = genre_separation_report(results, show_matrix=show_matrix)
    return {"sim": sims, "genre": gen}


# %% Level 2 - CLAP config diff
def clap_config_diff(model_a="laion/clap-htsat-unfused",
                     model_b="laion/larger_clap_music"):
    """Compare HF configs of two CLAP models without loading weights.

    Only config JSONs and tokenizers are fetched (a few MB).
    """
    from transformers import AutoConfig, ClapProcessor

    def _get_audio_cfg(mid):
        try:
            cfg = AutoConfig.from_pretrained(mid)
            return getattr(cfg, "audio_config", cfg)
        except Exception as e:
            print(f"  [AutoConfig FAIL for {mid}] {e!r}")
            return None

    def _get_fe(mid):
        try:
            return ClapProcessor.from_pretrained(mid).feature_extractor
        except Exception as e:
            print(f"  [ClapProcessor FAIL for {mid}] {e!r}")
            return None

    print("\n=== CLAP config diff ===")
    print(f"  model A : {model_a}")
    print(f"  model B : {model_b}")

    audio_a, audio_b = _get_audio_cfg(model_a), _get_audio_cfg(model_b)
    fe_a, fe_b = _get_fe(model_a), _get_fe(model_b)

    audio_keys = [
        "enable_fusion", "patch_size", "patch_stride", "depths",
        "hidden_size", "num_mel_bins", "spec_size", "window_size",
        "aff_block_r", "hidden_act",
    ]
    fe_keys = [
        ("sampling_rate",), ("feature_size",), ("hop_length",),
        ("nb_max_frames",), ("max_length",), ("padding",),
        ("truncation",), ("return_attention_mask",), ("top_db",),
        ("fmin", "frequency_min"), ("fmax", "frequency_max"),
    ]

    print("\n--- audio config (weights NOT loaded) ---")
    for k in audio_keys:
        va = _attr(audio_a, k) if audio_a is not None else "?"
        vb = _attr(audio_b, k) if audio_b is not None else "?"
        flag = "  " if va == vb else " *"
        print(f"  {k:22s} A={va!r:>40s} B={vb!r:>40s}{flag}")

    print("\n--- feature extractor (weights NOT loaded) ---")
    for names in fe_keys:
        va = _attr(fe_a, *names) if fe_a is not None else "?"
        vb = _attr(fe_b, *names) if fe_b is not None else "?"
        label = "/".join(names)
        flag = "  " if va == vb else " *"
        print(f"  {label:22s} A={va!r:>40s} B={vb!r:>40s}{flag}")


# %% Level 3 (optional) - targeted probe
def _pick_probe_pairs(names, n_pairs=5, seed=0):
    """Pick ~`2*n_pairs` indices forming inter-genre pairs."""
    # Lazy import: works both in package mode and notebook mode.
    try:
        from .data_prep import parse_name
    except ImportError:
        from data_prep import parse_name
    labels = np.array([parse_name(str(n))[0] for n in names])
    genres = sorted(set(labels))
    rng = np.random.default_rng(seed)
    chosen = set()
    attempts = 0
    while len(chosen) < 2 * n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        g1, g2 = rng.choice(genres, size=2, replace=False)
        i = int(rng.choice(np.where(labels == g1)[0]))
        j = int(rng.choice(np.where(labels == g2)[0]))
        chosen.update((i, j))
    return sorted(chosen)


def probe_forward(models=("clap", "larger_clap_music"),
                  wav_dir=None, n_pairs=5, seed=0):
    """Run a targeted forward pass on a small probe set.

    Writes nothing to disk, loads one model at a time, never touches the
    embedding cache. `wav_dir` should come from `data_prep.ensure_wavs(...)`.
    """
    from pathlib import Path
    # Lazy import: works both in package mode and notebook mode.
    try:
        from .model_zoo import _EMBEDDERS, MODELS, load_model, unload_model
    except ImportError:
        from model_zoo import _EMBEDDERS, MODELS, load_model, unload_model

    if wav_dir is None:
        raise ValueError("pass wav_dir=... (result of ensure_wavs)")
    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files in {wav_dir}")
    all_names = [f.stem for f in wav_files]
    probe_idx = _pick_probe_pairs(all_names, n_pairs=n_pairs, seed=seed)
    probe_wavs = [wav_files[i] for i in probe_idx]

    out = {}
    for model_name in models:
        if model_name not in MODELS:
            print(f"[skip] unknown model {model_name}")
            continue
        kw = MODELS[model_name].get("model_kwargs") or {}
        label = model_name + (f" {kw}" if kw else "")
        print(f"[probe] {label} on {len(probe_wavs)} tracks...")
        handle = load_model(model_name)
        cfg = MODELS[model_name]["embed_cfg"]
        embed_fn = _EMBEDDERS[model_name]
        embs = np.stack([embed_fn(handle, w, cfg) for w in probe_wavs])
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        out[model_name] = ([w.stem for w in probe_wavs], embs @ embs.T)
        unload_model(model_name)
    return out


def probe_report(probe_out):
    """Print the summary table for a probe run."""
    print("\n=== probe (direct comparison on a small set) ===")
    names_ref = None
    for model, (names, S) in probe_out.items():
        if names_ref is None:
            names_ref = names
            print(f"  probe set ({len(names)} tracks): {names}")
        off = off_diagonal(S)
        print(f"  {model:22s} min={off.min():.3f} "
              f"mean={off.mean():.3f} max={off.max():.3f}")
    print("\nIf `larger_clap_music` stays crushed (>= 0.99) across clearly "
          "different genres while `clap` separates them, the issue is the "
          "checkpoint or the preprocessing, not the pipeline.")


# %% Pooling ablation (pooler vs mean_hidden)
def clap_pool_ablation(model_name="larger_clap_music", wav_dir=None,
                       n_tracks=12, seed=0):
    """Compare `pooler` vs `mean_hidden` poolings on a subset, in memory.

    Does not modify `MODELS` or the on-disk cache. Returns
    `{pool: (names, sim)}`.
    """
    from pathlib import Path
    # Lazy import: works both in package mode and notebook mode.
    try:
        from .model_zoo import MODELS, _EMBEDDERS, load_model
    except ImportError:
        from model_zoo import MODELS, _EMBEDDERS, load_model

    if model_name not in ("clap", "larger_clap_music"):
        raise ValueError(
            "clap_pool_ablation: only 'clap' or 'larger_clap_music' "
            f"supported (got {model_name!r})."
        )
    if wav_dir is None:
        raise ValueError("pass wav_dir=... (result of ensure_wavs)")

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files in {wav_dir}")

    rng = np.random.default_rng(seed)
    n = min(int(n_tracks), len(wav_files))
    idx = sorted(int(i) for i in rng.choice(len(wav_files), size=n,
                                             replace=False))
    wavs = [wav_files[i] for i in idx]

    handle = load_model(model_name)
    cfg = MODELS[model_name]["embed_cfg"]
    embed_fn = _EMBEDDERS[model_name]
    original_kw = dict(handle.get("model_kwargs") or {})

    out = {}
    try:
        for pool in ("pooler", "mean_hidden"):
            handle["model_kwargs"] = {**original_kw, "clap_pool": pool}
            embs = np.stack([embed_fn(handle, w, cfg) for w in wavs])
            embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
            out[pool] = ([w.stem for w in wavs], embs @ embs.T)
    finally:
        handle["model_kwargs"] = original_kw
    return out


def clap_pool_ablation_report(ablation_out):
    """Print the summary table for a pooling ablation."""
    print("\n=== CLAP pooling ablation (subset) ===")
    print(f"{'pool':12s} {'n':>3s} {'min':>8s} {'mean':>8s} "
          f"{'std':>8s} {'range':>8s}")
    for pool, (names, S) in ablation_out.items():
        off = off_diagonal(S)
        if off.size == 0:
            continue
        print(f"{pool:12s} {len(names):3d} {off.min():8.3f} "
              f"{off.mean():8.3f} {off.std():8.3f} "
              f"{off.max() - off.min():8.3f}")
    print("\nIf `mean_hidden` lowers the mean and widens `range` relative to "
          "`pooler`, the pooling head is the weak link. If both stay "
          "crushed, the collapse is in the encoder or the checkpoint.")
