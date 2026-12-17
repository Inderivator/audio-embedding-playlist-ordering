# %% [markdown]
# # Diagnostics `larger_clap_music`
#
# Trois niveaux, du moins cher au plus cher :
#
# 1. **Géométrie (instantané)** : lit uniquement la matrice de similarité
#    (`sim = E @ E.T`) déjà en cache. Aucun modèle chargé, aucun embedding
#    recalculé. Sert à diagnostiquer un effondrement de l'espace (sims
#    trop concentrées autour de 0.99, hubs, rang effectif très bas, gap
#    intra/inter-genre proche de 0).
#
# 2. **Diff de config CLAP (~5 s)** : compare les `config.json` de
#    `laion/clap-htsat-unfused` et `laion/larger_clap_music` via
#    `AutoConfig` + `ClapProcessor.from_pretrained`. Ces appels ne
#    téléchargent QUE des JSON + un tokenizer (quelques Mo), PAS les
#    poids. Révèle les hyperparamètres divergents (`enable_fusion`,
#    `nb_max_frames`, `hop_length`, `padding`, `truncation`, `fmin`/
#    `fmax`...) qui expliquent un effondrement avec le pipeline actuel.
#
# 3. **Probe / ablation ciblé(e) (optionnel)** : forward de quelques
#    morceaux choisies au hasard. Aucune sauvegarde disque.
#    - `probe_forward` : compare deux modèles sur les MÊMES morceaux.
#    - `clap_pool_ablation` : compare deux poolings (`pooler` vs
#      `mean_hidden`) sur le MÊME modèle, sans modifier `MODELS` ni le cache.
#
# Règle d'or : on ne recalcule JAMAIS le cache d'embeddings pour un
# diagnostic. Les fonctions ci-dessous n'écrivent rien sur disque et ne
# touchent pas au cache.

from __future__ import annotations

import numpy as np


__all__ = [
    # Niveau 1
    "similarity_stats", "similarity_stats_table",
    "hubness_scores", "hubness_table", "hubness_report",
    "degeneracy_report",
    "genre_similarity_matrix", "genre_separation_report",
    "run_all_instant",
    # Niveau 2
    "clap_config_diff",
    # Niveau 3 / ablation
    "probe_forward", "probe_report",
    "clap_pool_ablation", "clap_pool_ablation_report",
]


# %% Cellule 1 - Utilitaires
def off_diagonal(sim):
    """Vecteur des similitudes strictement off-diagonale (upper triangle)."""
    sim = np.asarray(sim)
    iu = np.triu_indices(len(sim), k=1)
    return sim[iu]


def _attr(obj, *names):
    """Renvoie le premier attribut existant parmi `names` (sinon None)."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


# %% Cellule 2 - Niveau 1 : distribution des similitudes (instantané)
def similarity_stats(sim):
    """Résumé statistique des sims off-diagonales."""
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
    """Tableau récap par modèle (instantané, aucun forward)."""
    if not results:
        print("(results vide)")
        return {}
    keys = ["min", "p05", "median", "p95", "max", "mean", "std", "range"]
    print("\n=== distribution des similitudes off-diagonale ===")
    print(f"{'modele':22s} " + " ".join(f"{k:>8s}" for k in keys))
    out = {}
    for name, r in results.items():
        s = similarity_stats(r["sim"])
        out[name] = s
        print(f"{name:22s} " + " ".join(f"{s[k]:8.3f}" for k in keys))
    print("\nLecture : 'range' très faible (< 0.02) + 'mean' très haut "
          "(> 0.95) => effondrement cosinus. 'coef_var' très bas confirme "
          "une distribution pathologiquement concentrée.")
    return out


# %% Cellule 3 - Niveau 1 : hubness (instantané)
def hubness_scores(sim, k=10):
    """Pour chaque morceau, nb d'autres morceaux dont il est kNN."""
    S = np.array(sim, dtype=float, copy=True)
    np.fill_diagonal(S, -np.inf)
    kk = min(int(k), len(S) - 1)
    if kk <= 0:
        return np.zeros(len(S), dtype=int)
    neigh = np.argsort(-S, axis=1)[:, :kk]
    return np.bincount(neigh.ravel(), minlength=len(S))


def hubness_table(results, k=10):
    """Récap hubness par modèle (instantané)."""
    if not results:
        return
    print(f"\n=== hubness @k={k} ===")
    print(f"{'modele':22s} {'mean':>6s} {'std':>6s} {'max':>5s}")
    for name, r in results.items():
        c = hubness_scores(r["sim"], k=k)
        print(f"{name:22s} {c.mean():6.2f} {c.std():6.2f} {c.max():5d}")
    print("\nLecture : 'max' très supérieur à 'mean' (ex. >5×mean) => "
          "quelques morceaux attirent TOUS les voisins. Indicateur "
          "d'effondrement caractéristique.")


def hubness_report(name, names, sim, k=10):
    """Détail d'un modèle : liste les principaux hubs."""
    counts = hubness_scores(sim, k=k)
    order = np.argsort(-counts)
    names = [str(n) for n in names]
    print(f"\n--- hubs de {name} (k={k}) ---")
    for i in order[:10]:
        if counts[i] == 0:
            break
        print(f"  {counts[i]:>4d}x  {names[i]}")
    return counts


# %% Cellule 4 - Niveau 1 : effondrement (rang effectif)
def _effective_rank_from_gram(G):
    """Rang effectif = exp(entropie des valeurs propres ≥ 0)."""
    w = np.linalg.eigvalsh(np.asarray(G, dtype=float))
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s <= 0:
        return 0.0
    p = w / s
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def degeneracy_report(results):
    """Rang effectif + part de la 1ère valeur propre (instantané)."""
    if not results:
        return
    print("\n=== effondrement / rang effectif ===")
    print(f"{'modele':22s} {'n':>4s} {'dim':>4s} "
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
    print("\nLecture :")
    print("  - `erank` = nb de dimensions effectives du Gram complet.")
    print("  - `erank_off` = après centrage (déviation vs vecteur moyen) ; "
          "s'effondre à ~1-3 si toutes les directions de variation sont "
          "quasi identiques.")
    print("  - `top1_eig` > 0.5 : une seule direction domine.")
    print("  - `|mean_emb|` proche de 1 : modèle qui projette tous les "
          "morceaux dans un cône étroit (effondrement). S'il est < 0.5, "
          "l'espace est sain.")


# %% Cellule 5 - Niveau 1 : séparation intra / inter-genre
def genre_similarity_matrix(names, sim):
    """Sim moyenne par couple de genres ; intra = off-diag du sous-bloc."""
    # Lazy import (avoids loading data_prep deps for pure-geometry probes).
    # Try relative first (package mode: `playlist_similarity.clap_diagnostics`),
    # fall back to flat import (notebook mode: src/playlist_similarity on
    # sys.path). Targeted `except ImportError`, never `except Exception`.
    try:
        from .data_prep import parse_name
    except ImportError:  # pragma: no cover - flat/notebook path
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
    """Gap intra vs inter par modèle (instantané)."""
    if not results:
        return
    print("\n=== séparation intra vs inter-genre ===")
    print(f"{'modele':22s} {'intra':>7s} {'inter':>7s} {'gap':>7s}")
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
            print(f"\n  matrice {name} (moyenne des sims par couple de "
                  "genres) :")
            print("  " + " " * 14 + " ".join(f"{g[:6]:>8s}" for g in genres))
            for i, gi in enumerate(genres):
                row = " ".join(f"{M[i, j]:8.3f}" for j in range(n))
                print(f"  {gi:14s} {row}")

    print("\nLecture : 'gap' ≈ 0 => pas de séparation intra/inter. "
          "'gap' > 0.05 => le modèle discrimine les genres.")
    return out


# %% Cellule 6 - Niveau 1 : tout-en-un
def run_all_instant(results, show_matrix=False):
    """Lance tous les diagnostics Niveau 1 (aucun forward, aucun cache touché)."""
    sims = similarity_stats_table(results)
    hubness_table(results)
    degeneracy_report(results)
    gen = genre_separation_report(results, show_matrix=show_matrix)
    return {"sim": sims, "genre": gen}


# %% Cellule 7 - Niveau 2 : diff de config CLAP (rapide, sans embeddings)
def clap_config_diff(model_a="laion/clap-htsat-unfused",
                     model_b="laion/larger_clap_music"):
    """Compare les configs HF des deux CLAP SANS charger les poids.

    `AutoConfig.from_pretrained` et `ClapProcessor.from_pretrained` ne
    téléchargent que les JSON de config et un tokenizer (quelques Mo).
    Aucun tenseur de poids n'est chargé ni exécuté ici.
    """
    from transformers import AutoConfig, ClapProcessor

    def _get_audio_cfg(mid):
        try:
            cfg = AutoConfig.from_pretrained(mid)
            return getattr(cfg, "audio_config", cfg)
        except Exception as e:
            print(f"  [AutoConfig FAIL pour {mid}] {e!r}")
            return None

    def _get_fe(mid):
        try:
            return ClapProcessor.from_pretrained(mid).feature_extractor
        except Exception as e:
            print(f"  [ClapProcessor FAIL pour {mid}] {e!r}")
            return None

    print("\n=== diff config CLAP ===")
    print(f"  modele A : {model_a}")
    print(f"  modele B : {model_b}")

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

    print("\n--- audio config (poids NON chargés) ---")
    for k in audio_keys:
        va = _attr(audio_a, k) if audio_a is not None else "?"
        vb = _attr(audio_b, k) if audio_b is not None else "?"
        flag = "  " if va == vb else " *"
        print(f"  {k:22s} A={va!r:>40s} B={vb!r:>40s}{flag}")

    print("\n--- feature extractor (poids NON chargés) ---")
    for names in fe_keys:
        va = _attr(fe_a, *names) if fe_a is not None else "?"
        vb = _attr(fe_b, *names) if fe_b is not None else "?"
        label = "/".join(names)
        flag = "  " if va == vb else " *"
        print(f"  {label:22s} A={va!r:>40s} B={vb!r:>40s}{flag}")

    print("\nLecture : les lignes marquées '*' sont les divergences "
          "suspectes. Si `enable_fusion`, `nb_max_frames`, `padding`, "
          "`truncation`, `hop_length` ou `feature_size` diffèrent, le "
          "pipeline d'embedding actuel n'alimente pas `larger_clap_music` "
          "comme son checkpoint l'attend.")


# %% Cellule 8 - Niveau 3 (optionnel) : probe ciblé
def _pick_probe_pairs(names, n_pairs=5, seed=0):
    """Choisit ~`2*n_pairs` indices formant des paires inter-genre."""
    # Lazy import (see `genre_similarity_matrix`): try relative first, fall
    # back to flat import for notebook mode.
    try:
        from .data_prep import parse_name
    except ImportError:  # pragma: no cover - flat/notebook path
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
    """Forward ciblé sur quelques morceaux (JAMAIS toute la playlist).

    - Ne sauvegarde RIEN sur disque.
    - Charge un seul modèle à la fois, décharge après.
    - Aucun impact sur le cache des embeddings.

    `wav_dir` s'obtient via `data_prep.ensure_wavs(...)`.
    """
    from pathlib import Path
    # Lazy import (avoids loading torch/transformers for pure-geometry probes).
    # Try relative first (package mode), fall back to flat import (notebook).
    try:
        from .model_zoo import _EMBEDDERS, MODELS, load_model, unload_model
    except ImportError:  # pragma: no cover - flat/notebook path
        from model_zoo import _EMBEDDERS, MODELS, load_model, unload_model

    if wav_dir is None:
        raise ValueError("passer wav_dir=... (résultat de ensure_wavs)")
    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Aucun WAV dans {wav_dir}")
    all_names = [f.stem for f in wav_files]
    probe_idx = _pick_probe_pairs(all_names, n_pairs=n_pairs, seed=seed)
    probe_wavs = [wav_files[i] for i in probe_idx]

    out = {}
    for model_name in models:
        if model_name not in MODELS:
            print(f"[skip] {model_name} inconnu")
            continue
        kw = MODELS[model_name].get("model_kwargs") or {}
        label = model_name + (f" {kw}" if kw else "")
        print(f"[probe] {label} sur {len(probe_wavs)} morceaux...")
        handle = load_model(model_name)
        cfg = MODELS[model_name]["embed_cfg"]
        embed_fn = _EMBEDDERS[model_name]
        embs = np.stack([embed_fn(handle, w, cfg) for w in probe_wavs])
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        out[model_name] = ([w.stem for w in probe_wavs], embs @ embs.T)
        unload_model(model_name)
    return out


def probe_report(probe_out):
    """Trace le tableau récap du probe."""
    print("\n=== probe (comparaison directe sur un jeu réduit) ===")
    names_ref = None
    for model, (names, S) in probe_out.items():
        if names_ref is None:
            names_ref = names
            print(f"  probe set ({len(names)} morceaux) : {names}")
        off = off_diagonal(S)
        print(f"  {model:22s} min={off.min():.3f} "
              f"mean={off.mean():.3f} max={off.max():.3f}")
    print("\nLecture : si `larger_clap_music` reste écrasé à >= 0.99 même "
          "sur des paires de genres très différents (ex. Rock vs City Pop) "
          "alors que `clap` distingue clairement, le problème est bien "
          "dans le checkpoint / le preprocessing, pas dans ton pipeline.")


# %% Cellule 9 - Ablation pooling CLAP (pooler vs mean_hidden)
def clap_pool_ablation(model_name="larger_clap_music", wav_dir=None,
                       n_tracks=12, seed=0):
    """Compare en mémoire `pooler` vs `mean_hidden` sur un sous-ensemble.

    - Ne modifie PAS `MODELS` durablement ni le cache disque.
    - Charge le modèle une seule fois, bascule `handle["model_kwargs"]` a la
      volee (cf. `model_zoo._embed_clap`), restaure en sortie.
    - Renvoie `{pool: (names, sim)}`.

    Idéal comme « étape 1 (~30 s) » : si `mean_hidden` ecrase moins les sims
    que `pooler`, la tete de pooling du checkpoint `larger_clap_music` est
    bien le maillon faible.
    """
    from pathlib import Path
    # Lazy import (see `probe_forward`): relative first, then flat fallback.
    try:
        from .model_zoo import MODELS, _EMBEDDERS, load_model
    except ImportError:  # pragma: no cover - flat/notebook path
        from model_zoo import MODELS, _EMBEDDERS, load_model

    if model_name not in ("clap", "larger_clap_music"):
        raise ValueError(
            "clap_pool_ablation : seulement 'clap' ou 'larger_clap_music' "
            f"(recu {model_name!r})."
        )
    if wav_dir is None:
        raise ValueError("passer wav_dir=... (résultat de ensure_wavs)")

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Aucun WAV dans {wav_dir}")

    rng = np.random.default_rng(seed)
    n = min(int(n_tracks), len(wav_files))
    idx = sorted(int(i) for i in rng.choice(len(wav_files), size=n, replace=False))
    wavs = [wav_files[i] for i in idx]

    handle = load_model(model_name)                 # poids charges une fois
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
    """Trace le tableau récap de `clap_pool_ablation`."""
    print("\n=== ablation pooling CLAP (sous-ensemble) ===")
    print(f"{'pool':12s} {'n':>3s} {'min':>8s} {'mean':>8s} "
          f"{'std':>8s} {'range':>8s}")
    for pool, (names, S) in ablation_out.items():
        off = off_diagonal(S)
        if off.size == 0:
            continue
        print(f"{pool:12s} {len(names):3d} {off.min():8.3f} "
              f"{off.mean():8.3f} {off.std():8.3f} "
              f"{off.max() - off.min():8.3f}")
    print("\nLecture : si `mean_hidden` fait baisser la moyenne et élargit "
          "`range` par rapport à `pooler`, la tête de pooling est bien le "
          "maillon faible. Si les deux restent écrasés (>0.99), le collapse "
          "est dans l'encodeur ou le checkpoint (pas dans le pooling) : "
          "changer de checkpoint ou accepter `larger_clap_music` comme "
          "réellement peu discriminant.")
