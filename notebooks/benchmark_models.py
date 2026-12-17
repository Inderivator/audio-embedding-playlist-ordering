# %% [markdown]
# # Embedding model benchmark
#
# Compares several models on the same playlist using the geometry metrics
# (cell 6-C) and the cosine heatmap / top-k views (cell 7).
#
# Supported playlists:
#   - labelled (`Playlist_Test`): genre subfolders, names as `genre__title`.
#   - unlabelled (`Party house`): flat, no `__`. No sequential metrics are
#     reported because the manual order is not ground truth.

# %% Cell 1 - Import bootstrap
# Locate the `playlist_similarity` package (under `src/`) and add its
# parent to `sys.path`. Works whether the script is run from the repo root,
# from `notebooks/`, or interactively.
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:
    _HERE = Path.cwd().resolve()


def _find_pkg_parent(start: Path):
    """Walk up from `start` and return the directory making
    `playlist_similarity` importable (its parent dir)."""
    for _c in (start, *start.parents):
        if (_c / "playlist_similarity" / "model_zoo.py").exists():
            return _c
        if (_c / "src" / "playlist_similarity" / "model_zoo.py").exists():
            return _c / "src"
    return None


_pkg_parent = _find_pkg_parent(_HERE) or _find_pkg_parent(Path.cwd())
if _pkg_parent is None:
    raise RuntimeError(
        "Could not locate the `playlist_similarity` package "
        "(searched for `playlist_similarity/model_zoo.py` or "
        f"`src/playlist_similarity/model_zoo.py` from {_HERE} and "
        f"{Path.cwd()})."
    )
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))
print(f"`playlist_similarity` package -> parent added to sys.path: "
      f"{_pkg_parent}")


# %% Cell 2 - Configuration
PLAYLIST_NAME = "Party house"
SUBDIRS = ()

MODELS_TO_TEST = ["clap"]

FORCE_RECOMPUTE = False
FREE_MODEL_AFTER_EMBED = True

# Centering + L2 renormalization is applied on top of the raw embeddings;
# the on-disk cache stays raw (no cache invalidation). Also drives
# diagnostics (cell 8) and layer sweep (cells 9-10).
USE_CENTERED_SIM = False

# Representation variant used by cells 7 and 7-B. Overrides
# `USE_CENTERED_SIM` when not None. Valid: None, "raw", "centered",
# "pca", "zca", "chunks_meank", "chunks_centered_meank", "chunks_maxsim",
# "chunks_centered_maxsim", "chunks_nointro_maxsim" (the chunks_* variants
# require cell 5-B). Cells 8 and 9 remain driven by `USE_CENTERED_SIM`.
SIM_VARIANT = None

# Similarity post-processing applied in cells 7 and 7-B only. Chain order:
# embeddings -> representation (SIM_VARIANT) -> sim -> post-processing.
# Valid: None, "none", "2a", "2a+2b", "2c", "2d", "2c+2b", "2b+2c", or a
# list of those. "2d" (alpha-QE) recomputes from raw embeddings and ignores
# any pca/zca/chunks representation. Hyperparameters (PP_*) are read from
# cell 6-C when it has run, otherwise defaults are used.
SIM_POSTPROC = None

# Fraction of top inter-chunk pairs used by the `chunks_*meank` variants:
# k = ceil(CHUNK_TOPK_R * m * n) on the (m x n) inter-chunk matrix.
CHUNK_TOPK_R = 0.1


# %% Cell 3 - Model registry check
from playlist_similarity import model_zoo
from playlist_similarity.model_zoo import available_models

_known = available_models()
print(f"model_zoo imported from : {Path(model_zoo.__file__).resolve()}")
print(f"Available models       : {_known}")

_unknown = [m for m in MODELS_TO_TEST if m not in _known]
if _unknown:
    raise RuntimeError(
        f"Model(s) missing from the registry: {_unknown}\n"
        f"Available: {_known}\n"
        f"Imported file: {Path(model_zoo.__file__).resolve()}\n"
        "Restart the kernel and re-run cells 1 -> 3."
    )


# %% Cell 4 - WAV preparation (idempotent)
from playlist_similarity.data_prep import ensure_wavs

wav_dir, run_tag = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
print(f"WAV dir  : {wav_dir}")
print(f"Run tag  : {run_tag}")


# %% Cell 5 - Embeddings + similarities (raw and centered), with cache
# A failure on one model does not stop the others.
from playlist_similarity.model_zoo import get_embeddings, get_embeddings_all_layers, unload_model
from playlist_similarity.benchmark_metrics import compute_sim, center_l2

# A non-None layer forces a specific layer via the multi-layer cache
# (cell 9). Leave empty until cell 9 has populated that cache for the
# model, otherwise `get_embeddings_all_layers` raises `KeyError` and the
# model is skipped.
MODEL_LAYERS = {
    # "mert_95m": 7,
    # "mert_330m": 10,
}

results = {}
failed = {}

for name in MODELS_TO_TEST:
    try:
        _layer = MODEL_LAYERS.get(name)
        if _layer is not None:
            _embs_by_layer, names, _ = get_embeddings_all_layers(
                name, wav_dir, run_tag, force=False)
            if _layer not in _embs_by_layer:
                raise KeyError(
                    f"layer {_layer} missing from {name}'s multi-layer cache "
                    f"(available: {sorted(_embs_by_layer)}); re-run cell 9 "
                    f"with force=True to populate it.")
            embeddings = _embs_by_layer[_layer]
        else:
            embeddings, names = get_embeddings(
                name, wav_dir, run_tag, force=FORCE_RECOMPUTE)
        results[name] = {
            "embeddings": embeddings,
            "names": names,
            "sim": compute_sim(embeddings),
            "sim_centered": compute_sim(center_l2(embeddings)),
            "layer": _layer,
        }
    except Exception as e:
        failed[name] = repr(e)
        print(f"[ERROR] {name}: {e}")
    finally:
        if FREE_MODEL_AFTER_EMBED:
            unload_model(name)

if failed:
    print("\nFailed models:")
    for k, v in failed.items():
        print(f"  - {k}: {v}")

if not results:
    raise RuntimeError("No model could produce embeddings.")


# %% Cell 5-B - Per-track chunks (separate cache, optional)
# Only useful for the `chunks_*` SIM_VARIANT options. The on-disk cache is
# separate from the mean-embedding cache. Models without a chunks extractor
# (currently `clap`, `larger_clap_music` expose one) are skipped.
from playlist_similarity.model_zoo import get_embeddings_with_chunks, unload_model
from playlist_similarity.benchmark_metrics import CHUNK_VARIANTS

CHUNKS_FORCE = False

chunks_loaded = []
for _name in list(results.keys()):
    try:
        _chunks, _embs_from_chunks, _names_from_chunks = (
            get_embeddings_with_chunks(
                _name, wav_dir, run_tag, force=CHUNKS_FORCE))
    except NotImplementedError as _e:
        print(f"[skip chunks] {_name}: {_e}")
        continue
    except Exception as _e:
        print(f"[ERROR chunks] {_name}: {_e!r}")
        continue
    finally:
        if FREE_MODEL_AFTER_EMBED:
            unload_model(_name)

    if list(_names_from_chunks) != list(results[_name]["names"]):
        print(f"[warn] track order differs for {_name} -> chunks ignored.")
        continue

    results[_name]["chunks"] = _chunks
    chunks_loaded.append(_name)
    _n_total = sum(int(c.shape[0]) for c in _chunks)
    print(f"  {_name}: {len(_chunks)} tracks, "
          f"{_n_total} chunks total "
          f"(avg {_n_total / max(1, len(_chunks)):.1f}/track)")

if chunks_loaded:
    print(f"\nModels with chunks: {chunks_loaded}")
    print(f"SIM_VARIANT now accepts: {tuple(CHUNK_VARIANTS)}")
else:
    print("\nNo chunks available. The chunks_* SIM_VARIANT options will fail "
          "in cells 7 and 7-B.")


# %% Cell 6 - Quality comparison: raw vs centered + L2 (auto mode)
# Labelled playlists  : kNN@1, kNN@5, AUC.
# Unlabelled playlists: no metrics (the manual order is not ground truth).
from playlist_similarity.benchmark_metrics import geometry_report

summary = {}
for name in results:
    r = results[name]
    summary[name] = {
        "raw": geometry_report(
            f"{name} (raw)", r["names"], r["sim"]),
        "centered": geometry_report(
            f"{name} (centered)", r["names"], r["sim_centered"]),
    }


def _layer_label(name):
    _lyr = results[name].get("layer")
    return "def." if _lyr is None else str(_lyr)


def _mode_of(name):
    return ("unlabeled" if "seq_corr" in summary[name]["raw"]
            else "genre")


def _columns(name):
    if _mode_of(name) == "unlabeled":
        return []
    return [("knn@1", "kNN@1"),
            ("knn@5", "kNN@5"),
            ("auc", "AUC")]


def _fmt(x, width=10, prec=3):
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return f"{'--':>{width}s}"
    if xv != xv:
        return f"{'--':>{width}s}"
    return f"{xv:>{width}.{prec}f}"


def _print_block(title, block):
    rows = []
    for name in results:
        cols = _columns(name)
        if not cols:
            continue
        r = results[name]
        head = "".join(f"{h:>10s}" for _, h in cols)
        row = "".join(_fmt(block[name][k]) for k, _ in cols)
        rows.append(f"{name:22s} {_layer_label(name):>5s} "
                    f"{r['embeddings'].shape[0]:4d} "
                    f"{r['embeddings'].shape[1]:4d} {head}{row}")
    if not rows:
        return False
    print(f"\n=== {title} ===")
    for row in rows:
        print(row)
    return True


_wrote_any = _print_block(
    "Comparison (raw)", {n: summary[n]["raw"] for n in results})
_wrote_any |= _print_block(
    "Comparison (centered + L2)",
    {n: summary[n]["centered"] for n in results})

if _wrote_any:
    print("\n=== Delta (centered - raw) ===")
    for name in results:
        cols = _columns(name)
        if not cols:
            continue
        a = summary[name]["raw"]
        b = summary[name]["centered"]
        head = "".join(f"{'d_' + h:>10s}" for _, h in cols)
        deltas = []
        for k, _ in cols:
            try:
                va = float(a.get(k, float("nan")))
                vb = float(b.get(k, float("nan")))
                deltas.append(vb - va)
            except (TypeError, ValueError):
                deltas.append(float("nan"))
        row = "".join(_fmt(d) for d in deltas)
        print(f"{name:22s} {_layer_label(name):>5s} {head}{row}")
else:
    print("\n=== No metrics to compare ===")
    print("Playlist without genre labels: the manual order is not ground")
    print("truth. Use cells 7 (heatmap + explorer) and 7-B (top pairs) to")
    print("judge by ear.")


# %% Cell 6-B - PCA / ZCA whitening (no embedding recomputation)
from playlist_similarity.benchmark_metrics import whitening_report

# PCA: None => min(n_tracks - 1, dim, 128), capping noise amplification.
WHITENING_N_COMPONENTS = None
WHITENING_W = 5

whitening_results = {}
for name in results:
    r = results[name]
    whitening_results[name] = whitening_report(
        name, r["embeddings"], r["names"],
        n_components=WHITENING_N_COMPONENTS, w=WHITENING_W)


# %% Cell 6-C - Similarity post-processing (local scaling / diffusion /
# k-reciprocal / alpha-QE)
from playlist_similarity.benchmark_metrics import compute_sim, center_l2, geometry_report
from playlist_similarity.graph_postprocess import (
    local_scaling, diffusion, k_reciprocal_rerank, alpha_qe,
)

# ---- Method hyperparameters ----
PP_LS_K        = 7
PP_DIFF_K      = 10
PP_DIFF_ALPHA  = 0.9
PP_KR_K1       = 20
PP_KR_K2       = 6
PP_KR_LAMBDA   = 0.3
PP_AQE_K       = 3
PP_AQE_ALPHA   = 3.0

# Representation of the input similarities (and baseline). None follows
# `USE_CENTERED_SIM`; "raw" / "centered" force a variant. All pipelines and
# the baseline flip together so comparisons stay coherent.
PP_BASE_VARIANT = None

# alpha-QE centering. None follows PP_BASE_VARIANT; True / False force it.
PP_AQE_CENTER = None

# ---- Resolve variant ----
_use_centered_pp = globals().get("USE_CENTERED_SIM", True)
if PP_BASE_VARIANT is None:
    _pp_variant = "centered" if _use_centered_pp else "raw"
else:
    _pp_variant = str(PP_BASE_VARIANT).lower()
if _pp_variant not in ("raw", "centered"):
    raise ValueError(
        f"Invalid PP_BASE_VARIANT: {PP_BASE_VARIANT!r} "
        "(expected: None, 'raw' or 'centered')")

if PP_AQE_CENTER is None:
    _pp_aqe_center = (_pp_variant == "centered")
else:
    _pp_aqe_center = bool(PP_AQE_CENTER)

_sim_key_pp = "sim_centered" if _pp_variant == "centered" else "sim"
print(f"post-processing on : {_pp_variant} (sim key = '{_sim_key_pp}')")
print(f"alpha-QE centering : {_pp_aqe_center}")


def _base_sim(r):
    return r[_sim_key_pp]


def _pp_base(r):
    return _base_sim(r)


def _pp_ls(r):
    return local_scaling(_base_sim(r), k=PP_LS_K)


def _pp_ls_diff(r):
    W = local_scaling(_base_sim(r), k=PP_LS_K)
    return diffusion(W, k=PP_DIFF_K, alpha=PP_DIFF_ALPHA)


def _pp_kr(r):
    return k_reciprocal_rerank(
        _base_sim(r),
        k1=PP_KR_K1, k2=PP_KR_K2, lambda_value=PP_KR_LAMBDA)


def _pp_aqe(r):
    E = r["embeddings"]
    if _pp_aqe_center:
        E = center_l2(E)
    E = alpha_qe(E, k=PP_AQE_K, alpha=PP_AQE_ALPHA)
    return compute_sim(E)


def _pp_kr_diff(r):
    W = k_reciprocal_rerank(
        _base_sim(r),
        k1=PP_KR_K1, k2=PP_KR_K2, lambda_value=PP_KR_LAMBDA)
    W = local_scaling(W, k=PP_LS_K)
    return diffusion(W, k=PP_DIFF_K, alpha=PP_DIFF_ALPHA)


def _pp_diff_kr(r):
    W = local_scaling(_base_sim(r), k=PP_LS_K)
    W = diffusion(W, k=PP_DIFF_K, alpha=PP_DIFF_ALPHA)
    return k_reciprocal_rerank(
        W, k1=PP_KR_K1, k2=PP_KR_K2, lambda_value=PP_KR_LAMBDA)


# The "baseline (centered)" label is kept for external scripts; its
# content mirrors the current `_pp_variant`.
_PIPELINES = {
    "baseline (centered)":   _pp_base,
    "2a   local scaling":    _pp_ls,
    "2a+2b  LS + diffusion": _pp_ls_diff,
    "2c   k-reciprocal":     _pp_kr,
    "2d   alpha-QE":         _pp_aqe,
    "2c+2b  KR + diffusion": _pp_kr_diff,
    "2b+2c  diffusion + KR": _pp_diff_kr,
}


pp_reports = {}
for _name, _r in results.items():
    pp_reports[_name] = {}
    for _label, _fn in _PIPELINES.items():
        try:
            _sim = _fn(_r)
        except Exception as _e:
            print(f"[{_name} / {_label}] failed: {_e!r}")
            pp_reports[_name][_label] = None
            continue
        pp_reports[_name][_label] = geometry_report(
            f"{_name} / {_label}", _r["names"], _sim)


def _pp_mode_of(rep):
    if rep is None:
        return "n/a"
    return "unlabeled" if "seq_corr" in rep else "genre"


def _pp_columns_for(mode):
    if mode == "genre":
        return [("knn@1", "kNN@1"),
                ("knn@5", "kNN@5"),
                ("auc", "AUC")]
    return []


def _pp_fmt(x, width=10, prec=3):
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return f"{'--':>{width}s}"
    if xv != xv:
        return f"{'--':>{width}s}"
    return f"{xv:>{width}.{prec}f}"


for _name in results:
    _mode = "n/a"
    for _label in _PIPELINES:
        if pp_reports[_name][_label] is not None:
            _mode = _pp_mode_of(pp_reports[_name][_label])
            break
    _cols = _pp_columns_for(_mode)
    if not _cols:
        if _mode == "unlabeled":
            print(f"\n=== {_name}: unlabelled playlist — no metrics "
                  f"to show ===")
            print("  -> judge by ear in cells 7 and 7-B.")
        else:
            print(f"\n=== {_name}: no usable metrics "
                  f"(all pipelines failed).")
        continue

    print(f"\n=== {_name} ({_mode}) - post-processing "
          f"[baseline={_pp_variant}] ===")
    _head = "".join(f"{h:>10s}" for _, h in _cols)
    print(f"{'pipeline':26s}{_head}")

    _base = pp_reports[_name].get("baseline (centered)")
    for _label in _PIPELINES:
        _rep = pp_reports[_name][_label]
        _row = "".join(
            _pp_fmt(None if _rep is None else _rep.get(k)) for k, _ in _cols)
        print(f"{_label:26s}{_row}")

    if _base is not None:
        print(f"{'  --- delta / baseline ---':26s}")
        for _label in _PIPELINES:
            if _label == "baseline (centered)":
                continue
            _rep = pp_reports[_name][_label]
            _row = ""
            for k, _ in _cols:
                if _rep is None:
                    _row += _pp_fmt(None)
                    continue
                try:
                    _a = float(_rep.get(k, float("nan")))
                    _b = float(_base.get(k, float("nan")))
                    _row += _pp_fmt(_a - _b)
                except (TypeError, ValueError):
                    _row += _pp_fmt(None)
            print(f"{'  d ' + _label:26s}{_row}")

print(f"\nNote: the baseline is the '{_pp_variant}' similarity "
      "(cf. PP_BASE_VARIANT; default follows USE_CENTERED_SIM).")
print("Pipeline composition:")
print("  2a -> 2b : local scaling then diffusion.")
print("  2c, 2d   : standalone.")
print("  2c+2b    : k-reciprocal, then re-local-scaling, then diffusion.")
print("  2b+2c    : local scaling, diffusion, then k-reciprocal.")
print("Hyperparameters are declared at the top of this cell (PP_*).")


# %% Cell 7 - Visual exploration (representation + post-processing)
# Widgets: model + reference + k slider. The heatmap sorts automatically
# (by genre if labels exist, otherwise natural numeric order); the sort is
# visual only and does not affect similarities.
from IPython.display import display, HTML
from playlist_similarity.benchmark_metrics import (
    build_explorer, get_sim_variant, compute_sim, center_l2,
    CHUNK_VARIANTS,
)
from playlist_similarity.graph_postprocess import (
    local_scaling, diffusion, k_reciprocal_rerank, alpha_qe,
)

# --- Resolve representation variant ---
_use_centered = globals().get("USE_CENTERED_SIM", True)
_variant = globals().get("SIM_VARIANT")
if _variant is None:
    _variant = "centered" if _use_centered else "raw"
_variant = str(_variant).lower()
_VALID_VARIANTS = ("raw", "centered", "pca", "zca") + tuple(CHUNK_VARIANTS)
if _variant not in _VALID_VARIANTS:
    raise ValueError(
        f"Invalid SIM_VARIANT: {_variant!r} "
        f"(expected: None, {_VALID_VARIANTS})")

# --- Resolve post-processing ---
_VALID_PP = {"none", "2a", "2a+2b", "2c", "2d", "2c+2b", "2b+2c"}
_pp_choice = globals().get("SIM_POSTPROC", None)
if _pp_choice is None:
    _pp_list = ["none"]
elif isinstance(_pp_choice, str):
    _pp_list = [_pp_choice.lower()]
elif isinstance(_pp_choice, (list, tuple)):
    _pp_list = [str(x).lower() for x in _pp_choice]
else:
    raise ValueError(
        f"Invalid SIM_POSTPROC: {_pp_choice!r} (expected: None, string, "
        f"or list among {sorted(_VALID_PP)})")
_bad = [x for x in _pp_list if x not in _VALID_PP]
if _bad:
    raise ValueError(
        f"SIM_POSTPROC contains unknown values: {_bad} "
        f"(allowed: {sorted(_VALID_PP)})")
if not _pp_list:
    _pp_list = ["none"]

print(f"representation  : {_variant}")
print(f"post-processing : {_pp_list}")
if "2d" in _pp_list and _variant not in ("raw", "centered"):
    print(f"[warn] pipeline 2d ignores SIM_VARIANT={_variant!r} "
          "(alpha-QE starts from raw embeddings).")

_n_components_sim = globals().get("WHITENING_N_COMPONENTS", None)
_chunk_topk_r = float(globals().get("CHUNK_TOPK_R", 0.1))


def _apply_postproc(_sim, _embs, kind):
    _LS_K = globals().get("PP_LS_K", 7)
    _D_K  = globals().get("PP_DIFF_K", 10)
    _D_A  = globals().get("PP_DIFF_ALPHA", 0.9)
    _K1   = globals().get("PP_KR_K1", 20)
    _K2   = globals().get("PP_KR_K2", 6)
    _KL   = globals().get("PP_KR_LAMBDA", 0.3)
    _AQ_K = globals().get("PP_AQE_K", 3)
    _AQ_A = globals().get("PP_AQE_ALPHA", 3.0)
    _AQ_C = globals().get("PP_AQE_CENTER", None)
    _rep  = globals().get("_variant", "raw")

    kind = str(kind).lower()
    if kind == "none":
        return _sim
    if kind == "2a":
        return local_scaling(_sim, k=_LS_K)
    if kind == "2a+2b":
        W = local_scaling(_sim, k=_LS_K)
        return diffusion(W, k=_D_K, alpha=_D_A)
    if kind == "2c":
        return k_reciprocal_rerank(_sim, k1=_K1, k2=_K2, lambda_value=_KL)
    if kind == "2d":
        _c = _AQ_C if _AQ_C is not None else (_rep == "centered")
        E = _embs
        if _c:
            E = center_l2(E)
        E = alpha_qe(E, k=_AQ_K, alpha=_AQ_A)
        return compute_sim(E)
    if kind == "2c+2b":
        W = k_reciprocal_rerank(_sim, k1=_K1, k2=_K2, lambda_value=_KL)
        W = local_scaling(W, k=_LS_K)
        return diffusion(W, k=_D_K, alpha=_D_A)
    if kind == "2b+2c":
        W = local_scaling(_sim, k=_LS_K)
        W = diffusion(W, k=_D_K, alpha=_D_A)
        return k_reciprocal_rerank(W, k1=_K1, k2=_K2, lambda_value=_KL)
    raise ValueError(f"unknown pipeline: {kind!r}")


def _resolve_variant_for_model(r, _variant):
    if _variant in CHUNK_VARIANTS and "chunks" not in r:
        print("[warn] model without chunks -> fallback 'raw' "
              "for this variant")
        return "raw", None
    return _variant, r.get("chunks")


# --- Base similarities (per model), in the chosen representation ---
_base_sims = {}
for _n, _r in results.items():
    _v_eff, _chunks_eff = _resolve_variant_for_model(_r, _variant)
    _base_sims[_n] = get_sim_variant(
        _r["embeddings"], _v_eff,
        n_components=_n_components_sim,
        chunks=_chunks_eff,
        chunks_topk_r=_chunk_topk_r,
    )

# --- Post-processed similarities (per pipeline and per model) ---
_sim_by_model_by_pp = {}
for _pp in _pp_list:
    _sim_by_model_by_pp[_pp] = {
        n: _apply_postproc(_base_sims[n], r["embeddings"], _pp)
        for n, r in results.items()
    }

# Cache key consumed by cell 7-B.
_sim_cache_key = (_variant, tuple(_pp_list), _chunk_topk_r)

# Historical alias for external scripts.
_first_pp = next((p for p in _pp_list if p != "none"), _pp_list[0])
_sim_by_model = _sim_by_model_by_pp[_first_pp]

if len(_pp_list) == 1:
    _explore = {
        n: {**r, "sim": _sim_by_model_by_pp[_pp_list[0]][n]}
        for n, r in results.items()
    }
    display(build_explorer(_explore))
else:
    for _pp in _pp_list:
        _label = "no post-processing" if _pp == "none" else _pp
        display(HTML(
            f"<h3 style='margin:1.2em 0 .3em 0;color:#4c72b0'>"
            f"post-processing: <code>{_label}</code></h3>"))
        _explore = {
            n: {**r, "sim": _sim_by_model_by_pp[_pp][n]}
            for n, r in results.items()
        }
        display(build_explorer(_explore))


# %% Cell 7-B - Top most-similar pairs (per model)
# Reuses `_sim_by_model_by_pp` from cell 7 when `_sim_cache_key` matches;
# otherwise recomputes locally with the same representation + post-processing.
from IPython.display import display, HTML
from playlist_similarity.benchmark_metrics import (
    get_sim_variant, compute_sim, center_l2, CHUNK_VARIANTS,
)
from playlist_similarity.graph_postprocess import (
    local_scaling, diffusion, k_reciprocal_rerank, alpha_qe,
)

TOPK_PAIRS = 25
TOPK_MODEL = None
TOPK_PLOT = True

# --- Resolve representation ---
_use_centered_top = globals().get("USE_CENTERED_SIM", True)
_variant_top = globals().get("SIM_VARIANT")
if _variant_top is None:
    _variant_top = "centered" if _use_centered_top else "raw"
_variant_top = str(_variant_top).lower()
_VALID_VARIANTS_TOP = ("raw", "centered", "pca", "zca") + tuple(CHUNK_VARIANTS)
if _variant_top not in _VALID_VARIANTS_TOP:
    raise ValueError(
        f"Invalid SIM_VARIANT: {_variant_top!r} "
        f"(expected: None, {_VALID_VARIANTS_TOP})")

# --- Resolve post-processing ---
_VALID_PP_TOP = {"none", "2a", "2a+2b", "2c", "2d", "2c+2b", "2b+2c"}
_pp_choice_top = globals().get("SIM_POSTPROC", None)
if _pp_choice_top is None:
    _pp_list_top = ["none"]
elif isinstance(_pp_choice_top, str):
    _pp_list_top = [_pp_choice_top.lower()]
elif isinstance(_pp_choice_top, (list, tuple)):
    _pp_list_top = [str(x).lower() for x in _pp_choice_top]
else:
    raise ValueError(f"Invalid SIM_POSTPROC: {_pp_choice_top!r}")
_bad = [x for x in _pp_list_top if x not in _VALID_PP_TOP]
if _bad:
    raise ValueError(
        f"SIM_POSTPROC contains unknown values: {_bad} "
        f"(allowed: {sorted(_VALID_PP_TOP)})")
if not _pp_list_top:
    _pp_list_top = ["none"]

_chunk_topk_r_top = float(globals().get("CHUNK_TOPK_R", 0.1))
_top_cache_key = (_variant_top, tuple(_pp_list_top), _chunk_topk_r_top)


# --- Reuse from cell 7 or recompute independently ---
_reuse = False
try:
    if _sim_cache_key == _top_cache_key:
        _sims_by_pp_top = _sim_by_model_by_pp
        _reuse = True
        print(f"top pairs: representation={_variant_top}, "
              f"post-processing={_pp_list_top} "
              "(sims reused from cell 7)")
    else:
        print("top pairs: SIM_VARIANT / SIM_POSTPROC / CHUNK_TOPK_R differ "
              "from cell 7 -> recomputing")
except NameError:
    print("top pairs: recomputing from embeddings (cell 7 not run)")

if not _reuse:
    def _pp_apply_top(_sim, _embs, kind):
        _LS_K = globals().get("PP_LS_K", 7)
        _D_K  = globals().get("PP_DIFF_K", 10)
        _D_A  = globals().get("PP_DIFF_ALPHA", 0.9)
        _K1   = globals().get("PP_KR_K1", 20)
        _K2   = globals().get("PP_KR_K2", 6)
        _KL   = globals().get("PP_KR_LAMBDA", 0.3)
        _AQ_K = globals().get("PP_AQE_K", 3)
        _AQ_A = globals().get("PP_AQE_ALPHA", 3.0)
        _AQ_C = globals().get("PP_AQE_CENTER", None)
        _rep  = globals().get("_variant_top", "raw")
        kind = str(kind).lower()
        if kind == "none":
            return _sim
        if kind == "2a":
            return local_scaling(_sim, k=_LS_K)
        if kind == "2a+2b":
            W = local_scaling(_sim, k=_LS_K)
            return diffusion(W, k=_D_K, alpha=_D_A)
        if kind == "2c":
            return k_reciprocal_rerank(_sim, k1=_K1, k2=_K2, lambda_value=_KL)
        if kind == "2d":
            _c = _AQ_C if _AQ_C is not None else (_rep == "centered")
            E = _embs
            if _c:
                E = center_l2(E)
            E = alpha_qe(E, k=_AQ_K, alpha=_AQ_A)
            return compute_sim(E)
        if kind == "2c+2b":
            W = k_reciprocal_rerank(_sim, k1=_K1, k2=_K2, lambda_value=_KL)
            W = local_scaling(W, k=_LS_K)
            return diffusion(W, k=_D_K, alpha=_D_A)
        if kind == "2b+2c":
            W = local_scaling(_sim, k=_LS_K)
            W = diffusion(W, k=_D_K, alpha=_D_A)
            return k_reciprocal_rerank(W, k1=_K1, k2=_K2, lambda_value=_KL)
        raise ValueError(f"unknown pipeline: {kind!r}")

    _n_components_top = globals().get("WHITENING_N_COMPONENTS", None)
    _base_top = {}
    for _n, _r in results.items():
        if _variant_top in CHUNK_VARIANTS and "chunks" not in _r:
            print(f"[warn] model {_n} without chunks -> fallback 'raw'")
            _v_eff2, _ch_eff2 = "raw", None
        else:
            _v_eff2, _ch_eff2 = _variant_top, _r.get("chunks")
        _base_top[_n] = get_sim_variant(
            _r["embeddings"], _v_eff2,
            n_components=_n_components_top,
            chunks=_ch_eff2,
            chunks_topk_r=_chunk_topk_r_top,
        )
    _sims_by_pp_top = {}
    for _pp in _pp_list_top:
        _sims_by_pp_top[_pp] = {
            n: _pp_apply_top(_base_top[n], r["embeddings"], _pp)
            for n, r in results.items()
        }


def _genre_of(name):
    s = str(name)
    return s.split("__", 1)[0] if "__" in s else None


def _detect_mode_top(names):
    for n in names:
        if _genre_of(n) is None:
            return "unlabeled"
    return "genre"


def _short(s, n=42):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "\u2026"


def _top_pairs(sim, names, topk):
    n = len(names)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((float(sim[i, j]), i, j))
    pairs.sort(key=lambda t: -t[0])
    return pairs[:topk]


_models_to_show = [TOPK_MODEL] if TOPK_MODEL else list(results.keys())

for _pp_cur in _pp_list_top:
    if len(_pp_list_top) > 1:
        _label = "no post-processing" if _pp_cur == "none" else _pp_cur
        display(HTML(
            f"<h3 style='margin:1.2em 0 .3em 0;color:#4c72b0'>"
            f"post-processing: <code>{_label}</code></h3>"))

    _sim_by_model_top = _sims_by_pp_top[_pp_cur]
    _pp_suffix = "" if _pp_cur == "none" else f" [pp={_pp_cur}]"
    _xlabel_tag = _variant_top + ("" if _pp_cur == "none" else f" + {_pp_cur}")

    for _name in _models_to_show:
        if _name not in results:
            print(f"[skip] model {_name!r} absent from `results`")
            continue
        _r = results[_name]
        _names = _r["names"]
        _sim = _sim_by_model_top[_name]
        _mode = _detect_mode_top(_names)
        _pairs = _top_pairs(_sim, _names, TOPK_PAIRS)

        print(f"\n=== {_name} ({_mode}) - top {TOPK_PAIRS} pairs"
              f"{_pp_suffix} ===")
        if _mode == "unlabeled":
            print(f"{'#':>3s} {'sim':>7s}  "
                  f"{'#i':>4s} {'#j':>4s}  track_i  /  track_j")
        else:
            print(f"{'#':>3s} {'sim':>7s} {'same':>4s}  "
                  f"{'#i':>4s} {'#j':>4s}  track_i  /  track_j")

        _same = 0
        for _rank, (_s, _i, _j) in enumerate(_pairs, 1):
            if _mode == "unlabeled":
                print(f"{_rank:3d} {_s:7.3f}  "
                      f"{_i:4d} {_j:4d}  {_names[_i]}  /  {_names[_j]}")
            else:
                _gi, _gj = _genre_of(_names[_i]), _genre_of(_names[_j])
                _ok = _gi == _gj
                _same += int(_ok)
                print(f"{_rank:3d} {_s:7.3f} "
                      f"{'yes' if _ok else 'no':>4s}  "
                      f"{_i:4d} {_j:4d}  {_names[_i]}  /  {_names[_j]}")

        if _mode == "genre" and _pairs:
            print(f"\nprecision@top{len(_pairs)} (same genre): "
                  f"{_same}/{len(_pairs)} = {_same / len(_pairs):.2f}")

        if TOPK_PLOT and _pairs:
            try:
                import matplotlib.pyplot as plt
                _labels = [_short(f"{_names[i]} / {_names[j]}")
                           for _, i, j in _pairs][::-1]
                _vals = [s for s, _, _ in _pairs][::-1]
                _fig, _ax = plt.subplots(
                    figsize=(8, max(3.0, 0.28 * len(_vals))))
                _ax.barh(range(len(_vals)), _vals,
                         color="#4c72b0", alpha=0.85)
                _ax.set_yticks(range(len(_vals)))
                _ax.set_yticklabels(_labels, fontsize=7)
                _ax.set_xlabel(f"similarity ({_xlabel_tag})")
                _ax.set_title(
                    f"{_name} - top {len(_vals)} similar pairs"
                    f"{_pp_suffix}")
                _ax.grid(axis="x", alpha=0.3)
                _fig.tight_layout()
                plt.show()
            except Exception as _e:
                print(f"[plot skip] {_e}")


# %% Cell 8 - Diagnostics (no embedding recomputation)
# Reads only the in-memory sims or reloads from the on-disk cache.
# Requires cells 4 and 5 to have run in the current kernel.
from playlist_similarity import clap_diagnostics as diag

from playlist_similarity.data_prep import ensure_wavs
from playlist_similarity.model_zoo import get_embeddings, cache_dir
from playlist_similarity.benchmark_metrics import compute_sim

# --- Config fallback for a fresh kernel ---
try:
    _playlist = PLAYLIST_NAME
    _subdirs = SUBDIRS
except NameError:
    _playlist = "Playlist_Test"
    _subdirs = ()
    print(f"config not found, fallback: {_playlist}, {_subdirs}")

try:
    _use_centered = USE_CENTERED_SIM
except NameError:
    _use_centered = True

# --- `results` from memory, otherwise from the on-disk cache ---
try:
    _results = results
    print(f"in-memory results: {list(_results)}")
except NameError:
    try:
        _models = MODELS_TO_TEST
    except NameError:
        _models = ["clap", "larger_clap_music", "mert_95m",
                   "mert_330m", "muq_large", "musicfm"]
        print(f"config not found, fallback models: {_models}")

    _wav_dir, _playlist_tag = ensure_wavs(_playlist, _subdirs)
    _results = {}
    for _name in _models:
        try:
            _emb, _names = get_embeddings(
                _name, _wav_dir, _playlist_tag, force=False)
            _results[_name] = {
                "embeddings": _emb,
                "names": _names,
                "sim": compute_sim(_emb),
                "sim_centered": compute_sim(center_l2(_emb)),
            }
        except Exception as _e:
            print(f"[skip] {_name}: {_e}")
    print(f"results loaded from cache: {list(_results)}")

    if not _results:
        print("\n[WARN] no embedding available — diagnostics impossible.")
        print("Action: run cells 4 then 5, THEN this cell.")

# Level-1 diagnostics aligned with USE_CENTERED_SIM.
_sim_key = "sim_centered" if _use_centered else "sim"
print(f"diagnostics on: {_sim_key}")
_diag_results = {
    n: {**r, "sim": r.get(_sim_key, r["sim"])} for n, r in _results.items()
}

# Level-1 diagnostics (instant):
# _diagnostics = diag.run_all_instant(_diag_results, show_matrix=True)

# Level-2 (optional, ~5 s, no weights loaded): CLAP config diff.
# diag.clap_config_diff()

_wav_dir, _ = ensure_wavs(_playlist, _subdirs)

# Step 1 (~30 s): pooling ablation on `larger_clap_music`
# (only meaningful on a labelled playlist).
# _ablation = diag.clap_pool_ablation(
#     model_name="larger_clap_music", wav_dir=_wav_dir, n_tracks=12)
# diag.clap_pool_ablation_report(_ablation)

# Step 2 (~2-3 min): probe over ~4 pairs / model.
# _probe = diag.probe_forward(
#     models=("clap", "larger_clap_music"),
#     wav_dir=_wav_dir, n_pairs=4)
# diag.probe_report(_probe)

print("\n[info] steps 1 & 2 (ablation / probe) are disabled by default.")
print("       Uncomment the block above to enable them "
      "(labelled playlist).")


# %% Cell 9 - Layer sweep (mert_95m / mert_330m / musicfm)
# Extracts all hidden layers in a single forward per track and caches them
# per layer; the multi-layer cache is independent from the `layer` field in
# `embed_cfg`.
# CLAP (HTSAT/Swin) is intentionally excluded: its hidden states are 4D per
# Swin stage with per-stage dims, which does not map cleanly to
# `audio_projection`. CLAP remains evaluated at its default layer in cells
# 5-7. `None` = all available layers.
from playlist_similarity.model_zoo import get_embeddings_all_layers, unload_model
from playlist_similarity.benchmark_metrics import sweep_layers_report, plot_sweep_layers

SWEEP_TARGETS = {
    "mert_95m": None,
    "mert_330m": None,
    "musicfm": [3, 6, 9, 12],   # bounded by default (per-layer fallback)
}

sweep_results = {}
for _name in SWEEP_TARGETS:
    try:
        _embs_by_layer, _sw_names, _sw_layers = get_embeddings_all_layers(
            _name, wav_dir, run_tag,
            force=False,
            layers=SWEEP_TARGETS[_name])
        sweep_results[_name] = sweep_layers_report(
            _name, _embs_by_layer, _sw_names,
            use_centered=USE_CENTERED_SIM)
    except Exception as _e:
        print(f"[sweep ERROR] {_name}: {_e}")
    finally:
        unload_model(_name)


# %% Cell 10 - Layer sweep visualisation (metrics vs layer)
# In unlabelled mode, these curves rely on sequential series and are
# therefore unreliable — read them with caution.
from playlist_similarity.benchmark_metrics import plot_sweep_layers

if "sweep_results" not in globals() or not sweep_results:
    print("[skip] run cell 9 first (sweep_results is empty).")
else:
    for _name, _res in sweep_results.items():
        plot_sweep_layers(_res, _name)
# %%
