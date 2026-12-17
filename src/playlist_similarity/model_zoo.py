# %% [markdown]
# # Model zoo
#
# Registry of audio embedding models with lazy loading and disk caching.
#
# Public API:
#   - `get_embeddings(model_name, wav_dir, playlist_tag, force=False)`
#   - `get_embeddings_with_chunks(model_name, wav_dir, playlist_tag, force=False)`
#   - `get_embeddings_all_layers(model_name, wav_dir, playlist_tag, force=False, layers=None)`
#
# Supported models: see `MODELS`.
# Cache layout: `data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]`.
#
# Platform notes:
#   - `transformers` must stay pinned `< 4.48`: newer versions break MuQ and
#     MusicFM (the AttentionInterface dispatch reads `_attn_implementation` on
#     `EasyDict` configs and leaves `hidden_states` unpopulated).
#   - MuQ loads only via the `muq` pip package (its HF `config.json` has no
#     `model_type` nor `auto_map`).
#   - MusicFM is not pip-installable: a local clone under `third_party/musicfm`
#     is required and auto-created on first use.

# %% Cell 1 - Imports
from __future__ import annotations

import gc
import importlib
import inspect
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

EMBED_ROOT = Path("data/embeddings")
EMBED_VERSION = 2  # bump to invalidate the cache after a logic change
CHUNKS_VERSION = 1


# %% Cell 2 - Model registry
# `embed_cfg` captures only parameters that change the produced embeddings,
# so changing metrics never invalidates the cache. Optional `model_kwargs`
# holds inference options that change embeddings without changing `embed_cfg`;
# they add a dedicated cache suffix.
MODELS = {
    "clap": {
        "model_id": "laion/clap-htsat-unfused",
        "embed_cfg": {"sr": 48000, "chunk_sec": 10.0, "pool": "mean"},
        "dim": 512,
    },
    "larger_clap_music": {
        "model_id": "laion/larger_clap_music",
        "embed_cfg": {"sr": 48000, "chunk_sec": 10.0, "pool": "mean"},
        "dim": 512,
    },
    "mert_95m": {
        "model_id": "m-a-p/MERT-v1-95M",
        "embed_cfg": {"sr": 24000, "chunk_sec": 10.0, "layer": -1, "pool": "mean"},
        "dim": 768,
    },
    "mert_330m": {
        "model_id": "m-a-p/MERT-v1-330M",
        "embed_cfg": {"sr": 24000, "chunk_sec": 10.0, "layer": -1, "pool": "mean"},
        "dim": 1024,
    },
    "muq_large": {
        "model_id": "OpenMuQ/MuQ-large-msd-iter",
        "embed_cfg": {"sr": 24000, "chunk_sec": 30.0, "layer": -1, "pool": "mean"},
        "dim": 1024,
    },
    "musicfm": {
        "model_id": "minzwon/MusicFM",
        "embed_cfg": {"sr": 24000, "chunk_sec": 30.0, "layer": 10, "pool": "mean"},
        "dim": 1024,
    },
}


def available_models():
    return list(MODELS)


# %% Cell 3 - Lazy model loading (one `from_pretrained` forward per model)
_LOADED = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_clap(model_id):
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(model_id).to(_device()).eval()
    processor = ClapProcessor.from_pretrained(model_id)
    return {"model": model, "processor": processor}


def _load_hf_auto(model_id):
    """Generic transformers loader (MERT) via `AutoModel` and
    `Wav2Vec2FeatureExtractor`."""
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    model = (
        AutoModel.from_pretrained(model_id, trust_remote_code=True)
        .to(_device())
        .eval()
    )
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        model_id, trust_remote_code=True
    )
    return {"model": model, "processor": processor}


def _load_via_auto_map(model_id):
    """Load a custom model by reading its `auto_map` directly.

    Used when `AutoModel.from_pretrained` fails because the HF `config.json`
    exposes the model class under a key other than `AutoModel` (e.g.,
    `AutoModelForAudioXVector`). Does NOT help for MuQ (its config has neither
    `model_type` nor `auto_map`).
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    auto_map = getattr(config, "auto_map", None) or {}
    keys = [k for k in auto_map if str(k).startswith("AutoModel")]
    if "AutoModel" in keys:
        keys = ["AutoModel"] + [k for k in keys if k != "AutoModel"]

    errors = []
    for key in keys:
        try:
            cls = get_class_from_dynamic_module(auto_map[key], model_id)
            return cls.from_pretrained(model_id)
        except Exception as e:
            errors.append(f"{key}: {e!r}")
    detail = "\n".join(errors) if errors else f"auto_map = {list(auto_map)}"
    raise RuntimeError(
        f"No usable model class via auto_map for {model_id}:\n{detail}"
    )


def _patch_easydict_attn():
    """Provide `_attn_implementation` on `EasyDict` configs (transformers >= 4.48).

    The `AttentionInterface` dispatch reads `config._attn_implementation` on
    any config, including the `EasyDict` used by MuQ's custom code. Returns
    'eager' as a fallback. Idempotent.
    """
    try:
        from easydict import EasyDict
    except ImportError:
        return

    if getattr(EasyDict, "_playlist_attn_patched", False):
        return

    # Some `easydict` versions do not expose `__getattr__` as a class attribute.
    orig_getattr = getattr(EasyDict, "__getattr__", None)

    def _getattr(self, name):
        if name == "_attn_implementation":
            try:
                return self[name]
            except KeyError:
                return "eager"
        if orig_getattr is not None:
            return orig_getattr(self, name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )

    EasyDict.__getattr__ = _getattr
    EasyDict._playlist_attn_patched = True


def _load_muq(model_id):
    """Load MuQ through the `muq` pip package (only viable path).

    The OpenMuQ/MuQ-large-msd-iter `config.json` has neither `model_type` nor
    `auto_map`, so `AutoModel`/`AutoConfig`/`_load_via_auto_map` all fail
    with "Unrecognized model ... Should have a `model_type` key".
    """
    _patch_easydict_attn()
    errors = []

    try:
        from muq import MuQ
        model = MuQ.from_pretrained(model_id).to(_device()).eval()
        processor = _load_muq_processor(model_id)
        print("  [muq] loaded via the pip package")
        return {"model": model, "processor": processor}
    except Exception as e:
        errors.append(f"pip muq: {e!r}")

    detail = "\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(
        f"Could not load MuQ ({model_id}). Attempts:\n{detail}\n"
        "Check:\n"
        "  python -c \"from muq import MuQ; print(MuQ)\"\n"
        "  pip install -U muq  (requires network)\n"
    )


def _load_muq_processor(model_id):
    """Return a processor, or None if none is available.

    No mandatory dependency: if all attempts fail, `_embed_muq` falls back to
    manual zero-mean/unit-variance normalization (sufficient for MuQ, a
    wav2vec2-like model). In practice the `muq` package publishes `MuQ` but
    not `MuQProcessor`, and the HF repo has no usable
    `preprocessor_config.json`, so this often returns None.
    """
    try:
        from muq import MuQProcessor
        return MuQProcessor.from_pretrained(model_id)
    except Exception:
        pass

    try:
        from transformers import AutoFeatureExtractor
        return AutoFeatureExtractor.from_pretrained(
            model_id, trust_remote_code=True)
    except Exception:
        pass

    try:
        from transformers import Wav2Vec2FeatureExtractor
        return Wav2Vec2FeatureExtractor.from_pretrained(
            model_id, trust_remote_code=True)
    except Exception:
        pass

    print("  [muq] no usable processor -> manual normalization.")
    return None


def _musicfm_candidates():
    """Directories where a local `musicfm` clone might live."""
    roots = [Path.cwd()]
    try:
        here = Path(__file__).resolve().parent
        roots.extend([here, here.parent])
    except NameError:
        pass

    out, seen = [], set()
    for root in roots:
        for cand in (root / "third_party" / "musicfm", root / "musicfm"):
            key = str(cand)
            if cand.is_dir() and key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def _clone_musicfm():
    """Clone https://github.com/minzwon/musicfm into `third_party/musicfm`.

    The repo has neither `setup.py` nor `pyproject.toml`: `pip install git+...`
    cannot work. We clone locally and install the pure-Python `einops`
    dependency. `torchaudio` must be installed manually to match the installed
    `torch` version.
    """
    import subprocess

    try:
        project_root = Path(__file__).resolve().parent.parent
    except NameError:
        project_root = Path.cwd()
    target = project_root / "third_party" / "musicfm"

    if target.is_dir():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"MusicFM not found: auto-cloning into {target} ...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/minzwon/musicfm.git", str(target)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except Exception as e:
        print(f"  -> auto-clone failed: {e}")
        return None

    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "einops"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        print("  -> 'einops' dependency installed.")
    except Exception as e:
        print(f"  -> 'einops' install failed ({e}); "
              "install it manually if the import fails.")
    return target


def _import_musicfm():
    """Import `MusicFM25Hz` from a local clone of `minzwon/musicfm`.

    The repo has two layouts depending on the commit:
    - old  : `musicfm/model/musicfm_25hz.py` (sub-package `musicfm`)
    - flat : `model/musicfm_25hz.py`         (current layout)
    """
    candidates = list(_musicfm_candidates())
    if not candidates:
        cloned = _clone_musicfm()
        if cloned is not None:
            candidates = [cloned]

    combos = [(None, "musicfm.model.musicfm_25hz")]
    for repo in candidates:
        combos += [
            (str(repo),        "model.musicfm_25hz"),
            (str(repo),        "musicfm.model.musicfm_25hz"),
            (str(repo.parent), "musicfm.model.musicfm_25hz"),
        ]

    last_err = None
    for path, modname in combos:
        # Clean partial imports so previous attempts do not pollute the next.
        for key in list(sys.modules):
            if key == "musicfm" or key.startswith(("musicfm.", "model.", "modules.")):
                del sys.modules[key]
        if path is not None and path not in sys.path:
            sys.path.insert(0, path)
        try:
            mod = importlib.import_module(modname)
            print(f"[musicfm] imported {modname!r} (sys.path={path!r})")
            return mod.MusicFM25Hz
        except (ImportError, ModuleNotFoundError) as e:
            last_err = e

    detail = "\n".join(f"  - {m} (path={p})" for p, m in combos)
    raise ImportError(
        "MusicFM not found. The minzwon/musicfm repo is FLAT (model/ and "
        "modules/ at the root). Attempts:\n"
        f"{detail}\n"
        f"Last error: {last_err!r}\n"
        "Check:\n"
        "  dir third_party\\musicfm\\model\\musicfm_25hz.py\n"
        "  pip show torchaudio einops\n"
    ) from last_err


def _load_musicfm(model_id):
    """Load MusicFM weights/stats from HF and code from the local clone."""
    MusicFM25Hz = _import_musicfm()
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(repo_id=model_id, filename="pretrained_msd.pt")
    stat_path = hf_hub_download(repo_id=model_id, filename="msd_stats.json")
    model = (
        MusicFM25Hz(
            is_flash=False,
            stat_path=stat_path,
            model_path=model_path,
        )
        .to(_device())
        .eval()
    )
    return {"model": model}


_LOADERS = {
    "clap": _load_clap,
    "larger_clap_music": _load_clap,
    "mert_95m": _load_hf_auto,
    "mert_330m": _load_hf_auto,
    "muq_large": _load_muq,
    "musicfm": _load_musicfm,
}


def load_model(name):
    """Load (once) and return the model handle.

    `handle["model_kwargs"]` is (re)injected from `MODELS[name]["model_kwargs"]`
    on every call, so an inference option (e.g. `clap_pool`) can be toggled
    between calls without reloading weights.
    """
    if name not in MODELS:
        raise KeyError(
            f"Unknown model: {name!r}. Available: {available_models()}"
        )

    model_kwargs = dict(MODELS[name].get("model_kwargs") or {})

    if name in _LOADED:
        _LOADED[name]["model_kwargs"] = model_kwargs
        return _LOADED[name]

    print(f"Loading {name} ({MODELS[name]['model_id']})...")
    handle = _LOADERS[name](MODELS[name]["model_id"])
    handle["model_kwargs"] = model_kwargs
    _LOADED[name] = handle
    print(f"  -> {name} loaded on {_device()}.")
    return handle


def unload_model(name):
    """Free a loaded model (RAM and VRAM) between successive models."""
    if name in _LOADED:
        del _LOADED[name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# %% Cell 4 - Per-model embedders
def _to_audio_vector(out):
    """Extract a `(batch, dim)` tensor from `get_audio_features` output."""
    if torch.is_tensor(out):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    raise TypeError(
        "Unexpected get_audio_features output: "
        f"{type(out)} (no usable pooler_output)."
    )


def _iter_chunks(y, chunk_len, pad=False, min_tail=None):
    """Split `y` into chunks of `chunk_len` samples.

    `min_tail`: if the last chunk is shorter than this many samples, drop it
    (a too-short tail would crash wav2vec2-like feature extractors).
    """
    if len(y) <= chunk_len:
        c = y
        if pad and len(c) < chunk_len:
            c = np.pad(c, (0, chunk_len - len(c)), mode="constant")
        return [c]
    chunks = [y[i:i + chunk_len] for i in range(0, len(y), chunk_len)]
    if min_tail is not None and len(chunks) > 1 and len(chunks[-1]) < min_tail:
        chunks.pop()
    if pad and len(chunks[-1]) < chunk_len:
        chunks[-1] = np.pad(
            chunks[-1], (0, chunk_len - len(chunks[-1])), mode="constant")
    return chunks


_CLAP_POOLS = ("pooler", "mean_hidden")


def _clap_projection_in_features(model):
    """Expected input dim of `model.audio_projection` (None if unknown)."""
    proj = getattr(model, "audio_projection", None)
    if proj is None:
        return None
    for chain in (("projection", "in_features"), ("in_features",)):
        obj = proj
        for attr in chain:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, int):
            return obj
    cfg = getattr(model, "config", None)
    if cfg is not None:
        hidden = getattr(getattr(cfg, "audio_config", cfg), "hidden_size", None)
        if isinstance(hidden, int):
            return hidden
    return None


def _clap_mean_4d(t, channel_dim):
    """Reduce `(B, C, H, W)` or `(B, H, W, C)` to `(B, C)` by spatial mean."""
    if t.dim() != 4:
        raise ValueError(
            f"_clap_mean_4d expects a 4D tensor, got {t.dim()}D "
            f"(shape={tuple(t.shape)})."
        )
    _, d1, _, d3 = t.shape
    if channel_dim is not None:
        if d1 == channel_dim and d3 != channel_dim:
            return t.mean(dim=(2, 3))
        if d3 == channel_dim and d1 != channel_dim:
            return t.mean(dim=(1, 2))
    cand_first = t.mean(dim=(2, 3))
    cand_last = t.mean(dim=(1, 2))
    if channel_dim is not None:
        if cand_first.shape[-1] == channel_dim:
            return cand_first
        if cand_last.shape[-1] == channel_dim:
            return cand_last
    return cand_first


def _clap_hidden_to_2d(audio_out, channel_dim=None):
    """Reduce `ClapAudioModel` output to `(B, D)` by mean-pool.

    Prefers `hidden_states[-1]` (4D, internal, before HTSAT pooling), which is
    what differentiates `mean_hidden` from `pooler`. Falls back to
    `last_hidden_state` (already pooled by HTSAT -> 2D for the unfused model).
    """
    hs = getattr(audio_out, "hidden_states", None)
    lhs = getattr(audio_out, "last_hidden_state", None)

    for cand in (hs[-1] if hs else None, lhs):
        if not torch.is_tensor(cand):
            continue
        if cand.dim() == 2:
            return cand
        if cand.dim() == 3:
            return cand.mean(dim=1)
        if cand.dim() == 4:
            return _clap_mean_4d(cand, channel_dim)

    raise RuntimeError(
        "clap_pool='mean_hidden': cannot reduce `ClapAudioModel` output. "
        f"last_hidden_state={getattr(lhs, 'shape', None)}, "
        f"hidden_states[-1]={hs[-1].shape if hs else None}"
    )


def _clap_pool_mean_hidden(model, inputs):
    """Alternative to `pooler_output` for CLAP (mean of hidden states).

    For HTSAT, `hidden_states[-1]` is 4D: mean over spatial dims while keeping
    the channel, then project via `audio_projection`. Raises if the resulting
    channel does not match the expected input.
    """
    audio_model = getattr(model, "audio_model", None)
    if audio_model is None:
        raise RuntimeError(
            "clap_pool='mean_hidden': `model.audio_model` not found on "
            f"{type(model).__name__}."
        )
    audio_out = audio_model(**inputs, output_hidden_states=True)
    channel_dim = _clap_projection_in_features(model)
    pooled = _clap_hidden_to_2d(audio_out, channel_dim)

    proj = getattr(model, "audio_projection", None)
    if proj is not None:
        if channel_dim is not None and pooled.shape[-1] != channel_dim:
            raise RuntimeError(
                "clap_pool='mean_hidden': pooled dim "
                f"{pooled.shape[-1]} incompatible with `audio_projection` "
                f"(in_features={channel_dim}). The chosen hidden state does "
                "not feed the same head as the pooler."
            )
        pooled = proj(pooled)
    return pooled


def _embed_clap_chunks(handle, path, cfg):
    """Return per-chunk vectors (list of `(dim,)` arrays) from one track.

    Each chunk is returned NON-L2-normalized (raw pooling output), matching
    what `_embed_clap` averages over.
    """
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    pool_mode = str(
        (handle.get("model_kwargs") or {}).get("clap_pool", "pooler")
    ).lower()
    if pool_mode not in _CLAP_POOLS:
        raise ValueError(
            f"Unknown clap_pool: {pool_mode!r} "
            f"(expected: {' / '.join(_CLAP_POOLS)})."
        )

    chunks = []
    for c in _iter_chunks(y, chunk_len, pad=False):
        inputs = processor(audios=c, sampling_rate=sr,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            if pool_mode == "mean_hidden":
                vec = _clap_pool_mean_hidden(model, inputs)
            else:
                vec = _to_audio_vector(model.get_audio_features(**inputs))
        chunks.append(vec.cpu().numpy()[0])
    return chunks


def _embed_clap(handle, path, cfg):
    """Mean of per-chunk embeddings (historical behavior)."""
    chunks = _embed_clap_chunks(handle, path, cfg)
    return np.mean(chunks, axis=0)


def _model_input_arg(model):
    """Detect the name of the audio parameter of `model.forward`.

    `Wav2Vec2FeatureExtractor` returns `input_values`, but some custom models
    expect `x` (e.g. MuQ). Returns None if undetermined.
    """
    try:
        sig = inspect.signature(model.forward)
        skip = {"self", "output_hidden_states", "return_dict",
                "padding_mask", "attention_mask", "mask_time_indices"}
        for pname, p in sig.parameters.items():
            if pname in skip:
                continue
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                return pname
    except (ValueError, TypeError):
        pass
    return None


def _embed_hidden_states(handle, path, cfg, pad, min_tail=None):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", -1))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    input_arg = _model_input_arg(model)

    embs = []
    for c in _iter_chunks(y, chunk_len, pad=pad, min_tail=min_tail):
        inputs = processor(c, sampling_rate=sr, return_tensors="pt").to(device)
        if (input_arg and input_arg != "input_values"
                and "input_values" in inputs):
            inputs = dict(inputs)
            inputs[input_arg] = inputs.pop("input_values")
        with torch.no_grad():
            try:
                out = model(**inputs, output_hidden_states=True)
            except (TypeError, ValueError, AttributeError, KeyError):
                out = model(**inputs)

        vec = _select_hidden(out, layer)
        embs.append(vec.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _select_hidden(out, layer):
    """Reduce a model output to a `(1, T, D)` tensor."""
    if torch.is_tensor(out):
        return out
    hs = getattr(out, "hidden_states", None)
    if hs is not None:
        idx = layer if -len(hs) <= layer < len(hs) else len(hs) - 1
        return hs[idx]
    lhs = getattr(out, "last_hidden_state", None)
    if lhs is not None:
        if layer not in (-1, None):
            print(f"  [warn] hidden_states unavailable; layer {layer} ignored.")
        return lhs
    if isinstance(out, dict):
        for k in ("hidden_states", "last_hidden_state", "x"):
            if k in out and out[k] is not None:
                return _select_hidden(out[k], layer)
        vals = list(out.values())
        idx = layer if 0 <= layer < len(vals) else len(vals) - 1
        return _select_hidden(vals[idx], layer)
    if isinstance(out, (tuple, list)):
        idx = layer if 0 <= layer < len(out) else len(out) - 1
        return _select_hidden(out[idx], layer)
    raise TypeError(
        f"Model output {type(out)} has neither `hidden_states` nor "
        "`last_hidden_state`: embedding impossible."
    )


def _embed_mert(handle, path, cfg):
    # 1 s = 24 000 samples, larger than any wav2vec2 feature-extractor kernel.
    return _embed_hidden_states(handle, path, cfg, pad=True,
                                min_tail=int(cfg["sr"] * 1.0))


def _embed_muq(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", -1))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    model = handle["model"]
    processor = handle.get("processor")
    device = _device()

    embs = []
    for c in _iter_chunks(y, chunk_len, pad=True, min_tail=int(sr * 1.0)):
        if processor is not None:
            try:
                inputs = processor(c, sampling_rate=sr, return_tensors="pt")
                # Take the first tensor (input_values / input_features) and
                # pass it positionally: `MuQ.forward` does not accept
                # `input_values` or `x` as kwargs across all versions.
                x = next(iter(inputs.values())).to(device)
            except Exception:
                x = None
        else:
            x = None

        if x is None:
            cc = c.astype(np.float32)
            cc = (cc - cc.mean()) / (cc.std() + 1e-7)
            x = torch.from_numpy(cc).float().unsqueeze(0).to(device)

        with torch.no_grad():
            out = _call_muq_forward(model, x)

        vec = _select_hidden(out, layer)
        embs.append(vec.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _call_muq_forward(model, x):
    """Try the various conventions accepted by `MuQ.forward` across versions.

    Positional `x` first, then the `input_values` kwarg.
    """
    attempts = (
        lambda: model(x, output_hidden_states=True),
        lambda: model(x),
        lambda: model(input_values=x),
    )
    last_err = None
    for fn in attempts:
        try:
            return fn()
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            last_err = e
    raise RuntimeError(
        "MuQ: no forward call succeeded. "
        f"Last error: {last_err!r}"
    )


def _embed_musicfm(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", 10))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    model = handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len, pad=True,
                          min_tail=int(cfg["sr"] * 1.0)):
        x = torch.from_numpy(c).float().unsqueeze(0).to(device)
        with torch.no_grad():  # required, otherwise grad -> .numpy() fails
            hidden = _musicfm_features(model, x, layer)
        if hidden.dim() == 3:
            hidden = hidden.mean(dim=1)
        elif hidden.dim() != 2:
            raise TypeError(
                f"MusicFM: output of dim {hidden.dim()} "
                f"(shape={tuple(hidden.shape)}) - expected 2D or 3D.")
        embs.append(hidden.detach().cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _musicfm_features(model, x, layer):
    """Extract a `(B, T, D)` or `(B, D)` tensor from `MusicFM25Hz`.

    Attempt order:
      1. `get_latent(x, layer=...)` - official entry point.
      2. `get_latent(x)`.
      3. `forward(x, output_hidden_states=True)` - may fail on some clones
         because `forward` does not propagate `output_hidden_states` to
         `get_latent` and then indexes a missing key.
      4. `forward(x)` and `get_predictions(x)`.

    `get_mse` is skipped: it is the training loss (RVQ) and requires
    `quantizer_melspec_2048` which is not initialized here.
    """
    attempts = (
        ("get_latent(x, layer=...)", lambda: model.get_latent(x, layer=layer)),
        ("get_latent(x)", lambda: model.get_latent(x)),
        ("forward(x, output_hidden_states=True)",
         lambda: model(x, output_hidden_states=True)),
        ("forward(x)", lambda: model(x)),
        ("get_predictions(x)", lambda: model.get_predictions(x)),
    )

    last_err = None
    for _, call in attempts:
        try:
            out = call()
        except Exception as e:
            last_err = e
            continue
        try:
            return _musicfm_to_tensor(out, layer)
        except Exception as e:
            last_err = e
            continue

    methods = [m for m in dir(model)
               if not m.startswith("_") and callable(getattr(model, m, None))]
    raise RuntimeError(
        "MusicFM: no extraction method succeeded. "
        f"Available methods on the model: {methods}\n"
        f"Last error: {last_err!r}"
    )


def _musicfm_to_tensor(out, layer):
    """Reduce a MusicFM output to a 2D or 3D tensor.

    Order: typed ModelOutput attributes, then dict-like access, then
    tuples/lists. This ensures a HF `ModelOutput` (an `OrderedDict` subclass)
    is handled via its typed attributes before the dict branch.
    """
    if torch.is_tensor(out):
        return out

    hs = getattr(out, "hidden_states", None)
    if hs is not None and not isinstance(hs, (str, bytes)):
        idx = layer if -len(hs) <= layer < len(hs) else len(hs) - 1
        return _musicfm_to_tensor(hs[idx], layer)
    lhs = getattr(out, "last_hidden_state", None)
    if lhs is not None:
        return _musicfm_to_tensor(lhs, layer)

    if isinstance(out, dict):
        for k in ("embeddings", "features", "latent", "mse", "x",
                  "hidden_states", "last_hidden_state"):
            v = out.get(k)
            if v is not None:
                return _musicfm_to_tensor(v, layer)
        vals = list(out.values())
        if not vals:
            raise TypeError("MusicFM: empty dict.")
        tensor_vals = [v for v in vals if torch.is_tensor(v) and v.dim() >= 2]
        if tensor_vals:
            return _musicfm_to_tensor(tensor_vals[-1], layer)
        idx = layer if 0 <= layer < len(vals) else len(vals) - 1
        return _musicfm_to_tensor(vals[idx], layer)

    if isinstance(out, (tuple, list)):
        if not out:
            raise TypeError("MusicFM: empty sequence.")
        idx = layer if 0 <= layer < len(out) else len(out) - 1
        return _musicfm_to_tensor(out[idx], layer)

    raise TypeError(f"MusicFM: unrecognized output ({type(out)}).")


_EMBEDDERS = {
    "clap": _embed_clap,
    "larger_clap_music": _embed_clap,
    "mert_95m": _embed_mert,
    "mert_330m": _embed_mert,
    "muq_large": _embed_muq,
    "musicfm": _embed_musicfm,
}


# Per-chunk extractors (used only by `get_embeddings_with_chunks`).
# Models absent from this dict raise `NotImplementedError`.
_EMBED_CHUNKERS = {
    "clap": _embed_clap_chunks,
    "larger_clap_music": _embed_clap_chunks,
}


# %% Cell 4-bis - Multi-layer embedders
# One forward per chunk extracts all hidden states; each layer is then pooled.
# CLAP has no useful `hidden_states`; use its `clap_pool="mean_hidden"` option
# instead of a sweep.

def _extract_all_layers(out):
    """Return `{layer_idx: tensor}` from a model output.

    Strategy:
      1. `out.hidden_states[i]` -> `{0..N}`
      2. `out.last_hidden_state` -> `{0}`
      3. dict-like (`hidden_states` / `last_hidden_state`)
      4. tuple/list of tensors -> treated as a sequence of layers

    Returns `{}` if nothing usable.
    """
    if torch.is_tensor(out):
        return {0: out}

    hs = getattr(out, "hidden_states", None)
    if hs is not None and not isinstance(hs, (str, bytes)):
        try:
            n = len(hs)
        except TypeError:
            n = 0
        if n > 0:
            return {i: hs[i] for i in range(n)}

    lhs = getattr(out, "last_hidden_state", None)
    if torch.is_tensor(lhs):
        return {0: lhs}

    if isinstance(out, dict):
        for key in ("hidden_states", "last_hidden_state"):
            v = out.get(key)
            if v is not None:
                layers = _extract_all_layers(v)
                if layers:
                    return layers
        tensor_vals = [v for v in out.values()
                       if torch.is_tensor(v) and v.dim() >= 2]
        if tensor_vals:
            return {0: tensor_vals[-1]}

    if isinstance(out, (tuple, list)) and out:
        if all(torch.is_tensor(t) and t.dim() >= 2 for t in out):
            return {i: out[i] for i in range(len(out))}
        return _extract_all_layers(out[-1])

    return {}


def _pool_hidden_per_layer(tensor):
    """Pool `(B, T, D)` -> `(B, D)`; return `(B, D)` unchanged; None otherwise."""
    if not torch.is_tensor(tensor):
        return None
    if tensor.dim() == 3:
        return tensor.mean(dim=1)
    if tensor.dim() == 2:
        return tensor
    return None


def _embed_hidden_states_all_layers(handle, path, cfg, pad,
                                    min_tail=None, layers=None):
    """Multi-layer variant of `_embed_hidden_states`: one forward per chunk.

    `layers`: None = all layers, or a subset of layer indices.
    """
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    input_arg = _model_input_arg(model)

    layers_set = None if layers is None else set(int(l) for l in layers)

    per_chunk = []
    for c in _iter_chunks(y, chunk_len, pad=pad, min_tail=min_tail):
        inputs = processor(c, sampling_rate=sr, return_tensors="pt").to(device)
        if (input_arg and input_arg != "input_values"
                and "input_values" in inputs):
            inputs = dict(inputs)
            inputs[input_arg] = inputs.pop("input_values")
        with torch.no_grad():
            try:
                out = model(**inputs, output_hidden_states=True)
            except (TypeError, ValueError, AttributeError, KeyError):
                out = model(**inputs)

        all_layers = _extract_all_layers(out)
        if not all_layers:
            raise RuntimeError(
                f"{type(model).__name__} exposes no usable hidden states; "
                "multi-layer sweep impossible."
            )

        chunk_result = {}
        for layer_idx, tensor in all_layers.items():
            if layers_set is not None and layer_idx not in layers_set:
                continue
            pooled = _pool_hidden_per_layer(tensor)
            if pooled is not None:
                chunk_result[layer_idx] = pooled.cpu().numpy()[0]
        if chunk_result:
            per_chunk.append(chunk_result)

    if not per_chunk:
        return {}

    common = set(per_chunk[0].keys())
    for d in per_chunk[1:]:
        common &= set(d.keys())
    return {
        l: np.stack([d[l] for d in per_chunk], axis=0).mean(axis=0)
        for l in common
    }


def _embed_mert_all_layers(handle, path, cfg, layers=None):
    """MERT multi-layer wrapper (same padding policy as `_embed_mert`)."""
    return _embed_hidden_states_all_layers(
        handle, path, cfg, pad=True,
        min_tail=int(cfg["sr"] * 1.0), layers=layers)


def _musicfm_try_extract_all(model, x):
    """Try to extract ALL hidden states in one forward.

    Returns `{layer_idx: tensor}` if the fast path works, else None (caller
    falls back to the slower per-layer path).
    """
    try:
        out = model(x, output_hidden_states=True)
        layers = _extract_all_layers(out)
        if layers and len(layers) > 1:
            return layers
    except Exception:
        pass

    if hasattr(model, "get_latent"):
        try:
            out = model.get_latent(x)
            layers = _extract_all_layers(out)
            if layers and len(layers) > 1:
                return layers
        except Exception:
            pass

    return None


def _musicfm_fallback_per_layer(handle, path, cfg, layers):
    """Slow fallback: one forward per requested layer.

    Without an explicit `layers`, tries the 12 standard transformer layers of
    MusicFM (1-indexed, matching `cfg["layer"]`).
    """
    if layers is None:
        layers = list(range(1, 13))
        print(f"  [musicfm] per-layer fallback without explicit list; "
              f"trying {layers}")
    else:
        print(f"  [musicfm] per-layer fallback: {len(layers)} forwards/track")
    results = {}
    for l in layers:
        cfg_l = dict(cfg)
        cfg_l["layer"] = l
        results[int(l)] = _embed_musicfm(handle, path, cfg_l)
    return results


def _embed_musicfm_all_layers(handle, path, cfg, layers=None):
    """MusicFM multi-layer variant: fast path plus per-layer fallback."""
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    model = handle["model"]
    device = _device()

    layers_set = None if layers is None else set(int(l) for l in layers)

    per_chunk = []
    for c in _iter_chunks(y, chunk_len, pad=True, min_tail=int(sr * 1.0)):
        x = torch.from_numpy(c).float().unsqueeze(0).to(device)
        with torch.no_grad():
            all_layers = _musicfm_try_extract_all(model, x)

        if all_layers is None:
            return _musicfm_fallback_per_layer(handle, path, cfg, layers)

        chunk_result = {}
        for layer_idx, tensor in all_layers.items():
            if layers_set is not None and layer_idx not in layers_set:
                continue
            pooled = _pool_hidden_per_layer(tensor)
            if pooled is not None:
                chunk_result[layer_idx] = pooled.cpu().numpy()[0]
        if chunk_result:
            per_chunk.append(chunk_result)

    if not per_chunk:
        return {}

    common = set(per_chunk[0].keys())
    for d in per_chunk[1:]:
        common &= set(d.keys())
    return {
        l: np.stack([d[l] for d in per_chunk], axis=0).mean(axis=0)
        for l in common
    }


_ALL_LAYER_EMBEDDERS = {
    "mert_95m": _embed_mert_all_layers,
    "mert_330m": _embed_mert_all_layers,
    "musicfm": _embed_musicfm_all_layers,
}


# %% Cell 5 - Disk cache
def _cfg_slug(cfg):
    return "_".join(f"{k}{cfg[k]}" for k in sorted(cfg))


def _model_kwargs_slug(model_name):
    """Cache suffix derived from `model_kwargs` (empty if none)."""
    kw = MODELS[model_name].get("model_kwargs") or {}
    if not kw:
        return ""
    return "_".join(f"{k}{kw[k]}" for k in sorted(kw))


def cache_dir(model_name, playlist_tag):
    cfg = MODELS[model_name]["embed_cfg"]
    base = EMBED_ROOT / model_name / playlist_tag / _cfg_slug(cfg)
    mk = _model_kwargs_slug(model_name)
    return base / mk if mk else base


def cache_dir_all_layers(model_name, playlist_tag):
    """Multi-layer cache: independent of the mono-layer `layer` field."""
    cfg = MODELS[model_name]["embed_cfg"]
    cfg_no_layer = {k: v for k, v in cfg.items() if k != "layer"}
    base = EMBED_ROOT / model_name / playlist_tag / _cfg_slug(cfg_no_layer)
    mk = _model_kwargs_slug(model_name)
    return base / mk if mk else base


def cache_dir_chunks(model_name, playlist_tag):
    """Chunk cache: dedicated `chunks/` subdir under the mean cache."""
    return cache_dir(model_name, playlist_tag) / "chunks"


def get_embeddings(model_name, wav_dir, playlist_tag, force=False):
    """Return `(embeddings, names)` for a model and playlist.

    - Reuses disk cache when `meta.json` matches `model_id`, `embed_cfg`,
      `model_kwargs`, and `EMBED_VERSION`.
    - `force=True` recomputes and overwrites the cache.
    - Embeddings are L2-normalized (cosine similarity = dot product).
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Unknown model: {model_name!r}. Available: {available_models()}"
        )

    cache = cache_dir(model_name, playlist_tag)
    emb_file = cache / "embeddings.npy"
    names_file = cache / "names.npy"
    meta_file = cache / "meta.json"

    if not force and emb_file.exists() and names_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        expected_cfg = MODELS[model_name]["embed_cfg"]
        expected_kw = MODELS[model_name].get("model_kwargs") or {}
        if (meta.get("model_id") == MODELS[model_name]["model_id"]
                and meta.get("embed_cfg") == expected_cfg
                and (meta.get("model_kwargs") or {}) == expected_kw
                and meta.get("version") == EMBED_VERSION):
            embeddings = np.load(emb_file)
            names = list(np.load(names_file))
            print(f"[cache] {model_name} | {playlist_tag} -> {embeddings.shape}")
            return embeddings, names

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV found in {wav_dir}.")

    handle = load_model(model_name)
    embed_fn = _EMBEDDERS[model_name]
    cfg = MODELS[model_name]["embed_cfg"]

    t0 = time.time()
    vectors, names = [], []
    for i, f in enumerate(wav_files, 1):
        vectors.append(embed_fn(handle, f, cfg))
        names.append(f.stem)
        if i % 10 == 0 or i == len(wav_files):
            print(f"  [{i}/{len(wav_files)}] {time.time() - t0:.1f}s")

    embeddings = np.vstack(vectors)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    cache.mkdir(parents=True, exist_ok=True)
    np.save(emb_file, embeddings)
    np.save(names_file, np.array(names))
    meta_file.write_text(json.dumps({
        "model_name": model_name,
        "model_id": MODELS[model_name]["model_id"],
        "embed_cfg": cfg,
        "model_kwargs": MODELS[model_name].get("model_kwargs") or {},
        "version": EMBED_VERSION,
        "dim": int(embeddings.shape[1]),
        "n_tracks": int(embeddings.shape[0]),
        "playlist_tag": playlist_tag,
        "wav_dir": str(wav_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"[calc]  {model_name} | {playlist_tag} -> {embeddings.shape} "
          f"({time.time() - t0:.0f}s)")
    return embeddings, list(names)


def get_embeddings_with_chunks(model_name, wav_dir, playlist_tag, force=False):
    """Like `get_embeddings` but also returns per-chunk embeddings.

    Returns
    -------
    chunks : list[np.ndarray]
        One `(m_i, dim)` array per track, L2-normalized per row (`m_i` may
        vary per track).
    embeddings : np.ndarray, (n_tracks, dim)
        L2-normalized, identical to `get_embeddings` for the same
        model/playlist.
    names : list[str]
        Track order (same as `get_embeddings`).

    The chunk cache lives in a dedicated `chunks/` subdir with its own
    `CHUNKS_VERSION`; loading chunks never invalidates the mean cache and
    vice versa. Only models registered in `_EMBED_CHUNKERS` are supported.
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Unknown model: {model_name!r}. Available: {available_models()}"
        )
    if model_name not in _EMBED_CHUNKERS:
        raise NotImplementedError(
            f"No chunk extractor for {model_name!r}. "
            f"Available: {list(_EMBED_CHUNKERS)}."
        )

    cache = cache_dir_chunks(model_name, playlist_tag)
    chunks_file = cache / "chunks.npy"
    offsets_file = cache / "chunk_offsets.npy"
    names_file = cache / "names.npy"
    emb_file = cache / "embeddings.npy"
    meta_file = cache / "meta.json"

    expected_cfg = MODELS[model_name]["embed_cfg"]
    expected_kw = MODELS[model_name].get("model_kwargs") or {}

    if (not force
            and chunks_file.exists() and offsets_file.exists()
            and names_file.exists() and emb_file.exists() and meta_file.exists()):
        meta = json.loads(meta_file.read_text())
        if (meta.get("model_id") == MODELS[model_name]["model_id"]
                and meta.get("embed_cfg") == expected_cfg
                and (meta.get("model_kwargs") or {}) == expected_kw
                and meta.get("version") == CHUNKS_VERSION):
            flat = np.load(chunks_file)
            offsets = np.load(offsets_file)
            names = [str(n) for n in np.load(names_file)]
            embs = np.load(emb_file)
            chunks = [
                flat[int(offsets[i]):int(offsets[i + 1])]
                for i in range(len(names))
            ]
            n_total = int(offsets[-1])
            print(f"[cache-chunks] {model_name} | {playlist_tag} -> "
                  f"{len(names)} tracks, {n_total} chunks "
                  f"(avg {n_total / max(1, len(names)):.1f}/track), "
                  f"dim={flat.shape[1]}")
            return chunks, embs, names

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV found in {wav_dir}.")

    handle = load_model(model_name)
    chunk_fn = _EMBED_CHUNKERS[model_name]
    cfg = MODELS[model_name]["embed_cfg"]

    t0 = time.time()
    all_chunks_raw = []
    chunk_counts = []
    vectors_mean = []
    names = []
    for i, f in enumerate(wav_files, 1):
        cl = chunk_fn(handle, f, cfg)
        if not cl:
            raise RuntimeError(
                f"{model_name}: no chunk produced for {f.name}.")
        chunk_counts.append(len(cl))
        all_chunks_raw.extend(cl)
        vectors_mean.append(np.mean(cl, axis=0))
        names.append(f.stem)
        if i % 10 == 0 or i == len(wav_files):
            print(f"  [{i}/{len(wav_files)}] {time.time() - t0:.1f}s")

    embeddings = np.vstack(vectors_mean)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    chunks_flat = np.vstack(all_chunks_raw).astype(np.float32)
    norms = np.linalg.norm(chunks_flat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    chunks_flat_norm = (chunks_flat / norms).astype(np.float32)

    offsets = np.zeros(len(chunk_counts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(chunk_counts)

    cache.mkdir(parents=True, exist_ok=True)
    np.save(chunks_file, chunks_flat_norm)
    np.save(offsets_file, offsets)
    np.save(names_file, np.array(names))
    np.save(emb_file, embeddings)
    meta_file.write_text(json.dumps({
        "model_name": model_name,
        "model_id": MODELS[model_name]["model_id"],
        "embed_cfg": cfg,
        "model_kwargs": MODELS[model_name].get("model_kwargs") or {},
        "version": CHUNKS_VERSION,
        "dim": int(chunks_flat_norm.shape[1]),
        "n_tracks": len(names),
        "n_chunks_total": int(offsets[-1]),
        "chunks_per_track": {str(nm): int(c)
                             for nm, c in zip(names, chunk_counts)},
        "playlist_tag": playlist_tag,
        "wav_dir": str(wav_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"[calc-chunks] {model_name} | {playlist_tag} -> "
          f"{len(names)} tracks, {int(offsets[-1])} chunks "
          f"({time.time() - t0:.0f}s)")

    chunks = [chunks_flat_norm[int(offsets[i]):int(offsets[i + 1])]
              for i in range(len(names))]
    return chunks, embeddings, list(names)


def get_embeddings_all_layers(model_name, wav_dir, playlist_tag,
                              force=False, layers=None):
    """Return `({layer_idx: (n_tracks, dim)}, names, [layers])`.

    A single forward per chunk extracts all hidden states at once, then pools
    each layer. See `get_embeddings` for the mono-layer contract.

    Parameters
    ----------
    layers : list[int] | None
        None = all available layers. Otherwise, restrict to this subset (useful
        for `musicfm` when its fast path is unavailable: the per-layer fallback
        costs one forward per requested layer).

    The multi-layer cache is independent of the mono-layer `layer` field of
    `embed_cfg`, so switching layers never invalidates a sweep. After a sweep,
    `force=False` returns all cached layers immediately. To extend a partial
    cache, rerun with `force=True`.
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Unknown model: {model_name!r}. Available: {available_models()}"
        )
    if model_name not in _ALL_LAYER_EMBEDDERS:
        raise NotImplementedError(
            f"No multi-layer embedder for {model_name!r}. "
            f"Available: {list(_ALL_LAYER_EMBEDDERS)}. "
            "(The sweep only makes sense for models exposing `hidden_states` "
            "directly, which CLAP does not.)"
        )

    cache = cache_dir_all_layers(model_name, playlist_tag)
    layers_file = cache / "embeddings_all_layers.npz"
    meta_file = cache / "meta_all_layers.json"

    expected_cfg = {k: v for k, v in MODELS[model_name]["embed_cfg"].items()
                    if k != "layer"}
    expected_kw = MODELS[model_name].get("model_kwargs") or {}

    if not force and layers_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if (meta.get("model_id") == MODELS[model_name]["model_id"]
                and meta.get("embed_cfg_no_layer") == expected_cfg
                and (meta.get("model_kwargs") or {}) == expected_kw
                and meta.get("version") == EMBED_VERSION):
            data = np.load(layers_file, allow_pickle=True)
            names = [str(n) for n in data["names"]]
            cached_layers = sorted(int(x) for x in data["layers"])
            embeddings_by_layer = {
                l: data[f"layer_{l}"] for l in cached_layers
            }
            if layers is not None:
                keep = set(int(l) for l in layers)
                embeddings_by_layer = {
                    l: v for l, v in embeddings_by_layer.items() if l in keep
                }
            print(
                f"[cache-all] {model_name} | {playlist_tag} -> "
                f"{len(embeddings_by_layer)} layers "
                f"(of {len(cached_layers)} cached), "
                f"{len(names)} tracks"
            )
            return embeddings_by_layer, names, sorted(embeddings_by_layer)

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV found in {wav_dir}.")

    handle = load_model(model_name)
    embed_fn = _ALL_LAYER_EMBEDDERS[model_name]
    cfg = MODELS[model_name]["embed_cfg"]

    t0 = time.time()
    per_layer_vectors = {}
    names = []
    for i, f in enumerate(wav_files, 1):
        track_layers = embed_fn(handle, f, cfg, layers=layers)
        if not track_layers:
            raise RuntimeError(
                f"{model_name}: no layer extracted for {f.name}."
            )
        names.append(f.stem)
        for layer_idx, v in track_layers.items():
            per_layer_vectors.setdefault(int(layer_idx), []).append(v)
        if i % 10 == 0 or i == len(wav_files):
            print(f"  [{i}/{len(wav_files)}] {time.time() - t0:.1f}s")

    if not per_layer_vectors:
        raise RuntimeError(
            f"{model_name}: no layer extracted. The forward does not expose "
            "usable hidden_states (fallback per-layer needed?)."
        )

    layers_out = sorted(per_layer_vectors.keys())
    embeddings_by_layer = {}
    for l in layers_out:
        arr = np.vstack(per_layer_vectors[l])
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        embeddings_by_layer[l] = arr

    cache.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "names": np.array(names),
        "layers": np.array(layers_out, dtype=np.int64),
    }
    for l in layers_out:
        save_dict[f"layer_{l}"] = embeddings_by_layer[l]
    np.savez(layers_file, **save_dict)

    meta_file.write_text(json.dumps({
        "model_name": model_name,
        "model_id": MODELS[model_name]["model_id"],
        "embed_cfg_no_layer": expected_cfg,
        "model_kwargs": expected_kw,
        "version": EMBED_VERSION,
        "n_layers": len(layers_out),
        "layers": layers_out,
        "dims_per_layer": {
            str(l): int(embeddings_by_layer[l].shape[1]) for l in layers_out
        },
        "n_tracks": len(names),
        "playlist_tag": playlist_tag,
        "wav_dir": str(wav_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(
        f"[calc-all] {model_name} | {playlist_tag} -> "
        f"{len(layers_out)} layers, {len(names)} tracks "
        f"({time.time() - t0:.0f}s)"
    )
    return embeddings_by_layer, names, layers_out
