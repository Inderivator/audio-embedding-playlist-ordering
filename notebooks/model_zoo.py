# %% [markdown]
# # Model zoo
#
# Registre de modeles d'embedding audio + chargement **paresseux** + **cache
# disque** des embeddings. C'est la seule dependance "modele" du benchmark.
#
# Contrat utilise par `Benchmark_Modeles.py` :
#
#     from model_zoo import get_embeddings
#     embs, names = get_embeddings(model_name, wav_dir, playlist_tag, force=False)
#
# Le telechargement des poids HuggingFace se fait automatiquement au premier
# `from_pretrained` et est mis en cache dans ~/.cache/huggingface par la lib.
# Un seul telechargement par modele, donc : rien a ecrire pour ca.
#
# Cache disque des embeddings :
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/embeddings.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/names.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/meta.json
#
# `embed_cfg` encode UNIQUEMENT ce qui change les embeddings (sr, chunk_sec,
# pooling, layer). Changer k/w/seuil de metrique ne touche donc pas ce cache.

# %% Cellule 1 - Imports
from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np
import torch

EMBED_ROOT = Path("data/embeddings")


# %% Cellule 2 - Registre des modeles
# Ajouter ici toute nouvelle variante. `embed_cfg` sert de cle de cache :
# deux modeles ne partagent jamais leur cache, et un changement de `embed_cfg`
# (ou de `model_id`) invalide automatiquement l'ancien.
MODELS = {
    "clap": {
        "model_id": "laion/clap-htsat-unfused",
        "embed_cfg": {"sr": 48000, "chunk_sec": 10.0, "pool": "mean"},
        "dim": 512,
    },
    "mert": {
        "model_id": "m-a-p/MERT-v1-95M",
        "embed_cfg": {"sr": 24000, "chunk_sec": 10.0, "layer": -1, "pool": "mean"},
        "dim": 768,
    },
}


def available_models():
    return list(MODELS)


# %% Cellule 3 - Chargement paresseux (un seul forward de from_pretrained)
_LOADED = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_clap(model_id):
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(model_id).to(_device()).eval()
    processor = ClapProcessor.from_pretrained(model_id)
    return {"model": model, "processor": processor}


def _load_mert(model_id):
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


_LOADERS = {"clap": _load_clap, "mert": _load_mert}


def load_model(name):
    """Charge (une seule fois) et renvoie le handle du modele."""
    if name not in MODELS:
        raise KeyError(
            f"Modele inconnu : {name!r}. Disponibles : {available_models()}"
        )
    if name in _LOADED:
        return _LOADED[name]

    print(f"Chargement de {name} ({MODELS[name]['model_id']})...")
    handle = _LOADERS[name](MODELS[name]["model_id"])
    _LOADED[name] = handle
    print(f"  -> {name} charge sur {_device()}.")
    return handle


# %% Cellule 4 - Embedders specifiques
def _to_audio_vector(out):
    """Extrait un tenseur (batch, dim) de la sortie de get_audio_features."""
    if torch.is_tensor(out):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    raise TypeError(
        "Sortie inattendue de get_audio_features : "
        f"{type(out)} (aucun pooler_output exploitable)."
    )


def _iter_chunks(y, chunk_len):
    if len(y) <= chunk_len:
        return [y]
    return [y[i:i + chunk_len]
            for i in range(0, len(y) - chunk_len + 1, chunk_len)]


def _embed_clap(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len):
        inputs = processor(audio=c, sampling_rate=sr,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_audio_features(**inputs)
        embs.append(_to_audio_vector(out).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _embed_mert(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", -1))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len):
        inputs = processor(c, sampling_rate=sr,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[layer]          # (1, T, D)
        embs.append(hidden.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


_EMBEDDERS = {"clap": _embed_clap, "mert": _embed_mert}


# %% Cellule 5 - Cache disque
def _cfg_slug(cfg):
    return "_".join(f"{k}{cfg[k]}" for k in sorted(cfg))


def cache_dir(model_name, playlist_tag):
    cfg = MODELS[model_name]["embed_cfg"]
    return EMBED_ROOT / model_name / playlist_tag / _cfg_slug(cfg)


def get_embeddings(model_name, wav_dir, playlist_tag, force=False):
    """Retourne (embeddings L2-normalisees, noms) pour un modele et une playlist.

    - Reutilise le cache disque si `meta.json` correspond au modele et a
      `embed_cfg`. Changer de playlist ou d'`embed_cfg` -> recalcul ; changer
      de metrique -> NON (on relit le cache).
    - `force=True` recalcule et ecrase le cache.
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Modele inconnu : {model_name!r}. Disponibles : {available_models()}"
        )

    cache = cache_dir(model_name, playlist_tag)
    emb_file = cache / "embeddings.npy"
    names_file = cache / "names.npy"
    meta_file = cache / "meta.json"

    if not force and emb_file.exists() and names_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        expected_cfg = MODELS[model_name]["embed_cfg"]
        if (meta.get("model_id") == MODELS[model_name]["model_id"]
                and meta.get("embed_cfg") == expected_cfg):
            embeddings = np.load(emb_file)
            names = list(np.load(names_file))
            print(f"[cache] {model_name} | {playlist_tag} -> {embeddings.shape}")
            return embeddings, names

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Aucun WAV trouve dans {wav_dir}.")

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
    # Normalisation L2 : similarite cosinus = simple produit scalaire.
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    cache.mkdir(parents=True, exist_ok=True)
    np.save(emb_file, embeddings)
    np.save(names_file, np.array(names))
    meta_file.write_text(json.dumps({
        "model_name": model_name,
        "model_id": MODELS[model_name]["model_id"],
        "embed_cfg": cfg,
        "dim": int(embeddings.shape[1]),
        "n_tracks": int(embeddings.shape[0]),
        "playlist_tag": playlist_tag,
        "wav_dir": str(wav_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"[calc]  {model_name} | {playlist_tag} -> {embeddings.shape} "
          f"({time.time() - t0:.0f}s)")
    return embeddings, list(names)
