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
# Un module .py s'execute a l'import : inutile de lancer ses cellules a la
# main, `from model_zoo import ...` suffit. Le registre `MODELS` est fige des
# l'import ; si `get_embeddings` leve "Modele inconnu" alors que le nom est
# ci-dessous, c'est qu'un VIEUX module est encore en cache dans le kernel
# Jupyter -> redemarrer le kernel.
#
# Le telechargement des poids HuggingFace se fait automatiquement au premier
# `from_pretrained` et est mis en cache dans ~/.cache/huggingface par la lib.
# Un seul telechargement par modele, donc : rien a ecrire pour ca.
#
# Modeles supportes (voir `MODELS` ci-dessous) :
#   - clap              : laion/clap-htsat-unfused           (512d, 48k, 10s)
#   - larger_clap_music : laion/larger_clap_music            (512d, 48k, 10s)
#   - mert_95m          : m-a-p/MERT-v1-95M                  (768d, 24k, 10s)
#   - mert_330m         : m-a-p/MERT-v1-330M                 (1024d, 24k, 10s)
#   - muq_large         : OpenMuQ/MuQ-large-msd-iter         (1024d, 24k, 30s)
#   - musicfm           : minzwon/MusicFM  (paquet `musicfm`) (1024d, 24k, 30s)
#
# MusicFM n'est PAS pip-installable (pas de setup.py/pyproject.toml dans le
# depot). `_import_musicfm` tente un CLONE AUTOMATIQUE dans third_party/musicfm
# puis ajoute le dossier au sys.path. Pour le faire a la main :
#     git clone https://github.com/minzwon/musicfm.git third_party/musicfm
#     pip install einops                                   # dependance Python
#     # torchaudio doit correspondre a ta version de torch
#
# Cache disque des embeddings :
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/embeddings.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/names.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/meta.json
#
# `embed_cfg` encode UNIQUEMENT ce qui change les embeddings (sr, chunk_sec,
# pooling, layer). Changer k/w/seuil de metrique ne touche donc pas ce cache.
# `EMBED_VERSION` sert a invalider le cache quand la LOGIQUE d'embedding change
# sans que `embed_cfg` change (ex. correction du decoupage des morceaux longs).

# %% Cellule 1 - Imports
from __future__ import annotations

import gc
import importlib
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

EMBED_ROOT = Path("data/embeddings")
EMBED_VERSION = 2  # incrementer pour invalider le cache apres changement de logique


# %% Cellule 2 - Registre des modeles
# Ajouter ici toute nouvelle variante. `embed_cfg` sert de cle de cache :
# deux modeles ne partagent jamais leur cache, et un changement de `embed_cfg`
# (ou de `model_id`) invalide automatiquement l'ancien.
#
# Notes :
# - `sr` : taux d'echantillonnage attendu par le modele (librosa resample a la volee
#   depuis le WAV 48k mono produit par data_prep).
# - `chunk_sec` : fenetre de decoupage en secondes. 30s est FIXE pour MuQ et
#   MusicFM (entrainnement a 30s) ; 10s est la fenetre native de CLAP/MERT.
# - `layer` : couche cachee a utiliser (-1 = derniere, MuQ/MusicFM = ~10).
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


# %% Cellule 3 - Chargement paresseux (un seul forward de from_pretrained)
_LOADED = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_clap(model_id):
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(model_id).to(_device()).eval()
    processor = ClapProcessor.from_pretrained(model_id)
    return {"model": model, "processor": processor}


def _load_hf_auto(model_id):
    """Chargement generique transformers (MERT) via `AutoModel`.

    Convient a tout modele qui expose `hidden_states` (ou `last_hidden_state`)
    et un `Wav2Vec2FeatureExtractor` (ou equivalent).
    `trust_remote_code=True` est requis pour les modeles custom du Hub.
    """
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
    """Charge un modele custom en lisant directement son `auto_map` (MuQ).

    `AutoModel.from_pretrained` echoue parfois ("Unrecognized model ... Should
    have a `model_type` key") quand le `config.json` expose la classe modele
    sous une cle differente de `AutoModel` (ex. `AutoModelForAudioXVector`).
    On inspecte alors toutes les cles `AutoModel*` et on instancie la premiere
    qui fonctionne.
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
        except Exception as e:  # on tente la cle suivante
            errors.append(f"{key}: {e!r}")
    detail = "\n".join(errors) if errors else f"auto_map = {list(auto_map)}"
    raise RuntimeError(
        f"Aucune classe modele exploitable via auto_map pour {model_id}:\n{detail}"
    )


def _load_muq(model_id):
    """MuQ : plusieurs strategies de chargement, du plus officiel au fallback.

    1. `AutoModel.from_pretrained(..., trust_remote_code=True)` (voie doc).
    2. `auto_map` inspecte manuellement (corrige "Unrecognized model ...").
    3. paquet officiel `muq` (`pip install muq`) en dernier recours.
    """
    from transformers import Wav2Vec2FeatureExtractor

    model = None
    errors = []

    try:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    except Exception as e:
        errors.append(f"AutoModel: {e!r}")

    if model is None:
        try:
            model = _load_via_auto_map(model_id)
        except Exception as e:
            errors.append(f"auto_map: {e!r}")

    if model is None:
        try:
            from muq import MuQ  # paquet officiel (pip install muq)

            model = MuQ.from_pretrained(model_id)
        except Exception as e:
            errors.append(f"paquet muq: {e!r}")

    if model is None:
        detail = "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(
            f"Impossible de charger MuQ ({model_id}). Tentatives :\n{detail}\n"
            "Correctifs possibles :\n"
            "  1) pip install -U 'transformers>=4.44'  (le code custom MuQ "
            "necessite souvent une version recente)\n"
            "  2) pip install muq                      (paquet officiel, "
            "utilise en dernier recours)\n"
            "  3) verifier l'acces au repo HuggingFace "
            "(modele parfois 'gated')."
        )

    model = model.to(_device()).eval()
    try:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_id, trust_remote_code=True)
    except Exception:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True)
    return {"model": model, "processor": processor}


def _musicfm_candidates():
    """Dossiers ou chercher un clone local du depot `musicfm`.

    On teste `third_party/musicfm` puis `musicfm/`, en partant du CWD et du
    dossier de ce fichier (script lance depuis la racine ou depuis notebooks/).
    """
    roots = [Path.cwd()]
    try:
        here = Path(__file__).resolve().parent
        roots.extend([here, here.parent])
    except NameError:
        pass  # pas de __file__ dans un vrai notebook / interpreteur

    out, seen = [], set()
    for root in roots:
        for cand in (root / "third_party" / "musicfm", root / "musicfm"):
            key = str(cand)
            if cand.is_dir() and key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def _clone_musicfm():
    """Clone automatiquement https://github.com/minzwon/musicfm.

    Le depot n'a ni setup.py ni pyproject.toml : `pip install git+...` ne peut
    pas fonctionner. On clone donc dans `third_party/musicfm` (a la racine du
    projet) puis on installe la dependance Python `einops` (sans risque pour
    l'environnement). `torchaudio`, s'il manque, doit etre installe a la main
    pour CORRESPONDRE a la version de torch : on ne le force pas ici.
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
    print(f"MusicFM introuvable : clone automatique dans {target} ...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/minzwon/musicfm.git", str(target)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except Exception as e:  # git absent, pas de reseau, etc.
        print(f"  -> echec du clone automatique : {e}")
        return None

    # `einops` est une pure dependance Python, sans impact sur torch/numpy.
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "einops"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        print("  -> dependance 'einops' installee.")
    except Exception as e:
        print(f"  -> installation de 'einops' impossible ({e}) ; "
              "installe-la a la main si l'import MusicFM echoue.")
    return target


def _import_musicfm():
    """Importe `MusicFM25Hz` depuis le paquet `musicfm`.

    Le depot n'a ni setup.py ni pyproject.toml : `pip install git+...` echoue.
    On gere donc trois cas :
      1. le paquet est deja importable (installe a la main / copie dans
         site-packages) ;
      2. un clone local existe (`third_party/musicfm` ou `musicfm/`) : on
         l'ajoute au sys.path puis on reessaie ;
      3. aucun clone : on tente un CLONE AUTOMATIQUE dans third_party/musicfm.
    Si rien ne marche, on remonte l'erreur d'import RELLE (qui dit par exemple
    qu'`einops` ou `torchaudio` manque) en plus des instructions.
    """
    candidates = list(_musicfm_candidates())
    if not candidates:
        cloned = _clone_musicfm()
        if cloned is not None:
            candidates = [cloned]

    last_err = None
    for cand in [None, *candidates]:
        if cand is not None and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        try:
            mod = importlib.import_module("musicfm.model.musicfm_25hz")
            return mod.MusicFM25Hz
        except (ImportError, ModuleNotFoundError) as e:
            last_err = e

    raise ImportError(
        "MusicFM est introuvable. Le depot officiel n'etant pas packagé, "
        "`pip install git+https://github.com/minzwon/musicfm.git` ne peut pas "
        "fonctionner (ni setup.py ni pyproject.toml). Fais :\n"
        "    git clone https://github.com/minzwon/musicfm.git third_party/musicfm\n"
        "    pip install einops                     # dependance Python\n"
        "    pip install torchaudio                 # doit MATCHER ta version de torch\n"
        "model_zoo tente deja un clone automatique dans third_party/musicfm et "
        "ajoute le dossier au sys.path tout seul.\n"
        f"Cause du dernier echec d'import : {last_err!r}"
    ) from last_err


def _load_musicfm(model_id):
    """MusicFM : poids + stats depuis HF, code via le clone local `musicfm`."""
    MusicFM25Hz = _import_musicfm()
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(repo_id=model_id, filename="pretrained_0423.pt")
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


def unload_model(name):
    """Libere un modele charge (RAM + VRAM) pour enchainer plusieurs modeles."""
    if name in _LOADED:
        del _LOADED[name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _iter_chunks(y, chunk_len, pad=False):
    """Decoupe `y` en morceaux de `chunk_len` echantillons.

    - `pad=False` : le dernier morceau peut etre plus court (CLAP, MERT).
    - `pad=True`  : le dernier morceau est complete par des zeros pour les
      modeles a fenetre FIXE (MuQ, MusicFM, 30 s). Ne jette JAMAIS la queue.
    """
    if len(y) <= chunk_len:
        c = y
        if pad and len(c) < chunk_len:
            c = np.pad(c, (0, chunk_len - len(c)), mode="constant")
        return [c]
    chunks = [y[i:i + chunk_len] for i in range(0, len(y), chunk_len)]
    if pad and len(chunks[-1]) < chunk_len:
        chunks[-1] = np.pad(
            chunks[-1], (0, chunk_len - len(chunks[-1])), mode="constant")
    return chunks


def _embed_clap(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len, pad=False):
        inputs = processor(audio=c, sampling_rate=sr,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_audio_features(**inputs)
        embs.append(_to_audio_vector(out).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _embed_hidden_states(handle, path, cfg, pad):
    """Pattern generique : waveform -> processor -> hidden_states[layer] -> mean.

    Utilise par MERT (pad=False) et MuQ (pad=True, fenetre 30 s).

    Certains forwards custom (MERT, MuQ) n'honorent PAS `output_hidden_states`
    et renvoient `hidden_states=None` ; on retombe alors sur `last_hidden_state`
    (identique a `hidden_states[-1]`, donc au comportement de `layer=-1`).
    """
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", -1))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len, pad=pad):
        inputs = processor(c, sampling_rate=sr,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            try:
                out = model(**inputs, output_hidden_states=True)
            except TypeError:
                # forward custom qui n'accepte pas l'argument explicite.
                out = model(**inputs)

        hidden_states = getattr(out, "hidden_states", None)
        if hidden_states is not None:
            vec = hidden_states[layer]             # (1, T, D)
        else:
            vec = getattr(out, "last_hidden_state", None)
            if vec is None:
                raise TypeError(
                    f"Sortie de modele {type(out)} sans `hidden_states` ni "
                    "`last_hidden_state` : embedding impossible."
                )
            if layer not in (-1, None):
                print(f"  [warn] hidden_states indisponible pour ce modele ; "
                      f"layer {layer} ignore -> last_hidden_state.")
        embs.append(vec.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _embed_mert(handle, path, cfg):
    return _embed_hidden_states(handle, path, cfg, pad=False)


def _embed_muq(handle, path, cfg):
    return _embed_hidden_states(handle, path, cfg, pad=True)


def _embed_musicfm(handle, path, cfg):
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    layer = int(cfg.get("layer", 10))
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    model = handle["model"]
    device = _device()
    embs = []
    for c in _iter_chunks(y, chunk_len, pad=True):
        x = torch.from_numpy(c).float().unsqueeze(0).to(device)
        with torch.no_grad():
            hidden = model.get_features(x, layer=layer)  # (1, T, D)
        embs.append(hidden.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


_EMBEDDERS = {
    "clap": _embed_clap,
    "larger_clap_music": _embed_clap,
    "mert_95m": _embed_mert,
    "mert_330m": _embed_mert,
    "muq_large": _embed_muq,
    "musicfm": _embed_musicfm,
}


# %% Cellule 5 - Cache disque
def _cfg_slug(cfg):
    return "_".join(f"{k}{cfg[k]}" for k in sorted(cfg))


def cache_dir(model_name, playlist_tag):
    cfg = MODELS[model_name]["embed_cfg"]
    return EMBED_ROOT / model_name / playlist_tag / _cfg_slug(cfg)


def get_embeddings(model_name, wav_dir, playlist_tag, force=False):
    """Retourne (embeddings L2-normalisees, noms) pour un modele et une playlist.

    - Reutilise le cache disque si `meta.json` correspond au modele, a
      `embed_cfg` et a `EMBED_VERSION`. Changer de playlist ou d'`embed_cfg`
      -> recalcul ; changer de metrique -> NON (on relit le cache).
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
                and meta.get("embed_cfg") == expected_cfg
                and meta.get("version") == EMBED_VERSION):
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
