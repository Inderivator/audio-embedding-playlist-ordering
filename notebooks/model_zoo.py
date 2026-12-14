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
# Contrat pour le sweep de layer (mert_*, musicfm) :
#
#     from model_zoo import get_embeddings_all_layers
#     embs_by_layer, names, layers = get_embeddings_all_layers(
#         model_name, wav_dir, playlist_tag, force=False, layers=None)
#
# Contrat pour Axis 1 (chunks par morceau) :
#
#     from model_zoo import get_embeddings_with_chunks
#     chunks, embeddings, names = get_embeddings_with_chunks(
#         model_name, wav_dir, playlist_tag, force=False)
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
# Diagnostic de pooling CLAP (`model_kwargs["clap_pool"]`) :
#   Certains checkpoints CLAP (`larger_clap_music`) produisent un
#   `pooler_output` qui s'effondre (sims cosinus >= 0.99) alors que leurs
#   hidden states restent discriminants. `_embed_clap` accepte donc une
#   option `clap_pool` lue sur `MODELS[name]["model_kwargs"]` (et NON sur
#   `embed_cfg`, pour ne pas invalider les autres caches) :
#     "pooler"      (defaut) -> `pooler_output` projete (comportement
#                              historique).
#     "mean_hidden"          -> moyenne temporelle des hidden states du
#                              dernier layer, puis `audio_projection`.
#   Une valeur non vide de `model_kwargs` ajoute un sous-dossier de cache
#   dedie (`_model_kwargs_slug`) ; les autres modeles restent inchanges.
#   L'option ne modifie PAS les poids charges : seul le pooling change.
#
# Sweep de layer (mert_95m / mert_330m / musicfm) :
#   Un appel a `get_embeddings_all_layers` fait UN SEUL forward par morceau
#   et en extrait TOUTES les couches d'un coup (les transformers calculent
#   tous les hidden states dans la meme passe). Les embeddings par couche
#   sont mis en cache dans un fichier `.npz` commun, INDEPENDANT du `layer`
#   present dans `embed_cfg` : changer `layer` apres un sweep ne force donc
#   AUCUN recalcul. C'est ce qui rend le sweep de layer quasi gratuit sur
#   MERT (`output_hidden_states=True` standard HF).
#   MusicFM : la fast-path ne fonctionne que si le clone installe propage
#   correctement `output_hidden_states` a `get_latent` ; sinon on retombe
#   sur un fallback per-layer (1 forward par layer demande). Passer
#   `layers=[3, 6, 9, 12]` pour borner le cout.
#
# Chunks par morceau (Axis 1 - `get_embeddings_with_chunks`) :
#   Un cache SEPARE du cache des moyennes stocke pour chaque morceau la
#   liste des embeddings par chunk (L2-normalises par ligne) ainsi que
#   l'embedding moyen (= `get_embeddings`, pour coherence). Sert aux
#   variantes `SIM_VARIANT` `chunks_*` de `benchmark_metrics`.
#   Ce cache a sa propre version (`CHUNKS_VERSION`) et son propre
#   sous-dossier (`chunks/`) : charger les chunks N'INVALIDE PAS le cache
#   des moyennes, et vice-versa.
#
# IMPORTANT - version de `transformers` :
#   `transformers >= 4.48` introduit un dispatch d'attention obligatoire
#   (`AttentionInterface`) qui casse MuQ et MusicFM :
#     - MuQ     : lit `config._attn_implementation` sur le config `EasyDict`
#                 du code custom -> AttributeError
#                 ("'EasyDict' object has no attribute '_attn_implementation'").
#                 `_patch_easydict_attn()` fournit un fallback 'eager', mais le
#                 plus propre est de rester en `transformers < 4.48`.
#     - MusicFM : le dispatch laisse `hidden_states` non peuple -> le `forward`
#                 du clone leve KeyError('hidden_states').
#   -> `requirements.txt` pin `transformers>=4.44,<4.48`.
#
# MuQ : `AutoModel.from_pretrained(...)` NE PEUT PAS fonctionner, le
# `config.json` du repo HF n'a ni `model_type` ni `auto_map`. Seul chemin :
#     pip install muq
# Le paquet publie actuellement `MuQ` mais **pas** `MuQProcessor` : le code
# retombe alors sur une normalisation manuelle zero-mean/unit-variance, ce qui
# est l'equivalent de `Wav2Vec2FeatureExtractor(do_normalize=True)`.
#
# MusicFM n'est PAS pip-installable (pas de setup.py/pyproject.toml dans le
# depot). `_import_musicfm` tente un CLONE AUTOMATIQUE dans third_party/musicfm
# puis ajoute le dossier au sys.path. Pour le faire a la main :
#     git clone https://github.com/minzwon/musicfm.git third_party/musicfm
#     pip install einops                                   # dependance Python
#     # torchaudio doit correspondre a ta version de torch
#
# Cache disque des embeddings (mono-layer, comportement historique) :
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]embeddings.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]names.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]meta.json
#
# Cache disque multi-layer (sweep de couches) :
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg SANS layer>/[<model_kwargs>/]embeddings_all_layers.npz
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg SANS layer>/[<model_kwargs>/]meta_all_layers.json
#
# Cache disque des chunks (Axis 1) :
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]chunks/chunks.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]chunks/chunk_offsets.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]chunks/names.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]chunks/embeddings.npy
#     data/embeddings/<model>/<playlist_tag>/<embed_cfg>/[<model_kwargs>/]chunks/meta.json
#
# `embed_cfg` encode UNIQUEMENT ce qui change les embeddings (sr, chunk_sec,
# pooling, layer). Changer k/w/seuil de metrique ne touche donc pas ce cache.
# `EMBED_VERSION` sert a invalider le cache quand la LOGIQUE d'embedding
# change sans que `embed_cfg` ni `model_kwargs` ne changent.
# `CHUNKS_VERSION` joue le meme role pour le cache des chunks.

# %% Cellule 1 - Imports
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
EMBED_VERSION = 2  # incrementer pour invalider le cache apres changement de logique
CHUNKS_VERSION = 1  # idem, pour le cache chunks (Axis 1)


# %% Cellule 2 - Registre des modeles
# Ajouter ici toute nouvelle variante. `embed_cfg` sert de cle de cache :
# deux modeles ne partagent jamais leur cache, et un changement de `embed_cfg`
# (ou de `model_id`) invalide automatiquement l'ancien.
#
# `model_kwargs` (optionnel, defaut {}) : options d'INFERENCE qui ne changent
# pas `embed_cfg` mais changent l'embedding produit (ex. le pooling CLAP). Une
# valeur non vide ajoute un sous-dossier de cache dedie (`_model_kwargs_slug`)
# sans invalider les autres modeles.
#
# Notes :
# - `sr` : taux d'echantillonnage attendu par le modele (librosa resample a la volee
#   depuis le WAV 48k mono produit par data_prep).
# - `chunk_sec` : fenetre de decoupage en secondes. 30s est FIXE pour MuQ et
#   MusicFM (entrainnement a 30s) ; 10s est la fenetre native de CLAP/MERT.
# - `layer` : couche cachee a utiliser (-1 = derniere, MuQ/MusicFM = ~10).
#   Ce champ est IGNORE par `get_embeddings_all_layers` (celle-ci calcule
#   toutes les layers disponibles) : le cache multi-layer ne depend pas de
#   `layer`, donc un sweep n'est jamais invalide par un changement de `layer`.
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
    """Charge un modele custom en lisant directement son `auto_map`.

    `AutoModel.from_pretrained` echoue parfois ("Unrecognized model ... Should
    have a `model_type` key") quand le `config.json` expose la classe modele
    sous une cle differente de `AutoModel` (ex. `AutoModelForAudioXVector`).
    On inspecte alors toutes les cles `AutoModel*` et on instancie la premiere
    qui fonctionne.

    Note : ne peut PAS aider MuQ, dont le `config.json` n'a ni `model_type` ni
    `auto_map` (seul le paquet pip `muq` charge ce modele).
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


def _patch_easydict_attn():
    """Rend `_attn_implementation` disponible sur les configs `EasyDict`.

    Depuis transformers 4.48, le dispatch d'attention (`AttentionInterface`)
    lit `config._attn_implementation` sur N'IMPORTE quel objet config, y
    compris les `EasyDict` utilises par le code custom de MuQ. Cet attribut
    n'existe pas -> AttributeError qui casse le forward de MuQ.

    On renvoie '"eager"' (equivalent du mode d'attention par defaut) quand
    l'attribut est absent, et on laisse le reste du comportement d'EasyDict
    intact. Idempotent : sur transformers < 4.48, ce patch ne sert a rien
    mais ne gene pas (l'attribut n'est simplement jamais lu).

    ATTENTION : certaines versions d'`easydict` n'exposent PAS `__getattr__`
    en tant qu'attribut de classe (l'acces direct leve AttributeError). On
    passe donc par `getattr(..., None)` et on fournit un fallback coherent
    (lookup dans le dict, sinon AttributeError) quand la methode d'origine
    est absente.
    """
    try:
        from easydict import EasyDict
    except ImportError:
        return

    if getattr(EasyDict, "_playlist_attn_patched", False):
        return

    # Ne leve JAMAIS AttributeError : renvoie None si `__getattr__` n'existe pas.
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
    """Charge MuQ via le paquet pip `muq` (seul chemin possible).

    Le `config.json` de OpenMuQ/MuQ-large-msd-iter n'a ni `model_type` ni
    `auto_map`, donc `AutoModel` / `AutoConfig` / `_load_via_auto_map`
    echouent tous avec :
        "Unrecognized model ... Should have a `model_type` key"
    On ne les tente donc meme pas (ca evite des messages d'erreur trompeurs).
    """
    _patch_easydict_attn()
    errors = []

    try:
        from muq import MuQ
        model = MuQ.from_pretrained(model_id).to(_device()).eval()
        processor = _load_muq_processor(model_id)
        print("  [muq] charge via le paquet pip")
        return {"model": model, "processor": processor}
    except Exception as e:
        errors.append(f"pip muq: {e!r}")

    detail = "\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(
        f"Impossible de charger MuQ ({model_id}). Tentatives :\n{detail}\n"
        "Verifie :\n"
        "  python -c \"from muq import MuQ; print(MuQ)\"\n"
        "  pip install -U muq  (necessite reseau)\n"
    )


def _load_muq_processor(model_id):
    """Renvoie un processor (ou None). Aucune dependance obligatoire : si
    tout echoue, `_embed_muq` fait la normalisation zero-mean/unit-variance
    manuellement, ce qui est suffisant pour MuQ (wav2vec2-like).

    En pratique le paquet `muq` publie `MuQ` mais pas `MuQProcessor`, et le
    repo HF n'expose aucun `preprocessor_config.json` exploitable : on
    retourne donc souvent `None` (comportement attendu, pas une erreur).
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

    print("  [muq] aucun processor utilisable -> normalisation manuelle.")
    return None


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
    """Importe MusicFM25Hz quelque soit la structure du clone local.

    Le repo minzwon/musicfm a deux arborescences selon le commit :
    - ancienne : musicfm/model/musicfm_25hz.py   (sous-paquet 'musicfm')
    - actuelle : model/musicfm_25hz.py           (flat, sanity check = ton clone)
    On essaie les combinaisons (sys.path, nom de module) dans l'ordre.
    """
    candidates = list(_musicfm_candidates())
    if not candidates:
        cloned = _clone_musicfm()
        if cloned is not None:
            candidates = [cloned]

    combos = [(None, "musicfm.model.musicfm_25hz")]  # déjà installé (pip)
    for repo in candidates:
        combos += [
            (str(repo),         "model.musicfm_25hz"),        # flat
            (str(repo),         "musicfm.model.musicfm_25hz"),# flat mais nommé musicfm
            (str(repo.parent),  "musicfm.model.musicfm_25hz"),# ancienne structure
        ]

    last_err = None
    for path, modname in combos:
        # nettoie un import partiel précédent pour ne pas polluer les essais
        for key in list(sys.modules):
            if key == "musicfm" or key.startswith(("musicfm.", "model.", "modules.")):
                del sys.modules[key]
        if path is not None and path not in sys.path:
            sys.path.insert(0, path)
        try:
            mod = importlib.import_module(modname)
            print(f"[musicfm] importe {modname!r} (sys.path={path!r})")
            return mod.MusicFM25Hz
        except (ImportError, ModuleNotFoundError) as e:
            last_err = e

    detail = "\n".join(f"  - {m} (path={p})" for p, m in combos)
    raise ImportError(
        "MusicFM introuvable. Le repo minzwon/musicfm est en structure FLAT "
        "(model/ et modules/ a la racine). Tentatives effectuees :\n"
        f"{detail}\n"
        f"Dernier echec : {last_err!r}\n"
        "Verifie :\n"
        "  dir third_party\\musicfm\\model\\musicfm_25hz.py\n"
        "  pip show torchaudio einops\n"
    ) from last_err


def _load_musicfm(model_id):
    """MusicFM : poids + stats depuis HF, code via le clone local `musicfm`."""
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
    """Charge (une seule fois) et renvoie le handle du modele.

    `handle["model_kwargs"]` est (re)injecte a chaque appel depuis
    `MODELS[name]["model_kwargs"]`. Cela permet de basculer une option
    d'inference (ex. `clap_pool`) entre deux appels sans recharger les poids.
    """
    if name not in MODELS:
        raise KeyError(
            f"Modele inconnu : {name!r}. Disponibles : {available_models()}"
        )

    model_kwargs = dict(MODELS[name].get("model_kwargs") or {})

    if name in _LOADED:
        _LOADED[name]["model_kwargs"] = model_kwargs
        return _LOADED[name]

    print(f"Chargement de {name} ({MODELS[name]['model_id']})...")
    handle = _LOADERS[name](MODELS[name]["model_id"])
    handle["model_kwargs"] = model_kwargs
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


def _iter_chunks(y, chunk_len, pad=False, min_tail=None):
    """Découpe `y` en morceaux de `chunk_len` échantillons.

    `min_tail` : si le dernier morceau fait moins que ce seuil (en échantillons),
    il est JETÉ (pas de zero-padding pathologique qui ferait crasher les
    convs des feature extractors wav2vec2-like).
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
    """Dim d'entrée attendue par `model.audio_projection` (None si inconnue)."""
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
    """Réduit (B, C, H, W) ou (B, H, W, C) à (B, C) par mean spatial."""
    if t.dim() != 4:
        raise ValueError(
            f"_clap_mean_4d attend un tenseur 4D, reçu {t.dim()}D "
            f"(shape={tuple(t.shape)})."
        )
    _, d1, _, d3 = t.shape
    if channel_dim is not None:
        if d1 == channel_dim and d3 != channel_dim:
            return t.mean(dim=(2, 3))                 # (B, C, H, W)
        if d3 == channel_dim and d1 != channel_dim:
            return t.mean(dim=(1, 2))                 # (B, H, W, C)
    cand_first = t.mean(dim=(2, 3))                   # convention PyTorch
    cand_last = t.mean(dim=(1, 2))                    # convention Swin/CL
    if channel_dim is not None:
        if cand_first.shape[-1] == channel_dim:
            return cand_first
        if cand_last.shape[-1] == channel_dim:
            return cand_last
    return cand_first


def _clap_hidden_to_2d(audio_out, channel_dim=None):
    """Réduit la sortie de `ClapAudioModel` à (B, D) par mean-pool.

    Priorité à `hidden_states[-1]` 4D (interne, AVANT le pooling HTSAT) :
    c'est ce qui différencie `mean_hidden` du `pooler`. Fallback sur
    `last_hidden_state` (déjà poolé par HTSAT → 2D pour l'unfused).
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
        "clap_pool='mean_hidden' : impossible de réduire la sortie de "
        "`ClapAudioModel`. "
        f"last_hidden_state={getattr(lhs, 'shape', None)}, "
        f"hidden_states[-1]={hs[-1].shape if hs else None}"
    )


def _clap_pool_mean_hidden(model, inputs):
    """Alternative au `pooler_output` pour CLAP (moyenne des hidden states).

    Pour HTSAT, `hidden_states[-1]` est 4D : on moyenne sur les dims
    spatiales en gardant le canal, puis on projette via `audio_projection`.
    Si le canal obtenu ne matche pas l'entrée attendue, on lève une erreur
    explicite (au lieu d'un crash de `Linear`).
    """
    audio_model = getattr(model, "audio_model", None)
    if audio_model is None:
        raise RuntimeError(
            "clap_pool='mean_hidden' : `model.audio_model` introuvable "
            f"sur {type(model).__name__}."
        )
    audio_out = audio_model(**inputs, output_hidden_states=True)
    channel_dim = _clap_projection_in_features(model)
    pooled = _clap_hidden_to_2d(audio_out, channel_dim)

    proj = getattr(model, "audio_projection", None)
    if proj is not None:
        if channel_dim is not None and pooled.shape[-1] != channel_dim:
            raise RuntimeError(
                "clap_pool='mean_hidden' : pooled de dim "
                f"{pooled.shape[-1]} incompatible avec `audio_projection` "
                f"(in_features={channel_dim}). Le hidden state choisi "
                "n'alimente pas la même tête que le pooler."
            )
        pooled = proj(pooled)
    return pooled

def _embed_clap_chunks(handle, path, cfg):
    """Variante par-chunk de `_embed_clap` : renvoie la LISTE des vecteurs
    de chunk (chacun (dim,)), NON L2-normalises (sortie brute du pooler ou
    de `mean_hidden`, exactement ce que `_embed_clap` moyenne ensuite).

    Utilise pour Axis 1 (`get_embeddings_with_chunks`) : permettre des
    similarites fine-grained (MaxSim, top-k mean sur la matrice inter-chunks)
    plutot que la moyenne des 10-s.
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
            f"clap_pool inconnu : {pool_mode!r} "
            f"(attendu : {' / '.join(_CLAP_POOLS)})."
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
    """Moyenne des embeddings par chunk (comportement historique).

    Delegue a `_embed_clap_chunks` pour partager strictement la meme boucle
    de forward (le resultat est bit-identique a l'ancienne implementation).
    """
    chunks = _embed_clap_chunks(handle, path, cfg)
    return np.mean(chunks, axis=0)


def _model_input_arg(model):
    """Detecte le nom du parametre "audio" de `model.forward`.

    `Wav2Vec2FeatureExtractor` renvoie `input_values`, mais certains modeles
    custom attendent `x` (ex. MuQ). On renvoie None si indeterminable.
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

    # Le processor peut produire `input_values` alors que `model.forward`
    # attend un autre nom (ex. MuQ attend `x`). On detecte le bon nom une
    # seule fois et on renomme a la volee si besoin.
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

        vec = _select_hidden(out, layer)          # (1, T, D)
        embs.append(vec.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _select_hidden(out, layer):
    """Ramene une sortie de modele a un tenseur (1, T, D)."""
    if torch.is_tensor(out):
        return out
    hs = getattr(out, "hidden_states", None)
    if hs is not None:
        idx = layer if -len(hs) <= layer < len(hs) else len(hs) - 1
        return hs[idx]
    lhs = getattr(out, "last_hidden_state", None)
    if lhs is not None:
        if layer not in (-1, None):
            print(f"  [warn] hidden_states indisponible ; layer {layer} ignore.")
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
        f"Sortie de modele {type(out)} sans `hidden_states` ni "
        "`last_hidden_state` : embedding impossible."
    )


def _embed_mert(handle, path, cfg):
    # 1 s = 24 000 samples >> tout kernel de la feature extractor wav2vec2
    return _embed_hidden_states(handle, path, cfg, pad=True, min_tail=int(cfg["sr"] * 1.0))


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
                inputs = processor(
                    c, sampling_rate=sr, return_tensors="pt")
                # On prend le 1er tenseur (input_values / input_features)
                # et on l'envoie POSITIONNELLEMENT : `MuQ.forward` n'aime
                # ni `input_values` ni `x` en kwarg selon les versions.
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

        vec = _select_hidden(out, layer)          # (1, T, D)
        embs.append(vec.mean(dim=1).cpu().numpy()[0])
    return np.mean(embs, axis=0)


def _call_muq_forward(model, x):
    """Plusieurs conventions d'appel : la signature de MuQ.forward varie
    selon la version du paquet pip. On essaie `x` positionnel d'abord,
    puis le kwarg `input_values` (au cas ou).

    `AttributeError` est capturee : sur transformers >= 4.48 le dispatch
    d'attention lit `config._attn_implementation` sur un `EasyDict` et leve
    cet attribut si `_patch_easydict_attn()` n'a pas pu s'appliquer.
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
        "MuQ : aucun appel de forward n'a fonctionne. "
        f"Derniere erreur : {last_err!r}"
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
        with torch.no_grad():                        # <-- requis : sinon
            hidden = _musicfm_features(model, x, layer)  # grad -> .numpy() KO
        if hidden.dim() == 3:
            hidden = hidden.mean(dim=1)           # (B, D)
        elif hidden.dim() != 2:
            raise TypeError(
                f"MusicFM : sortie de dim {hidden.dim()} "
                f"(shape={tuple(hidden.shape)}) - attendu 2D/3D.")
        embs.append(hidden.detach().cpu().numpy()[0])  # `.detach()` ceinture-bretelles
    return np.mean(embs, axis=0)


def _musicfm_features(model, x, layer):
    """Extrait un tenseur (B, T, D) ou (B, D) depuis MusicFM25Hz.

    - On essaie `get_latent` EN PREMIER : c'est la methode d'embedding
      officielle et elle ne depend pas de `output_hidden_states`.
    - `forward(x, output_hidden_states=True)` est PROBLEMATIQUE sur certains
      clones : `forward` oublie de propager `output_hidden_states` a
      `get_latent`, puis fait `latents["hidden_states"]` -> KeyError. On le
      garde en dernier recours uniquement.
    - On evite `get_mse` : c'est la loss d'entrainement (RVQ), qui exige
      `quantizer_melspec_2048` non initialise ici.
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
        except Exception as e:                # on veut laisser passer tout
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
        "MusicFM : aucune methode d'extraction n'a fonctionne. "
        f"Methodes dispo sur le modele : {methods}\n"
        f"Derniere erreur : {last_err!r}"
    )


def _musicfm_to_tensor(out, layer):
    """Ramene une sortie MusicFM a un tenseur 2D/3D.

    Ordre volontaire : d'abord les MODELOUTPUT (attributs typés), puis les
    dicts (avec acces cle `hidden_states` / `last_hidden_state`), puis les
    tuples/lists. Ainsi un `ModelOutput` HF est traite AVANT sa branche
    `isinstance(..., dict)` (car `ModelOutput` herite d'`OrderedDict`).
    """
    if torch.is_tensor(out):
        return out

    # 1) ModelOutput-like : attributs typés
    hs = getattr(out, "hidden_states", None)
    if hs is not None and not isinstance(hs, (str, bytes)):
        idx = layer if -len(hs) <= layer < len(hs) else len(hs) - 1
        return _musicfm_to_tensor(hs[idx], layer)
    lhs = getattr(out, "last_hidden_state", None)
    if lhs is not None:
        return _musicfm_to_tensor(lhs, layer)

    # 2) dict / ModelOutput passe par le dict-like
    if isinstance(out, dict):
        for k in ("embeddings", "features", "latent", "mse", "x",
                "hidden_states", "last_hidden_state"):
            v = out.get(k)
            if v is not None:
                return _musicfm_to_tensor(v, layer)
        vals = list(out.values())
        if not vals:
            raise TypeError("MusicFM : dict vide.")
        tensor_vals = [v for v in vals if torch.is_tensor(v) and v.dim() >= 2]
        if tensor_vals:
            return _musicfm_to_tensor(tensor_vals[-1], layer)
        idx = layer if 0 <= layer < len(vals) else len(vals) - 1
        return _musicfm_to_tensor(vals[idx], layer)

    # 3) tuples / lists (ex. liste des hidden states couche par couche)
    if isinstance(out, (tuple, list)):
        if not out:
            raise TypeError("MusicFM : sequence vide.")
        idx = layer if 0 <= layer < len(out) else len(out) - 1
        return _musicfm_to_tensor(out[idx], layer)

    raise TypeError(
        f"MusicFM : sortie non reconnue ({type(out)}).")


_EMBEDDERS = {
    "clap": _embed_clap,
    "larger_clap_music": _embed_clap,
    "mert_95m": _embed_mert,
    "mert_330m": _embed_mert,
    "muq_large": _embed_muq,
    "musicfm": _embed_musicfm,
}


# Extracteurs "par chunk" (Axis 1). Ne renvoient pas la moyenne : la LISTE
# des embeddings par chunk. Utilises uniquement par
# `get_embeddings_with_chunks`. Un modele absent de ce dict renvoie
# NotImplementedError sur `get_embeddings_with_chunks`.
_EMBED_CHUNKERS = {
    "clap": _embed_clap_chunks,
    "larger_clap_music": _embed_clap_chunks,
}


# %% Cellule 4-bis - Embedders multi-layers (sweep de couches)
# But : extraire TOUTES les couches d'un seul forward par morceau, puis les
# pooler independamment. Les transformers calculent de toute facon tous les
# hidden states dans une passe ; `layer` n'est qu'une indexation apres coup.
# Ce module ajoute donc un cache multi-layer INDEPENDANT de `layer`.
#
# Limitation : `clap`/`larger_clap_music` n'exposent pas de `hidden_states`
# comparables a du texte ; leur `clap_pool="mean_hidden"` deja existant est
# la voie recommandee pour ce modele-la. MuQ expose `hidden_states` comme
# MERT -- ajouter son embedder ici serait trivial si besoin, mais n'est pas
# fait par defaut (le sweep est surtout demande pour mert_* et musicfm).

def _extract_all_layers(out):
    """Retourne {layer_idx: tenseur} depuis une sortie de modele.

    Strategie (ordre de priorite) :
      1. `out.hidden_states[index]` -> {0..N}
      2. `out.last_hidden_state`    -> {0}
      3. dict-like (`hidden_states` / `last_hidden_state`)
      4. tuple/list de tenseurs      -> traite comme sequence de layers
    Renvoie {} si rien d'exploitable (le caller decide quoi faire).
    """
    if torch.is_tensor(out):
        return {0: out}

    # 1) ModelOutput.hidden_states
    hs = getattr(out, "hidden_states", None)
    if hs is not None and not isinstance(hs, (str, bytes)):
        try:
            n = len(hs)
        except TypeError:
            n = 0
        if n > 0:
            return {i: hs[i] for i in range(n)}

    # 2) ModelOutput.last_hidden_state
    lhs = getattr(out, "last_hidden_state", None)
    if torch.is_tensor(lhs):
        return {0: lhs}

    # 3) dict-like (`ModelOutput` est aussi un dict-like)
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

    # 4) tuple / list : soit les hidden_states en sequence (tous tenseurs),
    #    soit un tuple de sorties HF (recurse sur le dernier element).
    if isinstance(out, (tuple, list)) and out:
        if all(torch.is_tensor(t) and t.dim() >= 2 for t in out):
            return {i: out[i] for i in range(len(out))}
        return _extract_all_layers(out[-1])

    return {}


def _pool_hidden_per_layer(tensor):
    """Pool temporel (B, T, D) -> (B, D), ou (B, D) -> (B, D). None si inattendu."""
    if not torch.is_tensor(tensor):
        return None
    if tensor.dim() == 3:
        return tensor.mean(dim=1)
    if tensor.dim() == 2:
        return tensor
    return None


def _embed_hidden_states_all_layers(handle, path, cfg, pad,
                                   min_tail=None, layers=None):
    """Variante multi-layers de `_embed_hidden_states`.

    Un SEUL forward par chunk ; on poole ensuite chaque hidden state. Le cout
    est celui d'UN forward (contre N pour N appels a `_embed_hidden_states`).
    `layers` : None = toutes les couches disponibles, sinon sous-ensemble de
    labels (indices 0..N dans `hidden_states`).
    """
    sr = int(cfg["sr"])
    chunk_len = int(cfg["chunk_sec"] * sr)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    processor, model = handle["processor"], handle["model"]
    device = _device()
    input_arg = _model_input_arg(model)

    layers_set = None if layers is None else set(int(l) for l in layers)

    per_chunk = []  # liste de dicts {layer_idx: (D,)}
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
                f"{type(model).__name__} n'expose aucun hidden state "
                "exploitable ; sweep multi-layer impossible."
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
    """MERT : variante multi-layers, un seul forward par chunk.

    Wrapper fin au-dessus de `_embed_hidden_states_all_layers` (meme
    politique de padding que `_embed_mert`).
    """
    return _embed_hidden_states_all_layers(
        handle, path, cfg, pad=True,
        min_tail=int(cfg["sr"] * 1.0), layers=layers)


def _musicfm_try_extract_all(model, x):
    """Essaie d'extraire TOUS les hidden states en UN SEUL forward.

    Renvoie {layer_idx: tenseur} si la fast-path fonctionne, sinon `None`
    (le caller bascule sur le per-layer lent).
    """
    # 1) forward classique avec output_hidden_states=True
    try:
        out = model(x, output_hidden_states=True)
        layers = _extract_all_layers(out)
        if layers and len(layers) > 1:
            return layers
    except Exception:
        pass

    # 2) get_latent() sans layer : peut exposer hidden_states selon le clone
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
    """Fallback lent : 1 forward per layer demande.

    Utilise uniquement si `_musicfm_try_extract_all` echoue. Sans `layers`,
    on retombe sur les 12 couches standard du transformer MusicFM (1-indexed,
    coherent avec `cfg["layer"]`).
    """
    if layers is None:
        layers = list(range(1, 13))
        print(f"  [musicfm] fallback per-layer sans liste explicite ; "
              f"essai sur {layers}")
    else:
        print(f"  [musicfm] fallback per-layer : {len(layers)} forwards/track")
    results = {}
    for l in layers:
        cfg_l = dict(cfg)
        cfg_l["layer"] = l
        results[int(l)] = _embed_musicfm(handle, path, cfg_l)
    return results


def _embed_musicfm_all_layers(handle, path, cfg, layers=None):
    """MusicFM : variante multi-layers, fast-path + fallback per-layer."""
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
            # Fast-path indisponible : bascule per-layer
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


# %% Cellule 5 - Cache disque
def _cfg_slug(cfg):
    return "_".join(f"{k}{cfg[k]}" for k in sorted(cfg))


def _model_kwargs_slug(model_name):
    """Suffixe de cache derive de `model_kwargs` (vide si aucun)."""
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
    """Cache multi-layer : INDEPENDANT du `layer` de `embed_cfg`.

    On supprime `layer` de la cle de cache pour que changer le layer choisi
    (mono-layer) n'invalide jamais le sweep multi-layer deja calcule.
    """
    cfg = MODELS[model_name]["embed_cfg"]
    cfg_no_layer = {k: v for k, v in cfg.items() if k != "layer"}
    base = EMBED_ROOT / model_name / playlist_tag / _cfg_slug(cfg_no_layer)
    mk = _model_kwargs_slug(model_name)
    return base / mk if mk else base


def cache_dir_chunks(model_name, playlist_tag):
    """Cache des chunks (Axis 1) : sous-dossier `chunks/` dedie.

    Separe du cache des moyennes (`cache_dir`), donc charger les chunks
    n'invalide JAMAIS le cache de `get_embeddings` et reciproquement.
    """
    return cache_dir(model_name, playlist_tag) / "chunks"


def get_embeddings(model_name, wav_dir, playlist_tag, force=False):
    """Retourne (embeddings L2-normalisees, noms) pour un modele et une playlist.

    - Reutilise le cache disque si `meta.json` correspond au modele, a
      `embed_cfg`, a `model_kwargs` et a `EMBED_VERSION`. Changer de playlist,
      d'`embed_cfg` ou de `model_kwargs` -> recalcul pour CE modele uniquement ;
      changer de metrique -> NON (on relit le cache).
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
    """Comme `get_embeddings` mais retourne AUSSI les embeddings par chunk.

    Axis 1 : permet des similarites fine-grained (MaxSim, top-k mean sur la
    matrice inter-chunks) sans repayer les forwards.

    Parameters
    ----------
    model_name : str
        Cle dans `MODELS`. Doit avoir un extracteur dans `_EMBED_CHUNKERS`
        (`clap`, `larger_clap_music` actuellement).
    wav_dir : str | Path
    playlist_tag : str
    force : bool
        Recalcule et ecrase le cache chunks.

    Returns
    -------
    chunks : list[np.ndarray]
        Liste par morceau, chaque element `(m_i, dim)` L2-normalise par
        ligne (chaque chunk est un vecteur unitaire). `m_i` varie par
        morceau (duree / `chunk_sec`, arrondi superieur, dernier chunk
        eventuellement plus court). Longueur de la liste = n_tracks.
    embeddings : np.ndarray, (n_tracks, dim)
        L2-normalisees, identique a ce que renverrait `get_embeddings` pour
        le meme couple modele/playlist (moyenne des chunks bruts, puis L2).
    names : list[str]
        Ordre des WAV (identique a `get_embeddings`).

    Cache
    -----
    Sous-dossier dedie `chunks/` sous `cache_dir(model_name, playlist_tag)`.
    Version independante `CHUNKS_VERSION`. `force=True` recalcule.

    Notes
    -----
    - Les chunks stockes sont L2-normalises AVANT sauvegarde (cosine sim =
      simple produit scalaire en aval). L'embedding moyen est derive des
      chunks BRUTS (avant normalisation) pour rester strictement identique
      a `get_embeddings` ; les deux sont sauvegardes.
    - Ne modifie PAS le cache des moyennes (`get_embeddings`).
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Modele inconnu : {model_name!r}. Disponibles : {available_models()}"
        )
    if model_name not in _EMBED_CHUNKERS:
        raise NotImplementedError(
            f"Pas d'extracteur de chunks pour {model_name!r}. "
            f"Disponibles : {list(_EMBED_CHUNKERS)}."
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
            flat = np.load(chunks_file)         # deja L2-normalise par ligne
            offsets = np.load(offsets_file)     # (n_tracks + 1,)
            names = [str(n) for n in np.load(names_file)]
            embs = np.load(emb_file)
            chunks = [
                flat[int(offsets[i]):int(offsets[i + 1])]
                for i in range(len(names))
            ]
            n_total = int(offsets[-1])
            print(f"[cache-chunks] {model_name} | {playlist_tag} -> "
                  f"{len(names)} tracks, {n_total} chunks "
                  f"(moy {n_total / max(1, len(names)):.1f}/track), "
                  f"dim={flat.shape[1]}")
            return chunks, embs, names

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Aucun WAV trouve dans {wav_dir}.")

    handle = load_model(model_name)
    chunk_fn = _EMBED_CHUNKERS[model_name]
    cfg = MODELS[model_name]["embed_cfg"]

    t0 = time.time()
    all_chunks_raw = []      # concatenation des chunks bruts
    chunk_counts = []        # nombre de chunks par morceau
    vectors_mean = []        # moyenne brute par morceau (avant L2)
    names = []
    for i, f in enumerate(wav_files, 1):
        cl = chunk_fn(handle, f, cfg)
        if not cl:
            raise RuntimeError(
                f"{model_name} : aucun chunk produit sur {f.name}.")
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
    """Retourne ({layer: (n_tracks, dim)}, noms, [layers]) pour un modele.

    Un SEUL forward par morceau : tous les hidden states sont extraits de la
    meme passe, puis moyennes par couche. Cf. `get_embeddings` pour le
    contrat mono-layer.

    Parameters
    ----------
    model_name : str
        Cle dans `MODELS`. Doit avoir un embedder dans `_ALL_LAYER_EMBEDDERS`
        (`mert_95m`, `mert_330m`, `musicfm` actuellement).
    wav_dir : str | Path
    playlist_tag : str
    force : bool
        Recalcule et ecrase le cache multi-layer.
    layers : list[int] | None
        None = toutes les couches disponibles. List = sous-ensemble (largement
        recommande pour `musicfm` si la fast-path echoue : le fallback
        per-layer coute 1 forward par layer demande).

    Returns
    -------
    embeddings_by_layer : dict {layer_idx: (n_tracks, dim) L2-normalisees}
    names : list[str]
    layers : list[int] ordonnee

    Notes de cache
    --------------
    - Le cache multi-layer ne depend PAS du `layer` de `embed_cfg` : changer
      le layer mono-layer ne declenche JAMAIS un recalcul du sweep.
    - Reutiliser `force=False` apres un sweep renvoie immediatement toutes
      les couches deja calculees. Pour etendre un cache partiel (ex. construit
      avec `layers=[3,6,9,12]`) a davantage de couches, relancer avec
      `force=True`.
    """
    if model_name not in MODELS:
        raise KeyError(
            f"Modele inconnu : {model_name!r}. Disponibles : {available_models()}"
        )
    if model_name not in _ALL_LAYER_EMBEDDERS:
        raise NotImplementedError(
            f"Pas d'embedder multi-layer pour {model_name!r}. "
            f"Disponibles : {list(_ALL_LAYER_EMBEDDERS)}. "
            "(Le sweep multi-layer n'a de sens que pour les modeles exposes "
            "via `hidden_states`, ce qui n'est pas le cas de CLAP.)"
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
                f"(sur {len(cached_layers)} en cache), "
                f"{len(names)} tracks"
            )
            return embeddings_by_layer, names, sorted(embeddings_by_layer)

    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Aucun WAV trouve dans {wav_dir}.")

    handle = load_model(model_name)
    embed_fn = _ALL_LAYER_EMBEDDERS[model_name]
    cfg = MODELS[model_name]["embed_cfg"]

    t0 = time.time()
    per_layer_vectors = {}  # layer -> list of (D,)
    names = []
    for i, f in enumerate(wav_files, 1):
        track_layers = embed_fn(handle, f, cfg, layers=layers)
        if not track_layers:
            raise RuntimeError(
                f"{model_name} : aucune couche extraite sur {f.name}."
            )
        names.append(f.stem)
        for layer_idx, v in track_layers.items():
            per_layer_vectors.setdefault(int(layer_idx), []).append(v)
        if i % 10 == 0 or i == len(wav_files):
            print(f"  [{i}/{len(wav_files)}] {time.time() - t0:.1f}s")

    if not per_layer_vectors:
        raise RuntimeError(
            f"{model_name} : aucune couche extraite. Le forward n'expose pas "
            "de hidden_states exploitables (fallback per-layer necessaire ?)"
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
