# %% [markdown]
# # Diagnostic `larger_clap_music` — tests 6 et 7
#
# Point d'entree dedie au collapse cosinus de `larger_clap_music` sur
# `Playlist_Test`. A lancer APRES avoir execute `Benchmark_Modeles.py`
# cellules 1 -> 5 (WAV + embeddings en cache). AUCUN recalcul de masse.
#
# ## Rappel du diagnostic deja etabli
#
# | observation                      | valeur                                      |
# | -------------------------------- | ------------------------------------------- |
# | ablation pooling                  | `pooler`=0.953 / `mean_hidden`=0.961 (mean) |
# | probe 9 morceaux `clap`           | min=0.532  mean=0.717                       |
# | probe 9 morceaux `larger`         | min=0.920  mean=0.980  (ecrase)             |
# | diff config CLAP                  | preprocessing STRICTEMENT identique         |
#
# Conclusion partielle : ni le pipeline, ni le pooling, ni le preprocessing.
# Reste deux hypotheses :
#   (a) le checkpoint `laion/larger_clap_music` est reellement plat ;
#   (b) un bug specifique au chemin "large" dans `model_zoo` (hidden_size
#       1024 vs 768, mauvais index de pooling, etc.).
#
# ## Ce que ce fichier tranche
#
#   Test 6 : le collapse est-il recuperable par simple centrage
#            (retrait de la moyenne) SANS recalcul ? Lecture cache disque.
#   Test 7 : le pipeline vanilla HuggingFace reproduit-il le collapse en
#            contournant totalement `model_zoo` ? Reponse directe sur (a)/(b).
#
# Tous les outputs ici sont deterministes sauf le test 7 (le feature extractor
# CLAP est en `rand_trunc`, variance attendue < 0.01 sur min/mean/max).

# %% Cellule 1 - Bootstrap
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:
    _HERE = Path.cwd()

for _p in (_HERE / "notebooks", _HERE, Path.cwd() / "notebooks", Path.cwd()):
    if (_p / "data_prep.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# %% Cellule 2 - Configuration
PLAYLIST_NAME = "Playlist_Test"
SUBDIRS = ()

CONTROL = "clap"
SUSPECT = "larger_clap_music"

# Les 9 morceaux du probe (identiques a ceux de la cellule 8 benchmark).
PROBE_STEMS = [
    "City_Pop__Miki Matsubara (松原みき) - ハロートゥデイ～Hello Today",
    "House__Dj Streaks - I Can't Even Lie [HZRX]",
    "Rock__Dire Straits - Sultans Of Swing (Official Music Video)",
    "Rock__Elton John - Rocket Man (Official Music Video)",
    "Rock__Fortunate Son",
    "Synthwave__Gradual Shift",
    "Synthwave__Nec Minus Ultra",
    "Trance__[PREMIERE] Kichta - Over Me",
    "Trance__real fellas (Extended Mix)",
]


# %% Cellule 3 - WAVs (idempotent)
from data_prep import ensure_wavs

wav_dir, run_tag = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
print(f"WAV dir : {wav_dir}")
print(f"Run tag : {run_tag}")


# %% Cellule 4 - TEST 6 : centrage, 0 recalcul
#
# On lit le cache disque. Si le cache n'est pas pret pour le tag courant, on
# REFUSE de recalculer : on imprime la marche a suivre et on passe.
#
# Rationale du centrage : pour un trieur, on a toujours la playlist complete,
# donc `E.mean(0)` est toujours disponible au moment de calculer la sim.
# Retirer la moyenne supprime 80 % de l'anisotropie typique des embeddings
# audio-texte et coute 0 s.
from pathlib import Path
import numpy as np
import json

from model_zoo import get_embeddings, cache_dir, MODELS, EMBED_VERSION
from benchmark_metrics import knn_same_genre, auc_same_genre


def _l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _cache_will_hit(model_name, tag):
    """Pre-valide `meta.json` avec la MEME logique que `get_embeddings` : si
    ce test passe, `get_embeddings(..., force=False)` ne fera AUCUN forward.
    """
    try:
        d = cache_dir(model_name, tag)
    except Exception:
        return False
    files = ("embeddings.npy", "names.npy", "meta.json")
    if not all((d / f).exists() for f in files):
        return False
    try:
        meta = json.loads((d / "meta.json").read_text())
    except Exception:
        return False
    expected = MODELS[model_name]
    return (
        meta.get("model_id") == expected["model_id"]
        and meta.get("embed_cfg") == expected["embed_cfg"]
        and (meta.get("model_kwargs") or {}) == (expected.get("model_kwargs") or {})
        and meta.get("version") == EMBED_VERSION
    )


def _variants(embeddings):
    return {
        "brut":         embeddings,
        "centre":       embeddings - embeddings.mean(0),
        "centre+norme": _l2(embeddings - embeddings.mean(0)),
    }


def _eval(embeddings, names):
    labels = [n.split("__")[0] for n in names]
    rows = {}
    for tag, Ec in _variants(embeddings).items():
        S = _l2(Ec) @ _l2(Ec).T
        iu = np.triu_indices_from(S, 1)
        rows[tag] = {
            "knn@1":    knn_same_genre(labels, S, k=1),
            "knn@5":    knn_same_genre(labels, S, k=5),
            "auc":      auc_same_genre(labels, S),
            "sim_min":  float(S[iu].min()),
            "sim_mean": float(S[iu].mean()),
            "sim_max":  float(S[iu].max()),
        }
    return rows


print("=== TEST 6 : centrage, sur embeddings en cache (0 recalcul) ===")
print(f"tag playlist : {run_tag!r}\n")

test6 = {}
for mdl in (CONTROL, SUSPECT):
    if not _cache_will_hit(mdl, run_tag):
        print(f"[{mdl}] cache absent ou invalide pour tag={run_tag!r}")
        print("  -> Lance les cellules 4 puis 5 de Benchmark_Modeles.py")
        print("     (force=False, ~30 s au total, pas d'heure de calcul).")
        print()
        continue
    emb, names = get_embeddings(mdl, wav_dir, run_tag, force=False)
    test6[mdl] = _eval(emb, names)
    print(f"[{mdl}] n={emb.shape[0]}  dim={emb.shape[1]}")
    print(f"  {'variante':14s} {'kNN@1':>6s} {'kNN@5':>6s} {'AUC':>6s} "
          f"{'sim_min':>8s} {'sim_mean':>9s} {'sim_max':>8s}")
    for tag in ("brut", "centre", "centre+norme"):
        v = test6[mdl][tag]
        print(f"  {tag:14s} {v['knn@1']:6.3f} {v['knn@5']:6.3f} {v['auc']:6.3f} "
              f"{v['sim_min']:8.3f} {v['sim_mean']:9.3f} {v['sim_max']:8.3f}")
    print()

if SUSPECT in test6:
    gain = (test6[SUSPECT]["centre+norme"]["knn@1"]
            - test6[SUSPECT]["brut"]["knn@1"])
    print("--- Lecture ---")
    if gain > 0.15:
        print(f"  gain kNN@1 = {gain:+.3f} -> recuperable par centrage pur.")
        print("  Action : centrer + normaliser dans compute_sim pour ce modele.")
    elif gain > 0.05:
        print(f"  gain kNN@1 = {gain:+.3f} -> marginal, a confirmer par test 7.")
    else:
        print(f"  gain kNN@1 = {gain:+.3f} -> centrage insuffisant, test 7.")


# %% Cellule 5 - TEST 7 : pipeline vanilla HuggingFace (independant du cache)
#
# On recharge HF en direct (ClapModel + AutoProcessor), sur les 9 morceaux du
# probe, SANS passer par model_zoo. But : isoler "checkpoint plat" de
# "bug de chargement dans model_zoo".
#
# Regarde le nombre de parametres affiche :
#   - clap-htsat-unfused : ~150M attendus
#   - larger_clap_music  : ~320M attendus
# Si les deux affichent ~150M, le chargement de "larger" est en cause.
import time
import unicodedata
import difflib
import numpy as np
import soundfile as sf
import torch
from pathlib import Path

from transformers import ClapModel, AutoProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_warning()      # on veut voir les init "newly initialized"

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _norm_stem(s):
    """Normalise un nom pour un matching tolerant aux variantes Unicode.

    Les titres japonais contiennent souvent des caracteres visuellement
    identiques mais distincts en Unicode (tilde pleine-largeur U+FF5E vs
    wave-dash U+301C vs ASCII '~', tirets, apostrophes typographiques).
    Un simple copier/coller d'un affichage peut donc produire un stem qui
    differe du nom sur disque, alors que le fichier existe bel et bien.
    """
    s = unicodedata.normalize("NFC", str(s))
    for a, b in (
        ("\uff5e", "~"), ("\u301c", "~"), ("\u223c", "~"),
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
        ("\u2010", "-"), ("\u2011", "-"), ("\u2012", "-"),
        ("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-"),
    ):
        s = s.replace(a, b)
    s = " ".join(s.split())             # compacte les espaces multiples
    return s.casefold()


def _read_probe(wav_dir, stems):
    """Charge les audios du probe en tolerant les ecarts de nommage.

    Retourne `(audios, noms_reels)` : `noms_reels` sont les stems EFFECTIFS
    lus sur disque (utilises pour l'affichage), et non les chaines recopiees.
    """
    wav_dir = Path(wav_dir)
    if not wav_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier WAV introuvable : {wav_dir}\n"
            f"  resolu : {wav_dir.resolve()}"
        )

    files = sorted(wav_dir.glob("*.wav"))
    if not files:
        raise FileNotFoundError(
            f"Aucun fichier .wav dans {wav_dir.resolve()}"
        )

    by_norm = {_norm_stem(p.stem): p for p in files}

    audios, matched, missing = [], [], []
    for s in stems:
        direct = wav_dir / f"{s}.wav"
        if direct.exists():
            hit, matched_stem = direct, s
        else:
            hit = by_norm.get(_norm_stem(s))
            if hit is None:
                close = difflib.get_close_matches(
                    _norm_stem(s), list(by_norm), n=1, cutoff=0.60)
                if close:
                    hit = by_norm[close[0]]
            if hit is None:
                missing.append(s)
                continue
            matched_stem = hit.stem
            print(f"  [match] {s!r}\n       -> {matched_stem!r}")

        y, sr = sf.read(hit, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 48000:
            raise ValueError(f"{hit.name}: sr={sr}, attendu 48000")
        audios.append(y)
        matched.append(matched_stem)

    if missing:
        avail = "\n  ".join(p.stem for p in files)
        raise FileNotFoundError(
            "Morceaux du probe introuvables :\n  "
            + "\n  ".join(missing)
            + f"\n\nDossier : {wav_dir.resolve()}"
            + f"\n{len(files)} fichiers presents :\n  {avail}"
        )
    return audios, matched


def _short(name):
    if "__" in name:
        g, t = name.split("__", 1)
        return f"{g}: {t[:42]}"
    return name[:42]


def _print_pairs(S, names, n=5):
    pairs = [(float(S[i, j]), i, j)
             for i in range(len(S)) for j in range(i + 1, len(S))]
    pairs.sort()
    print(f"  -- {n} paires LES PLUS ELOIGNEES --")
    for s, i, j in pairs[:n]:
        print(f"    {s:.3f}  {_short(names[i])}")
        print(f"           vs  {_short(names[j])}")
    print(f"  -- {n} paires LES PLUS PROCHES --")
    for s, i, j in pairs[-n:][::-1]:
        print(f"    {s:.3f}  {_short(names[i])}")
        print(f"           vs  {_short(names[j])}")


def _vanilla(model_id, audios, names):
    print(f"[vanilla] {model_id}  (device={DEV})")
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(model_id)
    mdl = ClapModel.from_pretrained(model_id).eval().to(DEV)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  processor : {type(proc).__name__}")
    print(f"  modele    : {type(mdl).__name__}  "
          f"({n_params/1e6:.1f}M parametres)")
    inp = proc(audios=audios, sampling_rate=48000, return_tensors="pt").to(DEV)
    with torch.no_grad():
        E = mdl.get_audio_features(**inp).float().cpu().numpy()
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    S = E @ E.T
    iu = np.triu_indices_from(S, 1)
    print(f"  sim cosinus (9x9) : min={S[iu].min():.3f}  "
          f"mean={S[iu].mean():.3f}  max={S[iu].max():.3f}  "
          f"({time.time() - t0:.1f}s)")
    _print_pairs(S, names)
    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return S, n_params


print("=== TEST 7 : pipeline vanilla HF (probe 9 morceaux) ===")
audios, names = _read_probe(wav_dir, PROBE_STEMS)
print(f"{len(audios)} morceaux charges sur {DEV}\n")

test7 = {}
for mid in ("laion/clap-htsat-unfused", "laion/larger_clap_music"):
    try:
        S, n = _vanilla(mid, audios, names)
        test7[mid] = {"S": S, "n_params": n}
    except Exception as e:
        print(f"[ERREUR] {mid} : {e!r}")
    print()


# %% Cellule 6 - Synthese lisible
print("=== SYNTHESE ===")
if "laion/clap-htsat-unfused" in test7:
    S = test7["laion/clap-htsat-unfused"]["S"]
    iu = np.triu_indices_from(S, 1)
    print(f"vanilla clap                "
          f"min={S[iu].min():.3f}  mean={S[iu].mean():.3f}  "
          f"({test7['laion/clap-htsat-unfused']['n_params']/1e6:.1f}M)")
if "laion/larger_clap_music" in test7:
    S = test7["laion/larger_clap_music"]["S"]
    iu = np.triu_indices_from(S, 1)
    print(f"vanilla larger_clap_music   "
          f"min={S[iu].min():.3f}  mean={S[iu].mean():.3f}  "
          f"({test7['laion/larger_clap_music']['n_params']/1e6:.1f}M)")

print()
print("Lecture :")
if "laion/larger_clap_music" in test7:
    S = test7["laion/larger_clap_music"]["S"]
    iu = np.triu_indices_from(S, 1)
    if S[iu].min() < 0.75:
        print("  -> vanilla larger DESCEND. Le bug est dans model_zoo")
        print("     (hidden_size 1024 mal traite). Corriger, puis recalcul")
        print("     de `larger_clap_music` UNIQUEMENT.")
    else:
        print("  -> vanilla larger RESTE ecrase. Le checkpoint est plat.")
        print("     Voir gain du centrage (test 6) :")
        print("       gain > 0.15 -> garder avec centrage, AUCUN recalcul.")
        print("       gain <= 0.15 -> retirer `larger_clap_music` du test.")
# %%
