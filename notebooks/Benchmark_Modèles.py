# %% [markdown]
# # Benchmark des modeles d'embedding
#
# Point d'entree : teste plusieurs modeles sur la MEME playlist et compare les
# metriques de la cellule 13-A (qualite de la geometrie) et les vues de la
# cellule 14 (heatmap cosinus + top-k voisins).
#
# Ce script NE produit PAS d'algorithme de tri : il evalue uniquement les
# embeddings.
#
# Pipeline :
#   1. `data_prep.ensure_wavs` garantit les WAV (idempotent, deja convertis).
#   2. `model_zoo.get_embeddings` calcule OU recharge depuis le cache. Le cache
#      est cle par (modele, playlist, embed_cfg, version) : changer de playlist,
#      d'hyperparametre d'embedding ou de logique d'embedding recalcule ;
#      changer de metrique NON.
#   3. Rapport de geometrie par modele + tableau comparatif.
#   4. Selection du modele a explorer visuellement.
#   5. Diagnostics `larger_clap_music` (cellule 8, sans recalcul).
#
# Les modeles sont liberes (RAM/VRAM) apres chaque calcul d'embeddings pour
# pouvoir enchainer MERT-330M / MuQ-large / MusicFM sur la meme machine.
#
# RAPPEL : les modules .py (`model_zoo`, `data_prep`, `benchmark_metrics`,
# `clap_diagnostics`) s'executent a l'import. Il ne faut PAS lancer leurs
# cellules a la main. Si un modele est signale "inconnu" alors qu'il est dans
# `MODELS_TO_TEST`, c'est qu'un ancien `model_zoo` est encore en cache dans le
# kernel Jupyter : redemarrer le kernel, puis relancer les cellules 1 -> 4.

# %% Cellule 1 - Bootstrap des imports
# Permet d'importer data_prep/model_zoo/benchmark_metrics/clap_diagnostics
# que le script soit lance depuis la racine du projet ou depuis notebooks/.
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
SUBDIRS = ()                        # () = tous les sous-dossiers

# Modeles a comparer. `mert_95m` correspond a l'ancien "mert".
MODELS_TO_TEST = [
    "clap",
    "larger_clap_music",
    "mert_95m",
    "mert_330m",
    "muq_large",
    "musicfm",
]

FORCE_RECOMPUTE = False             # True = recalcule les embeddings
FREE_MODEL_AFTER_EMBED = True       # libere la RAM/VRAM apres chaque modele


# %% Cellule 3 - Verification du registre de modeles
# Garde-fou contre le cas classique : un kernel Jupyter qui a deja importe un
# ANCIENNE version de model_zoo (a 2 modeles) garde l'ancien objet en memoire.
# On affiche le fichier reellement importe et on valide les noms demandes.
import model_zoo
from model_zoo import available_models

_known = available_models()
print(f"model_zoo importe depuis : {Path(model_zoo.__file__).resolve()}")
print(f"Modeles disponibles      : {_known}")

_unknown = [m for m in MODELS_TO_TEST if m not in _known]
if _unknown:
    raise RuntimeError(
        f"Modele(s) absent(s) du registre : {_unknown}\n"
        f"Disponibles : {_known}\n"
        f"Fichier importe : {Path(model_zoo.__file__).resolve()}\n"
        "Correctifs possibles :\n"
        "  1) Redemarrer le kernel Jupyter (un module deja importe n'est "
        "jamais rechargé).\n"
        "  2) Verifier que le fichier ci-dessus est bien "
        "notebooks/model_zoo.py (et pas une copie ailleurs).\n"
        "  3) Relancer la cellule 1 (bootstrap) puis cette cellule."
    )


# %% Cellule 4 - Preparation des WAV (idempotent)
from data_prep import ensure_wavs

wav_dir, run_tag = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
print(f"WAV dir  : {wav_dir}")
print(f"Run tag  : {run_tag}")


# %% Cellule 5 - Embeddings + similarite (avec cache)
# Un echec sur un modele (paquet manquant, OOM, etc.) n'arrete pas les autres.
from model_zoo import get_embeddings, unload_model
from benchmark_metrics import compute_sim

results = {}   # model_name -> {embeddings, names, sim}
failed = {}    # model_name -> message d'erreur

for name in MODELS_TO_TEST:
    try:
        embeddings, names = get_embeddings(
            name, wav_dir, run_tag, force=FORCE_RECOMPUTE)
        results[name] = {
            "embeddings": embeddings,
            "names": names,
            "sim": compute_sim(embeddings),
        }
    except Exception as e:
        failed[name] = repr(e)
        print(f"[ERREUR] {name} : {e}")
    finally:
        if FREE_MODEL_AFTER_EMBED:
            unload_model(name)

if failed:
    print("\nModeles en echec :")
    for k, v in failed.items():
        print(f"  - {k}: {v}")

if not results:
    raise RuntimeError("Aucun modele n'a pu produire d'embeddings.")


# %% Cellule 6 - Comparatif qualite de la geometrie
from benchmark_metrics import geometry_report

summary = {}
for name in results:
    r = results[name]
    summary[name] = geometry_report(name, r["names"], r["sim"])

print("\n=== Comparatif ===")
print(f"{'modele':22s} {'n':>4s} {'dim':>4s} "
      f"{'kNN@1':>8s} {'kNN@5':>8s} {'AUC':>8s}")
for name in results:
    r = results[name]
    s = summary[name]
    print(f"{name:22s} {r['embeddings'].shape[0]:4d} "
          f"{r['embeddings'].shape[1]:4d} "
          f"{s['knn@1']:8.3f} {s['knn@5']:8.3f} {s['auc']:8.3f}")


# %% Cellule 7 - Exploration visuelle (heatmap + top-k) par modele
# Un SEUL arbre de widgets stable (modele + reference + k), affiche au niveau
# racine. Chaque changement met a jour les figures en place, sans recreer de
# widgets ni imbriquer d'Output : c'est ce qui garantit que le Dropdown
# "Reference" reste visible et que le radial s'actualise a chaque morceau.
from IPython.display import display
from benchmark_metrics import build_explorer

display(build_explorer(results))


# %% Cellule 8 - Diagnostics `larger_clap_music` (AUCUN recalcul d'embeddings)
#
# Tous les diagnostics ci-dessous lisent UNIQUEMENT `results[...]["sim"]`,
# qui est deja en memoire, ou recharge en un `np.load()` depuis le cache
# disque. AUCUN forward, AUCUNE conversion, AUCUN telechargement de poids.
# Le message "[cache] ..." imprime au chargement le confirme.
#
# Niveaux fournis par `clap_diagnostics` :
#   - Niveau 1 (instantané)          : sims, hubness, rang effectif, gap genre
#   - Niveau 2 (~5 s)                : diff de config entre les deux CLAP
#   - Niveau 3 (~1-2 min / modele)   : probe cible sur 2-4 morceaux
#
# Niveau 1 suffit pour le diagnostic principal. Niveaux 2 et 3 en commentaire
# en bas, a activer seulement si le niveau 1 ne suffit pas.

import clap_diagnostics as diag

# --- Recuperation de `results` : memoire en priorite, SINON cache disque ---
try:
    _results = results
    print(f"resultats en memoire : {list(_results)}")
except NameError:
    try:
        _playlist = PLAYLIST_NAME
        _subdirs = SUBDIRS
        _models = MODELS_TO_TEST
    except NameError:
        _playlist = "Playlist_Test"
        _subdirs = ()
        _models = ["clap", "larger_clap_music", "mert_95m",
                   "mert_330m", "muq_large", "musicfm"]
        print(f"config non trouvee, fallback : {_playlist}, {_models}")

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
            }
        except Exception as _e:
            print(f"[skip] {_name} : {_e}")
    print(f"resultats charges depuis le cache : {list(_results)}")

# --- Niveau 1 : diagnostics instantanes ---
_diagnostics = diag.run_all_instant(_results, show_matrix=True)

# --- Niveau 2 (optionnel) : diff de config CLAP, ~5 s, aucun poids charge ---
# diag.clap_config_diff()

# --- Niveau 3 (optionnel) : probe cible, ~1-2 min / modele ---
# _wav_dir, _ = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
# _probe = diag.probe_forward(
#     models=("clap", "larger_clap_music"),
#     wav_dir=_wav_dir, n_pairs=4)
# diag.probe_report(_probe)
# %%
