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
#      est cle par (modele, playlist, embed_cfg, model_kwargs, version) :
#      changer de playlist, d'hyperparametre d'embedding, d'option de pooling
#      ou de logique d'embedding recalcule CE modele ; changer de metrique NON.
#   3. Rapport de geometrie par modele + tableau comparatif.
#   4. Selection du modele a explorer visuellement.
#   5. Diagnostics (cellule 8, sans recalcul).
#   6. Sweep de layer sur mert_95m / mert_330m / musicfm (cellules 9-10),
#      qui realise UN SEUL forward par morceau et cache les couches.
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

# `center_l2` (centrage + renorm L2) est desormais fourni par
# `benchmark_metrics.center_l2` : plus de def locale, une seule source de
# verite pour la version utilisee par le sweep et par les cellules ci-dessous.


# %% Cellule 2 - Configuration
PLAYLIST_NAME = "Playlist_Test"
SUBDIRS = ()                        # () = tous les sous-dossiers

# Modeles a comparer. `mert_95m` correspond a l'ancien "mert".
MODELS_TO_TEST = [
    "clap",
    "mert_95m",
    "mert_330m",
    "muq_large",
    "musicfm",
]

FORCE_RECOMPUTE = False             # True = recalcule les embeddings
FREE_MODEL_AFTER_EMBED = True       # libere la RAM/VRAM apres chaque modele

# Centrage + renorm L2 : calcule EN PLUS du cosinus brut, jamais a la place.
# Le cache disque reste brut => aucune invalidation, tous les embeddings sont
# relus tels quels puis transformes post-load. Ce toggle choisit UNIQUEMENT la
# version utilisee par l'exploration visuelle (cellule 7), par les
# diagnostics niveau 1 (cellule 8) et par le sweep de layer (cellules 9-10) ;
# la cellule 6 affiche TOUJOURS les deux.
USE_CENTERED_SIM = True

# Pour tester un pooling CLAP alternatif sans invalider les autres caches,
# ajouter `"model_kwargs": {"clap_pool": "mean_hidden"}` au modele concerne
# dans `model_zoo.MODELS`, ou basculer dynamiquement (voir cellule 8,
# `clap_pool_ablation`). Une valeur non vide cree un sous-dossier de cache
# dedie, donc les autres modeles ne sont pas affectes.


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


# %% Cellule 5 - Embeddings + similarite (brut + centre) avec cache
# Un echec sur un modele (paquet manquant, OOM, etc.) n'arrete pas les autres.
# On stocke les DEUX sims : `sim` (cosine brute, ref. historique) et
# `sim_centered` (cosine sur embeddings centres + L2). Le cache disque n'est
# jamais modifie : centrage applique post-load, donc pas d'invalidation.
#
# `MODEL_LAYERS` impose une couche PRECISE pour certains modeles, au lieu du
# `layer` par defaut de `embed_cfg` (qui correspond a la DERNIERE couche
# cachee : 12 pour mert_95m, 24 pour mert_330m). La couche est extraite du
# cache multi-layer deja rempli par la cellule 9 (`get_embeddings_all_layers`,
# INDEPENDANT du `layer` de `embed_cfg`) : AUCUN recalcul d'embeddings, aucun
# forward. Valeur None = garder le layer par defaut (cache mono-couche).
from model_zoo import get_embeddings, get_embeddings_all_layers, unload_model
from benchmark_metrics import compute_sim, center_l2

# Couches retenues d'apres le sweep de la cellule 9 (metriques centrees) :
#   mert_95m  : layer 7  -> 0.867 / 0.720 / 0.901 (best kNN@1, kNN@5 et AUC
#               quasi au niveau du layer 6) ; le defaut (12) donnait
#               0.700 / 0.563 / 0.800.
#   mert_330m : layer 10 -> 0.817 / 0.773 / 0.888 (best kNN@5, kNN@1 a
#               egalite avec 8/9, AUC a ~0.001 de 9) ; le defaut (24) donnait
#               0.767 / 0.607 / 0.849.
MODEL_LAYERS = {
    "mert_95m": 7,
    "mert_330m": 10,
}

results = {}   # model_name -> {embeddings, names, sim, sim_centered, layer}
failed = {}    # model_name -> message d'erreur

for name in MODELS_TO_TEST:
    try:
        _layer = MODEL_LAYERS.get(name)
        if _layer is not None:
            # Lecture du cache multi-layer (independant du `layer` de
            # embed_cfg) : on n'ajoute que le chargement numpy, aucun forward.
            _embs_by_layer, names, _ = get_embeddings_all_layers(
                name, wav_dir, run_tag, force=False)
            if _layer not in _embs_by_layer:
                raise KeyError(
                    f"layer {_layer} absent du cache multi-layer de {name} "
                    f"(disponibles : {sorted(_embs_by_layer)}) ; relancer la "
                    f"cellule 9 avec force=True pour l'ajouter au cache.")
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


# %% Cellule 6 - Comparatif qualite : brut vs centre + L2
# Trois tableaux : (a) brut, (b) centre, (c) delta signe. Le delta est la
# seule colonne qui compte pour decider si le centrage vaut le coup.
# La colonne `layer` rappelle la couche reellement utilisee pour chaque
# modele ("def." = layer par defaut de `embed_cfg`, sinon la couche imposee
# via `MODEL_LAYERS` dans la cellule 5).
from benchmark_metrics import geometry_report

summary = {}
for name in results:
    r = results[name]
    summary[name] = {
        "raw": geometry_report(
            f"{name} (brut)", r["names"], r["sim"]),
        "centered": geometry_report(
            f"{name} (centre)", r["names"], r["sim_centered"]),
    }


def _layer_label(name):
    _lyr = results[name].get("layer")
    return "def." if _lyr is None else str(_lyr)


print("\n=== Comparatif (brut) ===")
print(f"{'modele':22s} {'layer':>5s} {'n':>4s} {'dim':>4s} "
      f"{'kNN@1':>8s} {'kNN@5':>8s} {'AUC':>8s}")
for name in results:
    r = results[name]
    s = summary[name]["raw"]
    print(f"{name:22s} {_layer_label(name):>5s} "
          f"{r['embeddings'].shape[0]:4d} {r['embeddings'].shape[1]:4d} "
          f"{s['knn@1']:8.3f} {s['knn@5']:8.3f} {s['auc']:8.3f}")

print("\n=== Comparatif (centre + L2) ===")
print(f"{'modele':22s} {'layer':>5s} {'n':>4s} {'dim':>4s} "
      f"{'kNN@1':>8s} {'kNN@5':>8s} {'AUC':>8s}")
for name in results:
    r = results[name]
    s = summary[name]["centered"]
    print(f"{name:22s} {_layer_label(name):>5s} "
          f"{r['embeddings'].shape[0]:4d} {r['embeddings'].shape[1]:4d} "
          f"{s['knn@1']:8.3f} {s['knn@5']:8.3f} {s['auc']:8.3f}")

print("\n=== Delta (centre - brut) ===")
print(f"{'modele':22s} {'layer':>5s} "
      f"{'d_kNN@1':>9s} {'d_kNN@5':>9s} {'d_AUC':>9s}")
for name in results:
    a = summary[name]["raw"]
    b = summary[name]["centered"]
    print(f"{name:22s} {_layer_label(name):>5s} "
          f"{b['knn@1'] - a['knn@1']:>+9.3f} "
          f"{b['knn@5'] - a['knn@5']:>+9.3f} "
          f"{b['auc']   - a['auc']:>+9.3f}")


# %% Cellule 7 - Exploration visuelle (brut ou centre selon USE_CENTERED_SIM)
# Un SEUL arbre de widgets stable (modele + reference + k), affiche au niveau
# racine. Chaque changement met a jour les figures en place, sans recreer de
# widgets ni imbriquer d'Output : c'est ce qui garantit que le Dropdown
# "Reference" reste visible et que le radial s'actualise a chaque morceau.
from IPython.display import display
from benchmark_metrics import build_explorer

_sim_key = "sim_centered" if globals().get("USE_CENTERED_SIM", True) else "sim"
print(f"exploration sur : {_sim_key}")
_explore_results = {
    n: {**r, "sim": r[_sim_key]} for n, r in results.items()
}
display(build_explorer(_explore_results))


# %% Cellule 8 - Diagnostics (AUCUN recalcul d'embeddings)
#
# Tous les diagnostics ci-dessous lisent UNIQUEMENT `results[...]["sim"]`
# (ou `sim_centered` selon USE_CENTERED_SIM), qui est deja en memoire, ou
# recharge en un `np.load()` depuis le cache disque. AUCUN forward, AUCUNE
# conversion, AUCUN telechargement de poids, sauf pour les etapes 1 et 2
# ci-dessous (ablation et probe), explicites.
#
# PREREQUIS : les cellules 4 ET 5 doivent avoir ete executees dans le kernel
# courant. Sinon `results` n'existe pas et les imports ci-dessous sont la
# seule chose qui empeche les `NameError`. On les rend explicites pour que
# le fallback "cache disque" fonctionne aussi dans un kernel neuf.
#
# Etapes sur `larger_clap_music` :
#   - Niveau 1 (instantané)          : sims, hubness, rang effectif, gap genre
#   - Niveau 2 (~5 s)                : diff de config entre les deux CLAP
#   - Étape 1 (~30 s)                : ablation pooling pooler vs mean_hidden
#   - Étape 2 (~2-3 min / modele)    : probe cible sur 2-4 paires
#
# Niveau 1 suffit pour le diagnostic principal. Les etapes ci-dessous en
# commentaire/actives en bas, a lancer dans l'ordre.

import clap_diagnostics as diag

# Imports requis par le fallback ci-dessous (kernel ou cellule 4/5 sautee).
from data_prep import ensure_wavs
from model_zoo import get_embeddings, cache_dir
from benchmark_metrics import compute_sim

# --- Resolution de la config (robuste au kernel neuf) ---
try:
    _playlist = PLAYLIST_NAME
    _subdirs = SUBDIRS
except NameError:
    _playlist = "Playlist_Test"
    _subdirs = ()
    print(f"config non trouvee, fallback : {_playlist}, {_subdirs}")

try:
    _use_centered = USE_CENTERED_SIM
except NameError:
    _use_centered = True

# --- Recuperation de `results` : memoire en priorite, SINON cache disque ---
try:
    _results = results
    print(f"resultats en memoire : {list(_results)}")
except NameError:
    try:
        _models = MODELS_TO_TEST
    except NameError:
        _models = ["clap", "larger_clap_music", "mert_95m",
                   "mert_330m", "muq_large", "musicfm"]
        print(f"config non trouvee, fallback modeles : {_models}")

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
            print(f"[skip] {_name} : {_e}")
    print(f"resultats charges depuis le cache : {list(_results)}")

    if not _results:
        print("\n[WARN] aucun embedding disponible — diagnostics impossibles.")
        print("Causes possibles :")
        print("  - les cellules 4 et/ou 5 n'ont pas ete executees dans ce")
        print("    kernel (le fallback ci-dessus a tente le cache disque) ;")
        print("  - le cache disque est absent ou invalide (version/meta).")
        print("Action : relancer les cellules 4 puis 5, PUIS cette cellule.")
        print("        (aucun recalcul de masse : force=False lit le cache).")

# --- Vue alignee sur USE_CENTERED_SIM pour les diagnostics niveau 1 ---
_sim_key = "sim_centered" if _use_centered else "sim"
print(f"diagnostics sur : {_sim_key}")
_diag_results = {
    n: {**r, "sim": r.get(_sim_key, r["sim"])} for n, r in _results.items()
}

# --- Niveau 1 : diagnostics instantanes ---
# _diagnostics = diag.run_all_instant(_diag_results, show_matrix=True)

# --- Niveau 2 (optionnel) : diff de config CLAP, ~5 s, aucun poids charge ---
# diag.clap_config_diff()

_wav_dir, _ = ensure_wavs(_playlist, _subdirs)

# === Étape 1 (~30 s) : ablation pooling sur `larger_clap_music` ===
# Compare `pooler` vs `mean_hidden` sur ~12 morceaux, sans ecriture cache
# ni modification permanente de `MODELS` (la config est restauree en sortie).
_ablation = diag.clap_pool_ablation(
    model_name="larger_clap_music", wav_dir=_wav_dir, n_tracks=12)
diag.clap_pool_ablation_report(_ablation)

# === Étape 2 (~2-3 min) : probe sur ~4 paires / modele ===
# Pour tester `mean_hidden` ici, basculer temporairement avant de relancer :
#     from model_zoo import MODELS
#     MODELS["larger_clap_music"]["model_kwargs"] = {"clap_pool": "mean_hidden"}
# Pour rendre le fix permanent, declarer
#     "model_kwargs": {"clap_pool": "mean_hidden"}
# dans la definition de `larger_clap_music` (model_zoo.py) et relancer la
# cellule 5 avec FORCE_RECOMPUTE=True (un sous-dossier de cache dedie sera
# cree, sans toucher aux autres modeles).
_probe = diag.probe_forward(
    models=("clap", "larger_clap_music"),
    wav_dir=_wav_dir, n_pairs=4)
diag.probe_report(_probe)


# %% Cellule 9 - Sweep de layer (mert_95m / mert_330m / musicfm)
# Objectif : evaluer chaque couche cachee SANS repayer le forward pour chaque
# layer. `get_embeddings_all_layers` fait UN SEUL forward par morceau et en
# extrait toutes les couches (les transformers calculent tous les hidden
# states dans la meme passe). Le cache multi-layer est INDEPENDANT du `layer`
# de `embed_cfg` : changer le layer apres un sweep ne recalcule rien.
#
# Notes de cout (CPU) :
#   - MERT (HF, `output_hidden_states=True`) : sweep quasi gratuit (meme
#     cout qu'une seule couche, plus le pooling par couche ~negligeable).
#   - MusicFM : la fast-path ne marche que si le clone installe propage
#     correctement `output_hidden_states` a `get_latent` ; sinon fallback
#     per-layer (1 forward / layer demande). On borne par defaut a
#     [3, 6, 9, 12] pour eviter 12x le cout.
#
# Le parametre `layers` filtre les couches a garder (None = toutes). Utiliser
# `force=True` pour etendre un cache partiel a de nouvelles couches.
from model_zoo import get_embeddings_all_layers, unload_model
from benchmark_metrics import sweep_layers_report, plot_sweep_layers

# None = toutes les couches disponibles ; list = sous-ensemble.
SWEEP_TARGETS = {
    "mert_95m": None,
    "mert_330m": None,
    # `musicfm` : borné par defaut. Mettre `None` si vous savez que la
    # fast-path marche sur votre clone (le script le signalera dans la
    # sortie : "fallback per-layer" vs extraction single-pass).
    "musicfm": [3, 6, 9, 12],
}

sweep_results = {}   # model -> {layer: metrics}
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
        print(f"[ERREUR sweep] {_name} : {_e}")
    finally:
        # Ne pas saturer la RAM/VRAM : MusicFM-large + MERT-330M ensemble
        # sur CPU peuvent etre lourds.
        unload_model(_name)


# %% Cellule 10 - Visualisation du sweep (metriques vs layer)
# Une figure par modele : kNN@1, kNN@5, AUC. Utile pour reperer la couche
# qui maximise l'une des metriques (le "meilleur layer" est aussi imprime
# par `sweep_layers_report` ci-dessus).
from benchmark_metrics import plot_sweep_layers

if "sweep_results" not in globals() or not sweep_results:
    print("[skip] lancer d'abord la cellule 9 (sweep_results vide).")
else:
    for _name, _res in sweep_results.items():
        plot_sweep_layers(_res, _name)
# %%
