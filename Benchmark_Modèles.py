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
#      est cle par (modele, playlist, embed_cfg) : changer de playlist ou
#      d'hyperparametre d'embedding recalcule ; changer de metrique NON.
#   3. Rapport de geometrie par modele + tableau comparatif.
#   4. Selection du modele a explorer visuellement.

# %% Cellule 1 - Bootstrap des imports
# Permet d'importer data_prep/model_zoo/benchmark_metrics que le script soit
# lance depuis la racine du projet ou depuis notebooks/.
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
MODELS_TO_TEST = ["clap"]           # ex. ["clap", "mert"]
FORCE_RECOMPUTE = False             # True = recalcule les embeddings


# %% Cellule 3 - Preparation des WAV (idempotent)
from data_prep import ensure_wavs

wav_dir, run_tag = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
print(f"WAV dir  : {wav_dir}")
print(f"Run tag  : {run_tag}")


# %% Cellule 4 - Embeddings + similarite (avec cache)
from model_zoo import get_embeddings
from benchmark_metrics import compute_sim

results = {}   # model_name -> {embeddings, names, sim}
for name in MODELS_TO_TEST:
    embeddings, names = get_embeddings(
        name, wav_dir, run_tag, force=FORCE_RECOMPUTE)
    results[name] = {
        "embeddings": embeddings,
        "names": names,
        "sim": compute_sim(embeddings),
    }


# %% Cellule 5 - Comparatif qualite de la geometrie
from benchmark_metrics import geometry_report

summary = {}
for name in MODELS_TO_TEST:
    r = results[name]
    summary[name] = geometry_report(name, r["names"], r["sim"])

print("\n=== Comparatif ===")
print(f"{'modele':10s} {'n':>4s} {'dim':>4s} "
      f"{'kNN@1':>8s} {'kNN@5':>8s} {'AUC':>8s}")
for name in MODELS_TO_TEST:
    r = results[name]
    s = summary[name]
    print(f"{name:10s} {r['embeddings'].shape[0]:4d} "
          f"{r['embeddings'].shape[1]:4d} "
          f"{s['knn@1']:8.3f} {s['knn@5']:8.3f} {s['auc']:8.3f}")


# %% Cellule 6 - Exploration visuelle (heatmap + top-k) par modele
# Un dropdown "modele" pilote la figure ; on nettoie la sortie a chaque
# changement pour ne jamais empiler heatmaps/widgets.
import ipywidgets as widgets
from IPython.display import display
from benchmark_metrics import explore_model

w_model = widgets.Dropdown(
    options=MODELS_TO_TEST, value=MODELS_TO_TEST[0], description="Modele :")
_container = widgets.Output()


def _render_model(*_):
    with _container:
        _container.clear_output(wait=True)
        r = results[w_model.value]
        explore_model(w_model.value, r["names"], r["sim"])


w_model.observe(_render_model, names="value")
display(w_model, _container)
_render_model()
