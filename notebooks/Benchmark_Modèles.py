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
# **Deux types de playlists sont supportes, sans configuration :**
#   - etiquetee (`Playlist_Test`) : sous-dossiers = genres, noms au format
#     `genre__titre`. Donne kNN-genre / AUC-genre / matrice de confusion.
#   - non etiquetee (`Party house`) : morceaux numerotes a plat, pas de
#     `__`. Donne seq_corr / seq_kNN@1 / seq_kNN@5 (hypothese "numeros
#     proches = sonorites proches"). La heatmap est triee par ordre
#     numerique naturel.
# Le mode est detecte automatiquement par `benchmark_metrics`.
#
# Pipeline :
#   1. `data_prep.ensure_wavs` garantit les WAV (idempotent).
#   2. `model_zoo.get_embeddings` calcule OU recharge depuis le cache.
#   3. Rapport de geometrie par modele + tableau comparatif (mode auto).
#   4. Selection du modele a explorer visuellement.
#   5. Diagnostics (cellule 8, sans recalcul).
#   6. Sweep de layer sur mert_95m / mert_330m / musicfm (cellules 9-10).
#   7. Blanchiment PCA / ZCA (cellule 6-B, sans recalcul).
#   8. Post-processing similarite : local scaling / diffusion / k-reciprocal
#      / alpha-QE (cellule 6-C, sans re-forward).
#
# RAPPEL : les modules .py (`model_zoo`, `data_prep`, `benchmark_metrics`,
# `clap_diagnostics`, `graph_postprocess`) s'executent a l'import. Si un
# modele est signale "inconnu" alors qu'il est dans `MODELS_TO_TEST`,
# redemarrer le kernel.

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
PLAYLIST_NAME = "Party house"
SUBDIRS = ()                        # () = tous les sous-dossiers / a plat

MODELS_TO_TEST = ["clap"]

FORCE_RECOMPUTE = False             # True = recalcule les embeddings
FREE_MODEL_AFTER_EMBED = True       # libere la RAM/VRAM apres chaque modele

# Centrage + renorm L2 : calcule EN PLUS, jamais a la place. Le cache disque
# reste brut => pas d'invalidation. Ce toggle choisit la version utilisee par
# la cellule 7, les diagnostics niveau 1 (cellule 8), le sweep (9-10) ET la
# cellule 6-C (post-processing) ; la cellule 6 affiche TOUJOURS les deux.
USE_CENTERED_SIM = False

# Variante de representation utilisee par les cellules 7 et 7-B (heatmap,
# top-k voisins, top des paires). Priorite sur `USE_CENTERED_SIM` si non-None.
# Aucune invalidation de cache : recalcul a la volee dans la cellule 7.
#   None       : suit `USE_CENTERED_SIM` (brut ou centre+L2)
#   "raw"      : embeddings bruts
#   "centered" : centre + L2
#   "pca"      : PCA whitening (+L2), cf. WHITENING_N_COMPONENTS (cellule 6-B)
#   "zca"      : ZCA whitening (+L2)
# NB : les cellules 8 et 9 continuent d'utiliser `USE_CENTERED_SIM` (brut
# vs centre uniquement), `SIM_VARIANT` ne les impacte pas.
SIM_VARIANT = None


# %% Cellule 3 - Verification du registre de modeles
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
        "Redemarrer le kernel puis relancer les cellules 1 -> 3."
    )


# %% Cellule 4 - Preparation des WAV (idempotent)
from data_prep import ensure_wavs

wav_dir, run_tag = ensure_wavs(PLAYLIST_NAME, SUBDIRS)
print(f"WAV dir  : {wav_dir}")
print(f"Run tag  : {run_tag}")


# %% Cellule 5 - Embeddings + similarite (brut + centre) avec cache
# Un echec sur un modele n'arrete pas les autres.
# Le cache disque n'est jamais modifie : centrage applique post-load.
#
# `MODEL_LAYERS` impose une couche PRECISE pour certains modeles via le cache
# multi-layer (cellule 9). Laisser `{}` quand on n'a pas encore rempli ce
# cache : sinon `get_embeddings_all_layers` leve `KeyError` et le modele
# tombe dans `failed`. Sur une nouvelle playlist, `{}` est le bon choix par
# defaut ; on peut renseigner des couches apres avoir lance la cellule 9.
from model_zoo import get_embeddings, get_embeddings_all_layers, unload_model
from benchmark_metrics import compute_sim, center_l2

MODEL_LAYERS = {
    # "mert_95m": 7,
    # "mert_330m": 10,
}

results = {}   # model_name -> {embeddings, names, sim, sim_centered, layer}
failed = {}    # model_name -> message d'erreur

for name in MODELS_TO_TEST:
    try:
        _layer = MODEL_LAYERS.get(name)
        if _layer is not None:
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


# %% Cellule 6 - Comparatif qualite : brut vs centre + L2 (mode auto)
# Les colonnes affichees dependent de la playlist :
#   - etiquetee    : kNN@1, kNN@5, AUC
#   - non etiquetee: seq_corr, seq_kNN@1, seq_kNN@5
# Les valeurs NaN sont rendues `--` (utile en mode mixte ou n trop petit).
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


def _mode_of(name):
    return ("sequentiel" if "seq_corr" in summary[name]["raw"]
            else "genre")


def _columns(name):
    """(cle, entete) des metriques a afficher pour ce modele."""
    if _mode_of(name) == "sequentiel":
        return [("seq_corr", "seq_corr"),
                ("seq_knn@1", "seq_kNN@1"),
                ("seq_knn@5", "seq_kNN@5")]
    return [("knn@1", "kNN@1"),
            ("knn@5", "kNN@5"),
            ("auc", "AUC")]


def _fmt(x, width=10, prec=3):
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return f"{'--':>{width}s}"
    if xv != xv:  # NaN
        return f"{'--':>{width}s}"
    return f"{xv:>{width}.{prec}f}"


def _print_block(title, block):
    print(f"\n=== {title} ===")
    for name in results:
        r = results[name]
        cols = _columns(name)
        head = "".join(f"{h:>10s}" for _, h in cols)
        row = "".join(_fmt(block[name][k]) for k, _ in cols)
        print(f"{name:22s} {_layer_label(name):>5s} "
              f"{r['embeddings'].shape[0]:4d} "
              f"{r['embeddings'].shape[1]:4d} {head}{row}")


_print_block("Comparatif (brut)", {n: summary[n]["raw"] for n in results})
_print_block("Comparatif (centre + L2)",
             {n: summary[n]["centered"] for n in results})

print("\n=== Delta (centre - brut) ===")
for name in results:
    a = summary[name]["raw"]
    b = summary[name]["centered"]
    cols = _columns(name)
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

_modes = {_mode_of(n) for n in results}
if _modes == {"sequentiel"}:
    print("\nNote : playlist SANS genres etiquetes.")
    print("  - seq_corr   : Spearman sim vs -|i-j| (1.0 = parfait)")
    print("  - seq_kNN@1/5: voisins a |i-j| <= 5 dans l'ordre numerique")
elif _modes == {"genre"}:
    print("\nNote : playlist etiquetee (genres detectes).")
else:
    print("\nNote : modes mixtes dans `results` "
          "(certains modeles sans labels, d'autres avec).")


# %% Cellule 6-B - Blanchiment PCA / ZCA (aucun recalcul d'embeddings)
# Compare QUATRE variantes des MEMES embeddings : brut, centre+L2,
# PCA-whitening (+L2), ZCA-whitening (+L2). Aucun WAV n'est relu, aucun
# forward n'est refait : on ne touche qu'aux tableaux `r["embeddings"]`.
#
# Metriques recalculees (mode auto par playlist) :
#   - etiquetee    : kNN@1, kNN@5, AUC
#   - non etiquetee: seq_corr, seq_kNN@1, seq_kNN@5, seq_auc
#     (seq_auc = AUC "paires proches vs eloignees" a |i-j| <= WHITENING_W)
from benchmark_metrics import whitening_report

# PCA : None => min(n_tracks - 1, dim, 128). Un plafond est utile pour eviter
# d'amplifier le bruit d'estimation (Party house : 382 x 512).
WHITENING_N_COMPONENTS = None
WHITENING_W = 5   # tolerance |i-j| <= w pour seq_knn et seq_auc

whitening_results = {}
for name in results:
    r = results[name]
    whitening_results[name] = whitening_report(
        name, r["embeddings"], r["names"],
        n_components=WHITENING_N_COMPONENTS, w=WHITENING_W)


# %% Cellule 6-C - Post-processing similarite (local scaling / diffusion /
# k-reciprocal / alpha-QE)
# Evalue l'impact de quatre familles de post-processing sur les embeddings
# deja calcules. Aucun WAV relu, aucun forward refait (sauf alpha-QE qui
# recombine les vecteurs existants).
#
# Pipelines testees (pour chaque modele de `results`) :
#   baseline                   : sim d'entree (cf. PP_BASE_VARIANT)
#   2a  local scaling          : noyau gaussien a largeur locale
#   2a+2b  LS + diffusion      : 2a en prefixe, puis diffusion sur kNN
#   2c  k-reciprocal           : re-ranking k-reciprocal
#   2d  alpha-QE               : query expansion sur les embeddings
#   2c+2b  KR + diffusion      : re-rank puis diffusion
#   2b+2c  diffusion + KR      : diffusion puis re-rank
#
# La representation du baseline suit `PP_BASE_VARIANT` (defaut = suit
# `USE_CENTERED_SIM`, donc "centered" si la config n'a pas ete touchee).
# `/!\` TOUS les pipelines et le baseline basculent ENSEMBLE : on ne peut pas
# obtenir un tableau coherent en melangeant brut et centre. Pour comparer
# l'effet du post-processing sur les sims brutes SANS centrage, mettre
# `PP_BASE_VARIANT = "raw"` (et laisser `PP_AQE_CENTER = None` pour que
# alpha-QE suive).
#
# La cellule affiche pour chaque pipeline :
#   - les metriques du mode (sequentiel pour Party house, genre sinon)
#   - le delta par rapport au baseline
from benchmark_metrics import compute_sim, center_l2, geometry_report
from graph_postprocess import (
    local_scaling, diffusion, k_reciprocal_rerank, alpha_qe,
)

# ---- Parametres des methodes (a ajuster si besoin) ----
PP_LS_K        = 7        # 2a : voisinage local
PP_DIFF_K      = 10       # 2b : voisinage du graphe kNN
PP_DIFF_ALPHA  = 0.9      # 2b : coefficient de diffusion (0.9 = fort)
PP_KR_K1       = 20       # 2c : taille k-reciprocal
PP_KR_K2       = 6        # 2c : query expansion interne
PP_KR_LAMBDA   = 0.3      # 2c : poids de la distance d'origine
PP_AQE_K       = 3        # 2d : taille du voisinage d'expansion
PP_AQE_ALPHA   = 3.0      # 2d : exposant

# Representation des sims d'entree des pipelines ET du baseline :
#   None       : suit `USE_CENTERED_SIM` (cellule 2) -> coherent avec 7/8/9-10
#   "raw"      : sim brute
#   "centered" : sim centree + L2
PP_BASE_VARIANT = None

# alpha-QE recombine des EMBEDDINGS (pas la sim) : son eventuel centrage
# interne est lie au choix ci-dessus. Semantique :
#   None       : suit PP_BASE_VARIANT (centre en mode "centered", sinon brut)
#   True       : force centrage + L2 avant expansion
#   False      : force non-centrage
PP_AQE_CENTER = None

# ---- Resolution de la variante ----
_use_centered_pp = globals().get("USE_CENTERED_SIM", True)
if PP_BASE_VARIANT is None:
    _pp_variant = "centered" if _use_centered_pp else "raw"
else:
    _pp_variant = str(PP_BASE_VARIANT).lower()
if _pp_variant not in ("raw", "centered"):
    raise ValueError(
        f"PP_BASE_VARIANT invalide : {PP_BASE_VARIANT!r} "
        "(attendu : None, 'raw' ou 'centered')")

if PP_AQE_CENTER is None:
    _pp_aqe_center = (_pp_variant == "centered")
else:
    _pp_aqe_center = bool(PP_AQE_CENTER)

_sim_key_pp = "sim_centered" if _pp_variant == "centered" else "sim"
print(f"post-processing sur : {_pp_variant} (clef sim = '{_sim_key_pp}')")
print(f"alpha-QE centrage    : {_pp_aqe_center}")


def _base_sim(r):
    """Sim d'entree des pipelines (brute ou centree selon PP_BASE_VARIANT)."""
    return r[_sim_key_pp]


# ---- Definitions des pipelines ----
# Chaque pipeline prend un item de `results` et renvoie une sim (n, n).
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


_PIPELINES = {
    "baseline (centered)":   _pp_base,
    "2a   local scaling":    _pp_ls,
    "2a+2b  LS + diffusion": _pp_ls_diff,
    "2c   k-reciprocal":     _pp_kr,
    "2d   alpha-QE":         _pp_aqe,
    "2c+2b  KR + diffusion": _pp_kr_diff,
    "2b+2c  diffusion + KR": _pp_diff_kr,
}
# Le label "baseline (centered)" est conserve pour ne pas casser les
# scripts externes qui referencent cette cle ; le contenu reflete en
# realite la variante courante (`_pp_variant`).


# ---- Evaluation ----
pp_reports = {}   # model -> pipeline_label -> dict de metriques (ou None)
for _name, _r in results.items():
    pp_reports[_name] = {}
    for _label, _fn in _PIPELINES.items():
        try:
            _sim = _fn(_r)
        except Exception as _e:
            print(f"[{_name} / {_label}] echec : {_e!r}")
            pp_reports[_name][_label] = None
            continue
        pp_reports[_name][_label] = geometry_report(
            f"{_name} / {_label}", _r["names"], _sim)


# ---- Affichage ----
def _pp_mode_of(rep):
    if rep is None:
        return "n/a"
    return "sequentiel" if "seq_corr" in rep else "genre"


def _pp_columns_for(mode):
    if mode == "sequentiel":
        return [("seq_corr", "seq_corr"),
                ("seq_knn@1", "seq_kNN@1"),
                ("seq_knn@5", "seq_kNN@5")]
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
    # On determine le mode a partir de la premiere pipeline non-None.
    _mode = "n/a"
    for _label in _PIPELINES:
        if pp_reports[_name][_label] is not None:
            _mode = _pp_mode_of(pp_reports[_name][_label])
            break
    _cols = _pp_columns_for(_mode)
    if not _cols:
        print(f"\n=== {_name} : aucune metrique exploitable "
              f"(toutes les pipelines ont echoue).")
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

print(f"\nNote : le baseline est la sim '{_pp_variant}' "
      "(cf. PP_BASE_VARIANT ; defaut = suit USE_CENTERED_SIM).")
print("Les pipelines s'empilent comme suit :")
print("  2a -> 2b : local scaling puis diffusion.")
print("  2c, 2d   : pris seuls.")
print("  2c+2b    : k-reciprocal, puis re-local-scaling, puis diffusion.")
print("  2b+2c    : local scaling, diffusion, puis k-reciprocal.")
print("Les hyperparametres sont en haut de la cellule (PP_*).")


# %% Cellule 7 - Exploration visuelle (variante brute / centree / pca / zca)
# Un SEUL arbre de widgets stable (modele + reference + k), sans recreer de
# widgets ni imbriquer d'Output. La heatmap s'adapte automatiquement :
# tri par genre si labels presents, sinon tri numerique naturel.
#
# Representation lue depuis `SIM_VARIANT` (cellule 2) avec fallback
# `USE_CENTERED_SIM` :
#   None               -> suit `USE_CENTERED_SIM`
#   "raw"              -> brut
#   "centered"         -> centre + L2
#   "pca"              -> PCA whitening (+L2), n_components = WHITENING_N_COMPONENTS
#   "zca"              -> ZCA whitening (+L2)
# Les sims sont calculees UNE FOIS ici et memorisees dans `_sim_by_model`,
# que la cellule 7-B reutilise si elle tourne apres.
from IPython.display import display
from benchmark_metrics import build_explorer, get_sim_variant

_use_centered = globals().get("USE_CENTERED_SIM", True)
_variant = globals().get("SIM_VARIANT")
if _variant is None:
    _variant = "centered" if _use_centered else "raw"
_variant = str(_variant).lower()
if _variant not in ("raw", "centered", "pca", "zca"):
    raise ValueError(
        f"SIM_VARIANT invalide : {_variant!r} "
        "(attendu : None, 'raw', 'centered', 'pca' ou 'zca')")

print(f"exploration sur : {_variant}")

_n_components_sim = globals().get("WHITENING_N_COMPONENTS", None)
_sim_by_model = {
    n: get_sim_variant(
        r["embeddings"], _variant, n_components=_n_components_sim)
    for n, r in results.items()
}

_explore_results = {
    n: {**r, "sim": _sim_by_model[n]} for n, r in results.items()
}
display(build_explorer(_explore_results))


# %% Cellule 7-B - Top des paires les plus similaires (par modele)
# Affiche les `TOPK_PAIRS` paires d'indices les plus proches selon la
# representation retenue (SIM_VARIANT / USE_CENTERED_SIM). Sert a comparer
# visuellement "quelles paires sont jugees les plus proches" entre les
# variantes (brut / centre / pca / zca).
#   - mode sequentiel : les top paires ont-elles un |i-j| petit ?
#                        (si oui => le modele capte bien l'ordre manuel)
#   - mode genre      : les top paires partagent-elles le meme genre ?
#                        + precision@K affichee en bas.
# Reutilise `_sim_by_model` de la cellule 7 si disponible, sinon recalcule.
import re

from benchmark_metrics import get_sim_variant

TOPK_PAIRS = 25       # paires affichees par modele
TOPK_MODEL = None     # None = tous les modeles ; sinon nom exact d'un modele
TOPK_MIN_GAP = 0      # sequentiel : ignore |i-j| <= TOPK_MIN_GAP
TOPK_PLOT = True      # ajoute un barplot horizontal par modele

_use_centered_top = globals().get("USE_CENTERED_SIM", True)
_variant_top = globals().get("SIM_VARIANT")
if _variant_top is None:
    _variant_top = "centered" if _use_centered_top else "raw"
_variant_top = str(_variant_top).lower()
if _variant_top not in ("raw", "centered", "pca", "zca"):
    raise ValueError(
        f"SIM_VARIANT invalide : {_variant_top!r} "
        "(attendu : None, 'raw', 'centered', 'pca' ou 'zca')")

try:
    _sim_by_model_top = _sim_by_model   # calcule en cellule 7
    print(f"top paires sur : {_variant_top} (sims reutilisees de la cellule 7)")
except NameError:
    _n_components_top = globals().get("WHITENING_N_COMPONENTS", None)
    _sim_by_model_top = {
        n: get_sim_variant(
            r["embeddings"], _variant_top, n_components=_n_components_top)
        for n, r in results.items()
    }
    print(f"top paires sur : {_variant_top} (sims recalculees)")


def _nat_index(name):
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else None


def _genre_of(name):
    s = str(name)
    return s.split("__", 1)[0] if "__" in s else None


def _detect_mode_top(names):
    for n in names:
        if _genre_of(n) is None:
            return "sequentiel"
    return "genre"


def _short(s, n=42):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "\u2026"


def _top_pairs(sim, names, topk, min_gap=0):
    n = len(names)
    nats = [_nat_index(x) for x in names]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if min_gap > 0 and nats[i] is not None and nats[j] is not None:
                if abs(nats[i] - nats[j]) <= min_gap:
                    continue
            pairs.append((float(sim[i, j]), i, j))
    pairs.sort(key=lambda t: -t[0])
    return pairs[:topk]


_models_to_show = [TOPK_MODEL] if TOPK_MODEL else list(results.keys())

for _name in _models_to_show:
    if _name not in results:
        print(f"[skip] modele {_name!r} absent de `results`")
        continue
    _r = results[_name]
    _names = _r["names"]
    _sim = _sim_by_model_top[_name]
    _mode = _detect_mode_top(_names)
    _pairs = _top_pairs(_sim, _names, TOPK_PAIRS, TOPK_MIN_GAP)

    print(f"\n=== {_name} ({_mode}) - top {TOPK_PAIRS} paires ===")
    if _mode == "sequentiel":
        print(f"{'#':>3s} {'sim':>7s} {'|i-j|':>6s}  "
              f"{'#i':>4s} {'#j':>4s}  morceau_i  /  morceau_j")
    else:
        print(f"{'#':>3s} {'sim':>7s} {'same':>4s}  "
              f"{'#i':>4s} {'#j':>4s}  morceau_i  /  morceau_j")

    _same = 0
    for _rank, (_s, _i, _j) in enumerate(_pairs, 1):
        if _mode == "sequentiel":
            _ii, _jj = _nat_index(_names[_i]), _nat_index(_names[_j])
            _gap = (abs(_ii - _jj)
                    if _ii is not None and _jj is not None else -1)
            print(f"{_rank:3d} {_s:7.3f} {_gap:6d}  "
                  f"{_i:4d} {_j:4d}  {_names[_i]}  /  {_names[_j]}")
        else:
            _gi, _gj = _genre_of(_names[_i]), _genre_of(_names[_j])
            _ok = _gi == _gj
            _same += int(_ok)
            print(f"{_rank:3d} {_s:7.3f} {'oui' if _ok else 'non':>4s}  "
                  f"{_i:4d} {_j:4d}  {_names[_i]}  /  {_names[_j]}")

    if _mode == "genre" and _pairs:
        print(f"\nprecision@top{len(_pairs)} (meme genre) : "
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
            _ax.set_xlabel(f"similarite ({_variant_top})")
            _ax.set_title(
                f"{_name} - top {len(_vals)} paires similaires")
            _ax.grid(axis="x", alpha=0.3)
            _fig.tight_layout()
            plt.show()
        except Exception as _e:
            print(f"[plot skip] {_e}")


# %% Cellule 8 - Diagnostics (AUCUN recalcul d'embeddings)
# Tous les diagnostics ci-dessous lisent UNIQUEMENT les sims deja en
# memoire, ou recharge en un `np.load()` depuis le cache disque.
#
# PREREQUIS : cellules 4 ET 5 executees dans le kernel courant.
import clap_diagnostics as diag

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
        print("Action : relancer les cellules 4 puis 5, PUIS cette cellule.")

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

# === Etape 1 (~30 s) : ablation pooling sur `larger_clap_music` ===
# A activer UNIQUEMENT pour une playlist etiquetee (compare des genres).
# Desactive par defaut : inutile pour `Party house`.
# _ablation = diag.clap_pool_ablation(
#     model_name="larger_clap_music", wav_dir=_wav_dir, n_tracks=12)
# diag.clap_pool_ablation_report(_ablation)

# === Etape 2 (~2-3 min) : probe sur ~4 paires / modele ===
# _probe = diag.probe_forward(
#     models=("clap", "larger_clap_music"),
#     wav_dir=_wav_dir, n_pairs=4)
# diag.probe_report(_probe)

print("\n[info] etapes 1 & 2 (ablation / probe) desactivees par defaut.")
print("       Decommenter ci-dessus pour les activer (playlist etiquetee).")


# %% Cellule 9 - Sweep de layer (mert_95m / mert_330m / musicfm)
# Objectif : evaluer chaque couche cachee SANS repayer le forward pour
# chaque layer. `get_embeddings_all_layers` fait UN SEUL forward par morceau
# et en extrait toutes les couches. Le cache multi-layer est INDEPENDANT du
# `layer` de `embed_cfg`.
#
# Modeles supportes : ceux exposes via des `hidden_states` de transformers
# (mert_95m, mert_330m) ou via `model_zoo._embed_musicfm` (musicfm).
# CLAP (HTSAT / Swin) n'est VOLONTAIREMENT PAS dans le sweep : ses hidden
# states sont 4D par stage Swin (granularite faible + dims differentes par
# stage), ce qui n'est pas exploitable via `audio_projection`. `clap` reste
# donc evalue en mono-couche (couche par defaut) dans les cellules 5-7.
# `None` = toutes les couches disponibles.
from model_zoo import get_embeddings_all_layers, unload_model
from benchmark_metrics import sweep_layers_report, plot_sweep_layers

SWEEP_TARGETS = {
    "mert_95m": None,
    "mert_330m": None,
    "musicfm": [3, 6, 9, 12],   # borne par defaut (fallback per-layer couteux)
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
        print(f"[ERREUR sweep] {_name} : {_e}")
    finally:
        unload_model(_name)


# %% Cellule 10 - Visualisation du sweep (metriques vs layer)
# Une figure par modele avec les series disponibles : kNN@1/@5/AUC en mode
# etiquete, seq_corr/seq_kNN@1/seq_kNN@5 en mode numerique.
from benchmark_metrics import plot_sweep_layers

if "sweep_results" not in globals() or not sweep_results:
    print("[skip] lancer d'abord la cellule 9 (sweep_results vide).")
else:
    for _name, _res in sweep_results.items():
        plot_sweep_layers(_res, _name)
# %%
