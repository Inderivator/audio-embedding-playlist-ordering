# Méthodologie

> **Statut :** partiel — les définitions de métriques sont établies ; le
> schéma de pipeline et le détail par étape restent à illustrer.
>
> **Informations manquantes (à compléter plus tard) :**
> - Diagramme de pipeline (SVG ou ASCII).
> - Formules mathématiques des métriques.
> - Hyperparamètres retenus (confirmés dans le code, à figer ici).
> - Statut réel du blanchiment `whiten_pca` / `whiten_zca`.

## Vue d'ensemble du pipeline

Le pipeline comporte quatre phases :

1. **Préparation audio** — conversion des morceaux en WAV (48 kHz par défaut
   dans le code) et structuration en sous-dossiers de genres
   (`data_prep.build_wavs`).
2. **Extraction d'embeddings** — passage des WAV dans un modèle pré-entraîné,
   avec cache disque (`model_zoo` et helpers `embed_clap` /
   `compute_embeddings` de `Traitement_Playlist.py`).
3. **Matrice de similarité** — similarité cosinus sur embeddings bruts
   (`benchmark_metrics.compute_sim`), avec option de centrage + L2
   (`benchmark_metrics.center_l2`).
4. **Évaluation** — métriques de retrieval par genre (Regime A) et métriques
   d'accord avec une référence d'ordre humain (Regime B).

> **À compléter :** ajouter un diagramme de pipeline et un paragraphe
> décrivant chaque phase (entrées, sorties, artefacts disque).

## Préparation des données

Le module `notebooks/data_prep.py` couvre la préparation :

- `find_project_dir`, `selection_tag`, `parse_name`, `track_id` — localisation
  du projet et nommage canonique des pistes.
- `list_tracks`, `find_track` — inventaire des morceaux disponibles.
- `convert_to_wav` — conversion (par défaut `sr=48000` dans la signature).
- `build_wavs` — construit les WAV structurés par genre.

> **À compléter :** détailler le format de nommage (`track_id`), la
> convention des sous-dossiers de genre, et les formats sources supportés
> en entrée.

## Extraction d'embeddings

Le module `notebooks/model_zoo.py` expose une façade commune :

- `available_models` — liste des modèles disponibles.
- `load_model` / `unload_model` — gestion mémoire (chargement / libération).
- `_iter_chunks`, `_select_hidden`, `_musicfm_to_tensor`, `_extract_all_layers`
  — utilitaires internes (chunking audio, sélection de couches).
- `cache_dir`, `cache_dir_all_layers`, `cache_dir_chunks` — emplacements de
  cache disque (embeddings raw, all-layers, chunks).

**Stratégie de cache :** le cache disque reste **brut** — le centrage est
recalculé à la lecture, jamais stocké, ce qui rend le toggle
`USE_CENTERED_SIM` non invalidant (cf. `notebooks/Documentation.md`).

> **À compléter :** tableau détaillé des modèles évalués et de leur
> préprocessing (fenêtre audio, taux d'échantillonnage, longueur max,
> pooling). Voir aussi le tableau « Modèles évalués » dans `results.md`.

## Matrice de similarité

- **Cosinus brut** — `benchmark_metrics.compute_sim(embeddings)`.
- **Centrage + L2** — `benchmark_metrics.center_l2(embeddings)` : retire la
  moyenne des embeddings, puis renormalise L2. Appliqué **en plus** du cosinus
  brut, jamais à la place.
- **Blanchiment (disponible dans le code, non utilisé comme référence)** —
  `benchmark_metrics.whiten_pca` et `benchmark_metrics.whiten_zca`.

> **À compléter :** préciser si `whiten_pca` / `whiten_zca` ont été évalués
> et avec quels résultats.

## Métriques — Regime A (genre-labeled)

Implémentées dans `notebooks/benchmark_metrics.py` :

- **`kNN@1`, `kNN@5`** — `knn_same_genre(labels, sim, k)` : proportion de
  voisins parmi les k plus proches qui partagent le genre du morceau requête.
- **`AUC`** — `auc_same_genre(labels, sim)` : séparabilité globale (classe
  « même genre » vs « genre différent ») sur l'ensemble des paires de cosinus.
- Utilitaires associés : `confusion_matrix`, `plot_heatmap`,
  `neighbors_widget` (inspection des voisins), `sequential_report`,
  `sequential_auc`.

## Métriques — Regime B (human-reference)

Implémentées dans `notebooks/Traitement_Playlist.py` :

- **`mean_consecutive_cost(order, sim)`** — similarité moyenne entre morceaux
  consécutifs de l'ordre fourni.
- **`knn_preservation(order, sim, k, w)`** — préservation de la structure kNN
  du modèle par rapport à l'ordre humain.
- **`permutation_null(sim, order_size, n_perm, seed, k, w)`** — baseline
  statistique (permutations) pour la significativité du coût consécutif.

> **À compléter :** formaliser chaque métrique (formules) et figer les
> hyperparamètres retenus (les signatures du code montrent des défauts
> `k=5`, `w=5`, `n_perm=1000`, `seed=0` — à confirmer).

## Normalisation `center_l2` — intuition

> Les embeddings pré-entraînés sont souvent **anisotropes** (tous concentrés
> dans un cône de la sphère unité), ce qui fait que le cosinus entre deux
> morceaux quelconques reste artificiellement élevé. Retirer la moyenne puis
> renormaliser ré-étale les vecteurs autour de l'origine et « rend » au
> cosinus son pouvoir discriminant sur la direction propre de la playlist.

(Cf. `notebooks/Documentation.md` — section « Normalisation `center_l2` ».)
