# CV highlights — version brouillon

> **Statut :** brouillon — à compléter puis exporter en une ou deux puces
> par projet dans chaque CV.
>
> **Informations manquantes (à compléter plus tard) :**
> - Chiffrer le périmètre : nombre de modèles évalués, nombre d'expériences
>   (sweeps, ablations), durée du projet.
> - Contexte (projet personnel, académique, stage) et rôles.
> - Outils & stack (PyTorch, Hugging Face, etc.) à confirmer.
> - Version française ci-dessous à valider.
> - Ne pas publier de chiffres qui ne seraient pas dans `results.md` /
>   `case_study_larger_clap.md`.

## Version anglaise (recommandée pour R&D IA)

**Audio Embedding Evaluation for Fine-Grained Playlist Ordering** — personal
research project.

- Designed a **two-regime evaluation** for pretrained audio embedding
  models — coarse-grained, genre-labeled (`kNN@1`, `kNN@5`, `AUC`) and
  fine-grained, human-reference (order-agreement metrics
  `mean_consecutive_cost`, `knn_preservation`, `permutation_null`) —
  explicitly treating the human ordering as a *relative* signal rather than
  ground truth.
- Implemented a reusable **metrics module** (`benchmark_metrics.py`):
  same-genre retrieval, AUC, centering + L2 normalization, PCA/ZCA
  whitening, sequential metrics, heatmaps and neighbor inspection widgets.
- Built a **model zoo with disk caching** (`model_zoo.py`) for multiple
  pretrained audio backbones (CLAP, MERT 95M, MERT 330M, MuQ Large,
  MusicFM) exposing a uniform interface (`load_model`, `unload_model`,
  caches raw / all-layers / chunks).
- Ran a **systematic layer sweep** on MERT 95M and 330M — found layer 7 / 10
  optimum; the sweep showed that the previous “centering yields large gains”
  conclusion was an artefact of evaluating at the default (anisotropic)
  layer.
- **Reference result:** `laion/clap-htsat-unfused` — kNN@1 = 0.967,
  kNN@5 = 0.800, AUC = 0.934 raw; kNN@5 = 0.823, AUC = 0.942 after
  centering + L2 — best of the compared models.
- **Rejected `laion/larger_clap_music`** after a structured diagnostic
  eliminating plausible bug hypotheses (preprocessing, pooling, loading,
  centering ablation) and confirming, via a vanilla Hugging Face pipeline,
  that the collapse (mean cosine ≈ 0.95) is intrinsic to the checkpoint.

## Version française

**Évaluation d'embeddings audio pour l'ordonnancement de playlists par
similarité fine** — projet personnel de recherche.

- Conception d'une **évaluation à deux régimes** de modèles d'embeddings
  audio pré-entraînés — coarse-grained, genre-labeled (`kNN@1`, `kNN@5`,
  `AUC`) et fine-grained, à référence humaine (indicateurs d'accord d'ordre
  `mean_consecutive_cost`, `knn_preservation`, `permutation_null`) —
  en traitant explicitement l'ordre humain comme un signal *relatif* et non
  comme vérité terrain.
- Implémentation d'un **module de métriques** réutilisable
  (`benchmark_metrics.py`) : same-genre retrieval, AUC, centrage + L2,
  blanchiment PCA/ZCA, métriques séquentielles, heatmaps et widgets
  d'inspection des voisins.
- Construction d'un **model zoo avec cache disque** (`model_zoo.py`) pour
  plusieurs backbones audio pré-entraînés (CLAP, MERT 95M, MERT 330M,
  MuQ Large, MusicFM), exposant une interface uniforme (`load_model`,
  `unload_model`, caches raw / all-layers / chunks).
- **Sweep de couche systématique** sur MERT 95M et 330M — optimum layer
  7 / 10 ; le sweep a montré que la conclusion antérieure « le centrage
  apporte de gros gains » était un artefact d'évaluation à la couche par
  défaut (anisotrope).
- **Résultat de référence :** `laion/clap-htsat-unfused` — kNN@1 = 0.967,
  kNN@5 = 0.800, AUC = 0.934 en brut ; kNN@5 = 0.823, AUC = 0.942 après
  centrage + L2 — meilleur des modèles comparés.
- **Rejet de `laion/larger_clap_music`** après un diagnostic structuré
  éliminant les hypothèses de bug plausibles (preprocessing, pooling,
  chargement, ablation centrage) et confirmant, via un pipeline Hugging
  Face vanilla, que l'effondrement (cosinus moyen ≈ 0.95) est intrinsèque
  au checkpoint.

## Rappel « à ne pas affirmer sans preuve »

- Ne pas écrire « 7 hypothèses éliminées » sans avoir réconcilié le
  décompte (le tableau de `case_study_larger_clap.md` en liste 5, le texte
  du README parle de 7).
- Ne pas affirmer des gains « spectaculaires » du centrage : la doc indique
  explicitement des gains **modestes** (+0.008 à +0.030 d'AUC) une fois les
  couches MERT optimisées.
