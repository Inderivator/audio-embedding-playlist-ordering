# Documentation — Audio Embedding Evaluation

Base de connaissance du projet. Chaque document est autonome ; les
informations encore manquantes y sont explicitement marquées par un bloc
`> **À compléter :**`.

> **Statut :** en cours — index à jour à mesure que les documents sont
> remplis.
>
> **Informations manquantes (à compléter plus tard) :**
> - Confirmer la carte des documents (faut-il ajouter/supprimer un fichier ?).
> - Ajouter des liens croisés vers les dossiers de notebooks concernés.

## Carte des documents

| Document | Rôle | Statut |
|---|---|---|
| `README.md` (ce fichier) | Index et carte de la documentation | en cours |
| `methodology.md` | Pipeline, préparation, extraction, métriques | partiel |
| `evaluation_protocol.md` | Regime A / Regime B, philosophie d'évaluation, protocole d'écoute | partiel |
| `datasets.md` | Datasets + reconstitution via `data_prep` | partiel |
| `results.md` | Résultats complets, sweeps de couche, deltas | **complet** (migré de `notebooks/Documentation.md`) |
| `case_study_larger_clap.md` | Étude de cas — rejet de `larger_clap_music` | **complet** |
| `cv_highlights.md` | Bullets prêts-à-l'emploi pour CV / candidature R&D IA | brouillon |

## Statut par document — ce qui reste à faire

- **`methodology.md`** — diagramme de pipeline ; formules des métriques ;
  hyperparamètres confirmés ; état du blanchiment `whiten_pca` / `whiten_zca`.
- **`evaluation_protocol.md`** — décrire le protocole d'écoute réellement
  utilisé (modèles auditionnés, ordre, blind ou AB) et les conclusions
  qualitatives qu'il a produites.
- **`datasets.md`** — procédure concrète de reconstitution via `data_prep`,
  formats sources supportés.
- **`results.md`** — réconcilier l'écart entre `README.md` (qui marque
  `clap` centré kNN@1 = **todo**) et `notebooks/Documentation.md`
  (qui donne 0.933) ; ajouter la section Regime B avec les indicateurs
  d'accord d'ordre.
- **`case_study_larger_clap.md`** — réconcilier « 7 hypothèses » (texte du
  README) avec les 5 lignes du tableau.
- **`cv_highlights.md`** — chiffrer (nombre de modèles, d'expériences),
  ajouter version française.

## Conventions

- **Sources de vérité :** `notebooks/Documentation.md` (résultats complets)
  et `README.md` (récit du projet). La documentation ne doit rien inventer.
- **Marqueurs :** toute information manquante est notée
  `> **À compléter :** ...`.
- **Références de code :** les noms de fonctions pointent vers
  `notebooks/*.py` (fichiers en lecture seule pour la doc).

## Vue d'ensemble (résumé)

> Voir `README.md` pour le récit complet. En bref :
> - **Problème :** ordonner une playlist par « vibe » — tâche fine que ni les
>   genres ni les repères DJ (BPM, tonalité) ne capturent.
> - **Référence actuelle :** `clap` (`laion/clap-htsat-unfused`) —
>   kNN@1=0.967, kNN@5=0.800, AUC=0.934 (brut) ; kNN@5=0.823, AUC=0.942
>   (centré).
> - **Étude de cas :** `laion/larger_clap_music` rejeté (checkpoint plat).
> - **Objectif long terme :** un reorderer de playlist par « vibe », à
>   construire sur le modèle retenu.
