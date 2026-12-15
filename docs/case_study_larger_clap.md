# Étude de cas — rejet de `larger_clap_music`

> **Statut :** **complet** (migré de `README.md` + `notebooks/Documentation.md`).
>
> **Informations manquantes (à compléter plus tard) :**
> - Réconcilier « 7 hypothèses » (texte du README) avec les 5 lignes du
>   tableau ci-dessous.

## Contexte

`laion/larger_clap_music` produisait des embeddings quasi-colinéaires
(cosinus moyen ≈ 0.95) sur `Playlist_Test`, rendant la représentation
inutilisable pour la tâche. Un diagnostic structuré a éliminé toutes les
hypothèses de bug plausibles.

## Diagnostic

| Hypothèse | Test | Résultat |
|---|---|---|
| Le preprocessing diffère de `clap` | Config diff | Écartée — identiques |
| Choix du pooling | `pooler` vs `mean_hidden` | Écartée — 0.953 vs 0.961, pas de gain |
| Bug de chargement dans `model_zoo` | Forward probe sur 9 morceaux | Écartée — `clap` min=0.532/mean=0.717 vs `larger` min=0.920/mean=0.980 |
| Anisotropie récupérable par centrage | Ablation centrage | Écartée — kNN@1 +0.017 seulement ; kNN@5 max 0.310 vs 0.800 pour `clap` |
| Bug de chargement / cache hors `model_zoo` | Pipeline HF vanilla | Écartée — effondrement confirmé (min=0.819, mean=0.936, 193.9M params) |

## Verdict

Le checkpoint lui-même est plat. Ce n'est pas un bug du pipeline et ce n'est
pas récupérable sans réentraînement : le modèle est inutilisable pour cette
tâche. `clap` (`laion/clap-htsat-unfused`) reste le checkpoint CLAP de
référence.

## Ce que cette étude de cas démontre (sur le plan méthodologique)

- Une **démarche d'élimination d'hypothèses** structurée, appliquée à un
  modèle candidat, avant de le rejeter : preprocessing → pooling →
  chargement → ablation (centrage) → validation par une implémentation
  indépendante (pipeline HF vanilla).
- La distinction entre **artefact de pipeline** et **limite intrinsèque du
  checkpoint** : le cas est ici tranché en faveur de la seconde.
- Un principe réutilisable : *un mauvais modèle ne se rattrape pas par du
  post-traitement* — le centrage n'apporte qu'un gain marginal (+0.017 de
  kNN@1) parce que le problème est en amont (embeddings plats), pas dans
  l'anisotropie.
