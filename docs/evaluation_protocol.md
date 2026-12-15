# Protocole d'évaluation

> **Statut :** partiel — la philosophie est posée, le protocole d'écoute
> effectif et ses conclusions restent à documenter.
>
> **Informations manquantes (à compléter plus tard) :**
> - Protocole d'écoute réellement utilisé (modèles auditionnés, ordre, blind
>   ou AB).
> - Conclusions qualitatives tirées de l'écoute.
> - Découpage et justification des régimes (Regime A / Regime B).

## Pourquoi deux régimes

L'évaluation se fait sous deux régimes complémentaires :

- **Regime A — genre-labeled (`Playlist_Test`)** : le signal est **coarse**.
  Il permet de départager les modèles sur une tâche de retrieval standard,
  mais ne suffit pas à juger la similarité « vibe » fine.
- **Regime B — human-reference (`Party House`)** : le signal est une
  **estimation** de la fine-grained similarity, supportée par une
  playlist ordonnée à la main. C'est le régime qui vise la tâche cible,
  mais sa référence humaine n'est pas une vérité terrain.

## Regime A — Genre-labeled (`Playlist_Test`)

Métriques (voir `methodology.md` et `results.md`) :

- `kNN@1`, `kNN@5` — same-genre retrieval.
- `AUC` — same-genre separability sur toutes les paires.
- **À compléter :** reste des métriques et éventuelle analyse par artiste
  (le README mentionne la présence de plusieurs morceaux d'un même artiste
  dans des sous-dossiers différents, pour sonder la similarité
  « signature d'artiste »).

## Regime B — Human-reference (`Party House`)

La référence est un jugement humain, donc l'évaluation primaire est
**basée sur l'écoute** : les ordres produits par chaque modèle sont
auditionnés transition par transition, et on compare par l'oreille la
capacité des modèles à ordonner par « vibe ». C'est, selon le README, la
seule mesure du concept cible jugée fiable.

Pour appuyer cette comparaison par un signal reproductible **relatif**, on
calcule les indicateurs suivants contre l'ordre manuel :

- `mean_consecutive_cost` — similarité moyenne entre morceaux consécutifs.
- `knn_preservation` — préservation relative de la structure kNN du modèle
  face à l'ordre humain.
- `permutation_null` — baseline statistique (permutations) pour la
  significativité du coût consécutif.

Ces indicateurs mesurent l'**accord avec un ordre particulier**, qui n'est
pas la vérité terrain ; leur rôle est de classer les modèles entre eux en
amont et en accompagnement de la comparaison par l'oreille.

> **À compléter :** rédiger le protocole d'écoute effectivement utilisé
> (quels modèles, dans quel ordre, blind ou comparaison AB) et rapporter les
> conclusions qualitatives auxquelles il a conduit.

## La référence humaine et ses limites

(Extrait de `README.md`, à conserver comme garde-fou méthodologique.)

> Pour le second benchmark (`Party House`), je dispose d'une playlist
> ordonnée manuellement. Elle est utile comme **référence qualitative**,
> mais ce n'est pas une vérité terrain : ma manière d'ordonner n'est pas une
> réponse absolue, et des ordres plus pertinents existent très
> probablement. Je ne la traite donc pas comme une cible mesurable à
> reproduire. Le seul juge fiable de « même vibe » est humain : écouter les
> transitions et comparer la manière dont chaque modèle candidat ordonne une
> playlist. Les indicateurs quantitatifs calculés contre mon ordre ne servent
> que de signal **relatif** *entre* modèles, en support de la comparaison par
> l'oreille, jamais de verdict à eux seuls.

## Petits errors compound (hypothèse de travail)

> La tâche est difficile parce que les erreurs ne sont pas isolées : un
> mauvais jugement de similarité a un effet direct sur l'ordre, et un lien
> erroné entre deux morceaux peut se propager le long de la séquence. Mon
> intuition de travail est que ces erreurs se composent (« snowball ») —
> hypothèse non démontrée — ce qui fait de la qualité de la métrique de
> similarité sous-jacente le goulot d'étranglement critique de tout le
> projet.
