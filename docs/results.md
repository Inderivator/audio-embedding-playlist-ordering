# Résultats — benchmarks des modèles d'embedding

> **Statut :** **complet** — migré de `notebooks/Documentation.md`.
>
> **Informations manquantes (à compléter plus tard) :**
> - Réconcilier l'écart : `README.md` marque `clap` centré kNN@1 = **todo**,
>   alors que ce document donne 0.933.
> - Ajouter une section Regime B (`Party House`) avec les indicateurs
>   d'accord d'ordre (`mean_consecutive_cost`, `knn_preservation`,
>   `permutation_null`) — non présents ici.
> - Compléter le classement `Playlist_Test` du README (le README n'affiche
>   que `clap`).

## Objet

Comparer plusieurs modèles d'embedding pré-entraînés sur la même playlist
(`Playlist_Test` : 60 morceaux, 6 genres) et mesurer la qualité de la
géométrie de leur espace latent. Trois métriques sont utilisées, toutes
relatives à la capacité de rapprocher les morceaux d'un même genre :

- **kNN@1** / **kNN@5** : proportion de voisins parmi les 1 / 5 plus proches
  qui partagent le genre du morceau requête.
- **AUC** : séparabilité globale (classe « même genre » vs « genre
  différent ») sur l'ensemble des paires de cosinus.

## Modèles évalués

| modèle              | layer       | statut                                     |
| ------------------- | ----------- | ------------------------------------------ |
| `clap`              | déf. (512)  | référence retenue                          |
| `mert_95m`          | **7**       | comparé (meilleur layer du sweep)          |
| `mert_330m`         | **10**      | comparé (meilleur layer du sweep)          |
| `muq_large`         | déf. (1024) | comparé (2ᵉ meilleur derrière `clap`)      |
| `larger_clap_music` | —           | écarté (embeddings effondrés)              |
| `musicfm`           | déf. (1024) | abandonné (résultats du sweep non fiables) |

## Résultats comparatifs (brut vs centré + L2)

Toutes les valeurs ci-dessous proviennent du script `Benchmark_Modèles.py`,
cellules 5 et 6. Le cache disque reste brut : le centrage est recalculé à la
lecture, jamais stocké, ce qui rend le toggle `USE_CENTERED_SIM` non
invalidant.

Remarque méthodologique : les MERT sont désormais évalués **à la même couche
en brut et en centré** (`mert_95m` layer 7, `mert_330m` layer 10), ce qui rend
le delta centrage directement comparable. Dans le run précédent, le brut était
mesuré au `layer` par défaut (12 / 24), très anisotrope, et gonflait
artificiellement l'effet du centrage.

### Cosinus brut

| modèle      | layer | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ----------- | ----- | -- | ---- | ----- | ----- | ----- |
| `clap`      | déf.  | 60 | 512  | 0.967 | 0.800 | 0.934 |
| `mert_95m`  | 7     | 60 | 768  | 0.800 | 0.727 | 0.890 |
| `mert_330m` | 10    | 60 | 1024 | 0.817 | 0.727 | 0.861 |
| `muq_large` | déf.  | 60 | 1024 | 0.817 | 0.783 | 0.901 |
| `musicfm`   | déf.  | 60 | 1024 | 0.733 | 0.563 | 0.826 |

### Cosinus sur embeddings centrés + L2

| modèle      | layer | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ----------- | ----- | -- | ---- | ----- | ----- | ----- |
| `clap`      | déf.  | 60 | 512  | 0.933 | 0.823 | 0.942 |
| `mert_95m`  | 7     | 60 | 768  | 0.867 | 0.720 | 0.901 |
| `mert_330m` | 10    | 60 | 1024 | 0.817 | 0.773 | 0.888 |
| `muq_large` | déf.  | 60 | 1024 | 0.850 | 0.797 | 0.921 |
| `musicfm`   | déf.  | 60 | 1024 | 0.767 | 0.607 | 0.857 |

### Delta (centré − brut)

| modèle      | layer | Δ kNN@1 | Δ kNN@5 | Δ AUC  |
| ----------- | ----- | ------- | ------- | ------ |
| `clap`      | déf.  | −0.033  | +0.023  | +0.008 |
| `mert_95m`  | 7     | +0.067  | −0.007  | +0.011 |
| `mert_330m` | 10    | +0.000  | +0.047  | +0.028 |
| `muq_large` | déf.  | +0.033  | +0.013  | +0.020 |
| `musicfm`   | déf.  | +0.033  | +0.043  | +0.030 |

## Normalisation `center_l2`

`center_l2` = retrait de la moyenne des embeddings puis renormalisation L2.
C'est un post-traitement appliqué **en plus** du cosinus brut, jamais à la
place : le cache disque reste brut, le centrage est calculé à la lecture.

L'intuition : les embeddings pré-entraînés sont souvent **anisotropes** (tous
concentrés dans un cône de la sphère unité), ce qui fait que le cosinus entre
deux morceaux quelconques reste artificiellement élevé. Retirer la moyenne
puis renormaliser ré-étale les vecteurs autour de l'origine et « rend » au
cosinus son pouvoir discriminant sur la direction propre de la playlist.

### Ce que montrent les deltas

Le centrage reste bénéfique mais les gains sont devenus **modestes**
(+0.008 à +0.030 d'AUC), maintenant que les MERT sont évalués à leur couche
optimale et non plus à la dernière :

- **AUC positive pour tous les modèles** (+0.008 à +0.030). C'est la métrique
  la plus robuste pour un tri « vibe » à l'échelle de la playlist entière :
  chaque modèle gagne en séparabilité même→genre-différent, mais faiblement.
- **Les gains spectaculaires observés précédemment sur les MERT ont disparu**
  (`mert_95m` +0.131 → +0.011, `mert_330m` +0.082 → +0.028). Ils venaient du
  fait que le brut était mesuré au layer par défaut (12 / 24), très
  anisotrope. **Changer de couche corrige déjà l'essentiel de l'anisotropie
  MERT ; le centrage n'apporte plus qu'un petit supplément.** Autrement dit,
  pour les MERT le « dépliage » se fait d'abord au choix du layer, pas au
  centrage.
- **`muq_large` et `musicfm`** gagnent peu (AUC +0.020 / +0.030) : ce sont des
  espaces bruts déjà bien structurés.
- **`clap`** reste le seul à perdre sur kNN@1 (−0.033, 0.967 → 0.933) :
  artefact de saturation, le brut étant quasi parfait sur le 1-NN. En
  contrepartie, kNN@5 (+0.023) et AUC (+0.008) progressent, ce qui est l'usage
  réel (on regarde toujours plus d'un voisin pour trier).
- **`mert_95m`** est le seul à reculer sur kNN@5 (−0.007) : son espace brut au
  layer 7 est déjà proche du comportement centré. Son AUC progresse néanmoins
  (+0.011).

### Décision

Centrage conservé : `USE_CENTERED_SIM = True`, et le sweep de layer est lancé
en centré + L2. Le gain n'est plus spectaculaire, mais l'AUC progresse pour
**tous** les modèles et le kNN@5 progresse pour 4/5 — ce sont les deux
métriques qui comptent pour le tri. La perte apparente sur `clap` kNN@1 est
une saturation cosmétique, pas une perte d'information.

Le cas `larger_clap_music` (inchangé) confirme la limite de l'approche : le
centrage n'y apporte qu'un gain marginal (+0.017 sur kNN@1) car le problème
est en amont (embeddings plats), pas dans l'anisotropie.

## Classement

Sur le cosinus centré + L2 (vue retenue pour le tri) :

1. **`clap`** — 0.933 / 0.823 / 0.942. Toujours la référence, meilleur sur
   les trois métriques. Seul bémol inchangé : son kNN@1 centré (0.933) est
   sous son brut (0.967), mais reste largement au-dessus de tous les autres.

2. **`muq_large`** — 0.850 / 0.797 / 0.921. Deuxième sur kNN@5 et AUC. Son
   kNN@1 (0.850) est désormais dépassé par `mert_95m` (0.867), mais il garde
   une avance nette sur kNN@5 (0.797 vs 0.720) et AUC (0.921 vs 0.901), donc
   il reste challenger #1 sur les métriques retenues. Gagne peu au centrage :
   espace déjà structuré.

3. **`mert_95m`** — 0.867 / 0.720 / 0.901. Le changement de couche (7 au lieu
   de 12) le fait passer de 0.700/0.563/0.800 à 0.867/0.720/0.901, un saut
   bien plus important que le centrage. Il dépasse même `mert_330m` sur kNN@1
   et AUC. Son point faible : kNN@5 (0.720), le plus bas des quatre
   conservés.

4. **`mert_330m`** — 0.817 / 0.773 / 0.888. Meilleur que `mert_95m` sur kNN@5
   (0.773 vs 0.720) mais inférieur sur kNN@1 et AUC. Le passage au layer 10
   (au lieu de 24) améliore là aussi toutes les métriques par rapport au run
   précédent.

5. **`musicfm`** — 0.767 / 0.607 / 0.857. Chiffres plausibles mais **sweep
   non fiable** (cf. section « MusicFM ») → abandonné par précaution.

Verdict stable : `clap` en référence, `muq_large` en challenger, `mert_*` en
secours ou pour un ensembling, `musicfm` mis de côté.

## Sweep de layer

Effectué en centré + L2 sur `mert_95m` et `mert_330m`. Un seul forward par
morceau (`get_embeddings_all_layers`), donc coût maîtrisé.

### `mert_95m`

| layer | kNN@1 | kNN@5 | AUC   |
| ----- | ----- | ----- | ----- |
| 4     | 0.800 | 0.690 | 0.891 |
| 5     | 0.850 | 0.703 | 0.899 |
| 6     | 0.833 | 0.740 | 0.904 |
| 7     | 0.867 | 0.720 | 0.901 |
| 8     | 0.800 | 0.700 | 0.899 |
| 9     | 0.833 | 0.690 | 0.888 |
| 11    | 0.667 | 0.570 | 0.812 |
| 12    | 0.700 | 0.563 | 0.800 |

Pas de couche unique gagnante : **6** mène sur kNN@5 et AUC, **7** sur kNN@1
(que le rapport met en avant car il fait un `argmax` sur kNN@1 seul). On
retient **layer 7** (meilleur kNN@1, AUC à ~0.003 du layer 6) ; c'est la
couche qui alimente `MODEL_LAYERS` dans la cellule 5. Les couches 0–3 et 10
sont volontairement omises ici (valeurs intermédiaires, tendance identique).
Les couches basses (0–3) et hautes (11–12) sont clairement moins bonnes.

### `mert_330m`

| layer | kNN@1 | kNN@5 | AUC   |
| ----- | ----- | ----- | ----- |
| 4     | 0.800 | 0.737 | 0.882 |
| 6     | 0.783 | 0.767 | 0.886 |
| 8     | 0.817 | 0.767 | 0.888 |
| 9     | 0.817 | 0.770 | 0.890 |
| 10    | 0.817 | 0.773 | 0.888 |
| 12    | 0.783 | 0.727 | 0.877 |
| 16    | 0.733 | 0.673 | 0.858 |
| 20    | 0.733 | 0.630 | 0.854 |
| 24    | 0.767 | 0.607 | 0.849 |

Les layers 0–3 et 5/7/11–23 sont omis (valeurs intermédiaires, même profil :
optimum large autour de 6–10, dégradation nette au-delà de 14).

8, 9 et 10 sont à égalité sur kNN@1 (0.817) : le rapport affiche **8** par
simple tie-break (`argmax` garde le premier index), pas parce qu'il est
meilleur. Sur les deux autres métriques, **10** mène sur kNN@5 et **9** sur
l'AUC ; l'écart 9 vs 10 est négligeable (~0.002). On retient **layer 10**
(meilleur kNN@5) ; c'est la couche qui alimente `MODEL_LAYERS`.

## Modèles écartés

### `larger_clap_music` — rejeté

Embeddings effondrés (cosinus moyen ≈ 0.95, quasi-colinéaires). Diagnostiqué
sous tous les angles (preprocessing, pooling, probe forward, centrage,
pipeline HF vanilla) : le checkpoint lui-même est plat, non récupérable sans
réentraînement. Retiré de `MODELS_TO_TEST`. Voir `case_study_larger_clap.md`.

### `musicfm` — abandonné

Le sweep renvoie des métriques **strictement identiques** sur les layers
3, 6, 9 et 12 (0.767 / 0.607 / 0.857), et le log signale
`[musicfm] fallback per-layer : 4 forwards/track`. Autrement dit, la
sélection de couche ne produit pas d'embeddings distincts sur ce clone :
la sortie du sweep est un artefact, pas une mesure.

Décision : **on arrête l'investigation**. MusicFM reste derrière `clap` et
`muq_large` de toute façon, et le corriger demanderait de modifier la façade
du modèle pour un gain nul. Retiré de `SWEEP_TARGETS`.

Remarque : les chiffres de `musicfm` dans le tableau comparatif (brut et
centré) proviennent de la **cellule 6**, pas du sweep — ils sont donc
plausibles, mais comme le modèle ne permet pas de choisir une couche, on ne
sait pas sur quelle représentation ils ont été mesurés. Ils ne servent qu'à
situer musicfm malgré tout, pas à le retenir.

## À compléter

- Sweep de layer sur `muq_large` (si `output_hidden_states` est exploitable
  sur ce modèle) : `muq_large` étant 2ᵉ au classement, un sweep pourrait le
  repositionner face à `clap`.
- Test de combinaison `clap` + `muq_large` (concatenation / moyenne des
  embeddings centrés) pour voir si les deux modèles apportent de
  l'information complémentaire.
- Section Regime B (`Party House`) : indicateurs d'accord d'ordre (non
  présents dans `notebooks/Documentation.md`).
