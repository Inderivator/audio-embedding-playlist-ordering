# Documentation — résultats des benchmarks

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

| modèle            | statut                                        |
| ----------------- | --------------------------------------------- |
| `clap`            | référence retenue                             |
| `mert_95m`        | comparé (sweep de layer effectué)             |
| `mert_330m`       | comparé (sweep de layer effectué)             |
| `muq_large`       | comparé (2ᵉ meilleur derrière `clap`)         |
| `larger_clap_music` | écarté (embeddings effondrés)               |
| `musicfm`         | abandonné (résultats du sweep non fiables)    |

## Résultats comparatifs (brut vs centré + L2)

Toutes les valeurs ci-dessous proviennent du script `Benchmark_Modèles.py`,
cellules 5 et 6. Le cache disque reste brut : le centrage est recalculé à la
lecture, jamais stocké, ce qui rend le toggle `USE_CENTERED_SIM` non
invalidant.

### Cosinus brut

| modèle     | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ---------- | -- | ---- | ----- | ----- | ----- |
| `clap`     | 60 | 512  | 0.967 | 0.800 | 0.934 |
| `mert_95m` | 60 | 768  | 0.700 | 0.520 | 0.670 |
| `mert_330m`| 60 | 1024 | 0.733 | 0.587 | 0.767 |
| `muq_large`| 60 | 1024 | 0.817 | 0.783 | 0.901 |
| `musicfm`  | 60 | 1024 | 0.733 | 0.563 | 0.826 |

### Cosinus sur embeddings centrés + L2

| modèle     | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ---------- | -- | ---- | ----- | ----- | ----- |
| `clap`     | 60 | 512  | 0.933 | 0.823 | 0.942 |
| `mert_95m` | 60 | 768  | 0.700 | 0.563 | 0.800 |
| `mert_330m`| 60 | 1024 | 0.767 | 0.607 | 0.849 |
| `muq_large`| 60 | 1024 | 0.850 | 0.797 | 0.921 |
| `musicfm`  | 60 | 1024 | 0.767 | 0.607 | 0.857 |

### Delta (centré − brut)

| modèle     | Δ kNN@1 | Δ kNN@5 | Δ AUC  |
| ---------- | ------- | ------- | ------ |
| `clap`     | −0.033  | +0.023  | +0.008 |
| `mert_95m` | +0.000  | +0.043  | +0.131 |
| `mert_330m`| +0.033  | +0.020  | +0.082 |
| `muq_large`| +0.033  | +0.013  | +0.020 |
| `musicfm`  | +0.033  | +0.043  | +0.030 |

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

Le centrage est **globalement bénéfique** mais son effet dépend fortement du
modèle :

- **AUC systématiquement améliorée** (+0.008 à +0.131). C'est la métrique la
  plus robuste pour un tri « vibe » à l'échelle de la playlist entière :
  chaque modèle gagne en séparabilité même→genre-différent.
- **Le gain d'AUC est massif sur les MERT** (`mert_95m` +0.131,
  `mert_330m` +0.082) : ce sont les modèles les plus anisotropes du lot, donc
  ceux que le centrage « déplie » le plus. Sans centrage, `mert_95m` plafonne
  à AUC 0.670 — pratiquement inutilisable.
- **`muq_large` gagne peu** (+0.020 d'AUC) car son espace brut est déjà bien
  structuré (AUC 0.901 d'emblée) : c'est le signe d'embeddings déjà peu
  anisotropes.
- **`clap` est le seul à perdre sur kNN@1** (−0.033, 0.967 → 0.933). C'est un
  artefact de saturation : à 0.967, le brut est quasi parfait sur le 1-NN ;
  le centrage, en ré-étalant les distances, fait basculer un ou deux cas
  limites. En contrepartie, kNN@5 **et** AUC progressent, ce qui est l'usage
  réel (on regarde toujours plus d'un voisin pour trier).

### Décision

Centrage conservé : `USE_CENTERED_SIM = True`, et le sweep de layer est lancé
en centré + L2. Le gain sur l'AUC est trop net (surtout pour les MERT) pour
s'en passer, et la perte apparente sur `clap` kNN@1 est une saturation
cosmétique, pas une perte d'information.

Le cas `larger_clap_music` confirme la limite de l'approche : le centrage n'y
apporte qu'un gain marginal (+0.017 sur kNN@1) car le problème est en amont
(embeddings plats), pas dans l'anisotropie.

## Classement

Sur le cosinus centré + L2 (vue retenue pour le tri) :

1. **`clap`** — 0.933 / 0.823 / 0.942. Reste la référence sur kNN@5 et AUC.
   Seul bémol : son kNN@1 centré (0.933) est en dessous de son brut (0.967),
   mais cela reste très supérieur à tous les autres.
2. **`muq_large`** — 0.850 / 0.797 / 0.921. Deuxième à tous les niveaux,
   gagne à peine au centrage (espace déjà bien structuré). Candidat sérieux
   comme alternative, voire en complément (ensembling possible).
3. **`mert_330m`** — 0.767 / 0.607 / 0.849. Meilleur que `mert_95m` à taille
   supérieure, mais reste loin de `clap` et `muq_large`.
4. **`mert_95m`** — 0.700 / 0.563 / 0.800. Le plus faible des quatre
   conservés ; ne doit son salut qu'au centrage (+0.131 d'AUC).
5. **`musicfm`** — 0.767 / 0.607 / 0.857. Chiffres plausibles mais **sweep
   non fiable** (cf. section « MusicFM ») → abandonné par précaution.

Le verdict est stable : `clap` en référence, `muq_large` en challenger,
`mert_*` en secours ou pour un ensembling, `musicfm` mis de côté.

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

Les couches 0–3 et 10 sont volontairement omises ici (valeurs intermédiaires,
tendance identique). Les couches basses (0–3) et hautes (11–12) sont
clairement moins bonnes.

Pas de couche unique gagnante : **6** mène sur kNN@5 et AUC, **7** sur kNN@1
(que le rapport met en avant car il fait un `argmax` sur kNN@1 seul). On
retient **layer 6** pour l'AUC (métrique la plus robuste pour un tri « vibe »).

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
l'AUC ; l'écart 9 vs 10 est négligeable (~0.001). On retient **layer 9**
(meilleure AUC, à égalité de kNN@1).

## Modèles écartés

### `larger_clap_music` — rejeté

Embeddings effondrés (cosinus moyen ≈ 0.95, quasi-colinéaires). Diagnostiqué
sous tous les angles (preprocessing, pooling, probe forward, centrage,
pipeline HF vanilla) : le checkpoint lui-même est plat, non récupérable sans
réentraînement. Retiré de `MODELS_TO_TEST`.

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
