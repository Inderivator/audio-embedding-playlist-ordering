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
| `muq_large`       | testé — résultats non consignés ici           |
| `larger_clap_music` | écarté (embeddings effondrés)               |
| `musicfm`         | abandonné                                     |

## Normalisation `center_l2`

`center_l2` = retrait de la moyenne des embeddings puis renormalisation L2.
C'est un post-traitement appliqué **en plus** du cosinus brut, jamais à la
place : le cache disque reste brut, le centrage est calculé à la lecture.

Il est calculé pour **tous** les modèles chargés dans `Benchmark_Modèles.py`
(cellule 5), mais n'a été chiffré que sur `clap` à ce stade. Sur cette
référence, le gain est réel mais modéré :

| `clap`      | brut  | centré + L2 |
| ----------- | ----- | ----------- |
| kNN@1       | 0.967 | —           |
| kNN@5       | 0.800 | 0.823       |
| AUC         | 0.934 | 0.942       |

Gain suffisant pour conserver le centrage dans les étapes suivantes :
`USE_CENTERED_SIM = True`, et le sweep de layer est lancé en centré + L2.

Le cas `larger_clap_music` confirme la limite de l'approche : le centrage n'y
apporte qu'un gain marginal (+0.017 sur kNN@1) car le problème est en amont
(embeddings plats), pas dans l'anisotropie.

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
les deux MERT de toute façon, et le corriger demanderait de modifier la
façade du modèle pour un gain nul. Retiré de `SWEEP_TARGETS`.

## À compléter

- Résultats `muq_large` (brut vs centré, et éventuellement sweep si
  `output_hidden_states` est exploitable sur ce modèle).
- Comparatif kNN@1 centré pour `clap` (valeur manquante dans le tableau).
