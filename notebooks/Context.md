Le but du projet est de faire un trieur de playlist en utilisant une IA qui étudie les similarités entre les musiques car contrairement à un DJ qui trie une playlist sur le BPM, les harmoniques etc... Ici, il est plutôt question de "vibe"/"mood". Je dispose d'une playlist de 382 sons que j'ai personnellement trié (chaque musique dispose d'un numéro dans son nom) par conséquent des musiques avec un chiffre proche sont relativement proche en terme de sonorité. Je compte utiliser un modèle d'ia Pré-entrainé. Tu travailles sur des fichier .py, et non sur des ipynb afin de maximiser ton utilisation de tokens, mais garde la forme d'un ipynb avec des cellules indépendantes.

## Playlists de test

### "Party House" (playlist difficile)
Playlist de 382 sons, triée manuellement, chaque musique dispose d'un numéro dans son nom (musiques avec un chiffre proche => sonorité proche). Elle reste globalement de la disco house, ce qui laisse peu de marge d'erreur pour le modèle (peu de contraste, similarités quasi-plates). Elle contient en réalité disco house, classic house et electro house, et certains enchaînements directs entre ces genres se font sans transition. Elle sert de test "difficile" (fine-grained, tout se ressemble).

### "Playlist_Test" (playlist calibrée, plusieurs niveaux de difficulté)
Nouvelle playlist située dans le dossier "Playlist_Test", composée de 6 sous-dossiers correspondant chacun à un genre musical :

- City_Pop
- House
- Japanese_Pop
- Rock
- Synthwave
- Trance

Chaque sous-dossier contient 10 musiques du genre correspondant (soit 60 musiques au total).

Points importants :
- Ces genres apportent plusieurs niveaux de difficulté : certains genres sont plus similaires entre eux que d'autres, ce qui permet de tester les modèles sur plusieurs niveaux de difficulté de playlist.
- Au sein de plusieurs sous-dossiers, il y a des musiques d'un même artiste : cela permet de voir si le modèle arrive à relier des musiques qui partagent la même "patte artistique".
- Les musiques ne sont pas triées dans un sens précis et ne comportent pas de numérotation dans leur nom, contrairement à "Party House".

## Modèles écartés

### `larger_clap_music` (`laion/larger_clap_music`) — REJETÉ
Ce checkpoint produit des embeddings **effondrés** (cosine sim ≈ 0.95 en moyenne,
quasi-colinéaires) sur `Playlist_Test`. Diagnostic complet effectué, à ne PAS
refaire :

| test                                   | résultat                                     | hypothèse éliminée          |
| -------------------------------------- | -------------------------------------------- | --------------------------- |
| diff config CLAP                       | preprocessing strictement identique à `clap` | préprocessing / normalisation |
| ablation pooling (`pooler` vs `mean_hidden`) | 0.953 vs 0.961 (mean) — aucun gain         | pooling                     |
| probe forward (9 morceaux)             | `clap` min=0.532 mean=0.717 / `larger` min=0.920 mean=0.980 | forward / chemin "large" de `model_zoo` |
| test 6 : centrage (retrait moyenne)     | gain kNN@1 = **+0.017** (0.350 → 0.367) ; kNN@5 max 0.310 vs 0.800 pour `clap` | anisotropicité récupérable |
| test 7 : pipeline vanilla HF (hors `model_zoo`) | collapse **confirmé** (min=0.819, mean=0.936), 193.9M params (bon checkpoint) | bug de chargement / bug de cache |

Verdict : le checkpoint lui-même est **plat**, ce n'est ni un bug de `model_zoo`,
ni le pooling, ni le preprocessing, ni un simple problème d'anisotropie. Le
centrage ne le récupère pas (gain marginal, AUC reste très inférieure à `clap`).
Il n'est **pas améliorable sans réentraînement** → inutilisable pour cette tâche.

**Action** : retirer `"larger_clap_music"` de `MODELS_TO_TEST` dans
`Benchmark_Modèles.py`. `clap` (`laion/clap-htsat-unfused`) reste la référence
CLAP : brut kNN@1=0.967 / kNN@5=0.800 / AUC=0.934, centré+normé kNN@5=0.823 /
AUC=0.942 (léger gain → centrage utile pour le tri).

Les fichiers `diagnose_larger_clap.py` et `clap_diagnostics.py` deviennent
caducs pour ce modèle, mais restent utiles comme référence méthodologique.

## Architecture actuelle du projet
project/
├── Traitement_Playlist.py     # INCHANGÉ (pipeline de référence)
├── data_prep.py               # cellules 2→6 : découverte playlist + conversion WAV
├── model_zoo.py               # définition + chargement paresseux des modèles + cache embeddings
├── benchmark_metrics.py       # cellule 13-A (géométrie) + cellule 14 (heatmap + top-k)
└── Benchmark_Modèles.py       # point d'entrée : sélectionne playlist + modèles, affiche, compare
