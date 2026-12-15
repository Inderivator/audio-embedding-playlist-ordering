# Datasets

> **Statut :** partiel — les datasets sont décrits, la reconstitution via
> `data_prep` reste à documenter.
>
> **Informations manquantes (à compléter plus tard) :**
> - Comment reconstituer un dataset compatible via `data_prep`.
> - Formats sources acceptés, arborescence attendue.
> - Détail du nommage (numérotation) de `Party House`.
> - Mention légale (copyright + taille) — déjà signalée mais à formaliser.

## Vue d'ensemble

| Playlist | Taille | Labels de référence | Rôle |
|---|---|---|---|
| `Playlist_Test` | 60 morceaux (6 genres × 10) | Genre (sous-dossier) | Benchmark coarse-grained. Contient plusieurs morceaux d'un même artiste dans des sous-dossiers différents, pour sonder la similarité « signature d'artiste ». |
| `Party House` | 382 morceaux | **Ordre humain** (numérotation dans les noms de fichiers) | Benchmark fine-grained. Ordonné manuellement par « vibe » ; utilisé comme **référence qualitative et baseline de comparaison relative**, pas comme vérité terrain (cf. `evaluation_protocol.md` — section « La référence humaine et ses limites »). |

## Distribution

Les fichiers audio **ne sont pas distribués** avec ce dépôt, pour des
raisons de copyright et de taille.

> **À compléter :** expliquer comment reconstituer un dataset compatible via
> le module `data_prep` (`notebooks/data_prep.py`).

## Reconstitution via `data_prep`

Le module `notebooks/data_prep.py` expose les primitives suivantes, à
enchaîner pour reconstruire les WAV attendus :

- `find_project_dir(name)` — localise la racine du projet.
- `selection_tag(playlist_name, subdirs)` — nom canonique / tag de sélection.
- `parse_name(name)` — parse un nom de fichier source.
- `find_track(query, names)` — retrouve un morceau par requête.
- `convert_to_wav(input_path, output_path, sr=48000)` — conversion audio.
- `track_id(genre, stem)` — identifiant canonique d'une piste.
- `list_tracks(input_dir, subdirs=())` — inventaire des morceaux.
- `build_wavs(input_dir, wav_dir, subdirs=())` — construit les WAV structurés.

> **À compléter :** décrire la procédure de bout en bout (arborescence
> source → appel `build_wavs` → arborescence WAV cible), ainsi que les
> formats audio supportés en entrée et le nommage attendu des fichiers.
