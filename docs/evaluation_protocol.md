# Evaluation protocol

> **Status:** partial — the philosophy is set; the actual listening protocol
> and its conclusions remain to be documented.
>
> **Owner:** this document owns the human-reference protocol and its limits.
> Metric formulas → `docs/methodology.md`; scores → `docs/results.md`; dataset
> descriptions → `docs/datasets.md`.
>
> **Missing information (to be completed later):**
> - Actual listening protocol used (models auditioned, order, blind or AB).
> - Qualitative conclusions drawn from listening.
> - Splitting and rationale of the regimes (Regime A / Regime B).

## Why two regimes

Evaluation is carried out under two complementary regimes:

- **Regime A — genre-labeled (`Playlist_Test`)**: the signal is **coarse**.
  It ranks models on a standard retrieval task, but is not enough to judge
  fine-grained “vibe” similarity.
- **Regime B — human-reference (`Party House`)**: the signal is an
  **estimate** of fine-grained similarity, supported by a manually ordered
  playlist. It targets the actual task, but its human reference is not
  ground truth.

## Regime A — Genre-labeled (`Playlist_Test`)

`Playlist_Test` is built from **six distinct genres** (one subfolder per
genre) to measure the ability of the tested models to **discriminate between
genres**. This capability matters when a playlist contains many different
genres: the models must be able to separate them before ordering them by
vibe.

In some subfolders, several tracks by the **same artist** are included, to
probe the ability of the models to recognise an **artist signature**.

Metrics (formulas in `docs/methodology.md`; scores in `docs/results.md`):

- `kNN@1`, `kNN@5` — same-genre retrieval.
- `AUC` — same-genre separability across all pairs.
- **To be completed:** remaining metrics and any artist-level analysis
  (see the multi-track-per-artist setup described above).

## Regime B — Human-reference (`Party House`)

`Party House` is a **manually ordered** playlist restricted to **at most
3-4 house subgenres**. This narrow scope defines a **fine-grained**
evaluation: the tracks can closely resemble each other, so the regime tests
whether the models capture the subtleties that separate these subgenres.

As the reference is a human judgement, the primary evaluation is
**listening-based**: the orderings produced by each model are auditioned
transition by transition, and the ability of the models to order by “vibe”
is compared by ear. According to the README, this is the only reliable
measure of the target concept.

To back this comparison with a **relative**, reproducible signal, the
following indicators are computed against the manual order (their scores,
when available, are reported in `docs/results.md`):

- `mean_consecutive_cost` — mean similarity between consecutive tracks.
- `knn_preservation` — relative preservation of the model’s kNN structure
  with respect to the human order.
- `permutation_null` — statistical baseline (permutations) for the
  significance of the consecutive cost.

These indicators measure **agreement with one particular order**, which is
not ground truth; their role is to rank models relative to each other,
ahead of and alongside the listening comparison.

> **To be completed:** write up the actual listening protocol (which models,
> in what order, blind or AB comparison) and report the qualitative
> conclusions it led to.

## The human reference and its limits

(Excerpt from `README.md`, kept as a methodological safeguard.)

> For the second benchmark (`Party House`), I have a manually ordered
> playlist. It is useful as a **qualitative reference**, but it is not
> ground truth: the way I order is not an absolute answer, and more relevant
> orders very probably exist. I therefore do not treat it as a measurable
> target to reproduce. The only reliable judge of “same vibe” is human:
> listen to the transitions and compare how each candidate model orders a
> playlist. The quantitative indicators computed against my order are only
> a **relative** signal *between* models, in support of the listening
> comparison, never a verdict on their own.

## Small errors compound (working hypothesis)

> The task is hard because errors are not isolated: a bad similarity
> judgement has a direct effect on the order, and a wrong link between two
> tracks can propagate along the sequence. My working intuition is that
> these errors compound (“snowball”) — an unproven hypothesis — which makes
> the quality of the underlying similarity metric the critical bottleneck
> of the whole project.
