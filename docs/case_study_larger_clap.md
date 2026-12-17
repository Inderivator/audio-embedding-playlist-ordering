# Case Study — Rejection of `larger_clap_music`

> **Status:** **complete**. The previous "missing information" note (reconciling
> "7 hypotheses" from the README text against the 5 rows of the table below) is
> resolved: there are only 5 hypotheses, and the `README.md` has been corrected
> accordingly.

## Context

`laion/larger_clap_music` produced near-collinear embeddings
(mean cosine ≈ 0.95) on `Playlist_Test`, making the representation unusable for
the task. A structured diagnostic ruled out every plausible bug hypothesis.

## Diagnostic

| Hypothesis | Test | Result |
|---|---|---|
| Preprocessing differs from `clap` | Config diff | Ruled out — identical |
| Pooling choice | `pooler` vs `mean_hidden` | Ruled out — 0.953 vs 0.961, no gain |
| Loading bug in `model_zoo` | Forward probe on 9 tracks | Ruled out — `clap` min=0.532/mean=0.717 vs `larger` min=0.920/mean=0.980 |
| Anisotropy recoverable by centering | Centering ablation | Ruled out — kNN@1 +0.017 only; kNN@5 max 0.310 vs 0.800 for `clap` |
| Loading / cache bug outside `model_zoo` | Vanilla HF pipeline | Ruled out — collapse confirmed (min=0.819, mean=0.936, 193.9M params) |

## Verdict

The checkpoint itself is flat. This is not a pipeline bug, and it is not
recoverable without retraining: the model is unusable for this task.
`clap` (`laion/clap-htsat-unfused`) remains the reference CLAP checkpoint.

## What this case study demonstrates (methodologically)

- A **structured hypothesis-elimination process**, applied to a candidate model
  before rejecting it: preprocessing → pooling → loading → ablation (centering)
  → validation with an independent implementation (vanilla HF pipeline).
- The distinction between a **pipeline artifact** and an **intrinsic limitation
  of the checkpoint**: here the case is settled in favor of the latter.
- A reusable principle: *a bad model cannot be rescued by post-processing* —
  centering only brings a marginal gain (+0.017 of kNN@1) because the problem
  lies upstream (flat embeddings), not in anisotropy.
