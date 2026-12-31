# How a cluster gets its name

You do not need this page to run an annotation. Read it when you want to know
why a cluster was named, replaced, or left blank.

## Terms

| Term | Meaning |
|------|---------|
| marker score | Per-cluster score of each dictionary type from its positive and negative markers. Scores are operational, not probabilities. |
| `dictionary_hits` | The dictionary types the marker score put forward for a cluster. |
| name model | The local GGUF. It copies one name from `dictionary_hits`, or answers `escalate`. |
| check rule | A fixed rule, not a model. It reads each candidate's marker measurements and keeps, replaces, or drops the model's name. |
| `hint`, `final_reason` | Report fields that say why a title was written or withheld. |

A judgment reads the marker score and the name-model result. The check rule
keeps that name, replaces it with the one supported candidate, or drops it.
The marker score can still name the cluster when the check drops the
proposal. The record's `hint` and `final_reason` say why the title was
written or withheld. Those fields stay on the report.
`check_rule` means the check wrote or withheld the title.

## When the model abstains

The model abstains when it answers `escalate`, or when its margin is below
`abstain_threshold`. By default the title then stays blank, even when the
marker score named the cluster, except for two rules: a single specific type
among broad ones, and immature neutrophil. `TaskEndpoint(abstain_policy=...)`
changes that:

| Policy | What it writes after an abstention |
|---|---|
| `"blank"` (default) | Nothing |
| `"agree"` | The name the model proposed below the threshold, when it matches the top marker candidate and the check rule agrees |
| `"marker"` | The same, and a specific marker label the check rule agrees with when the model proposed nothing |
| `"parent"` | Like `"agree"`, and when the low-margin proposal and the top marker candidate differ, backs off to their lowest common dictionary parent if the check rule agrees with it |

These titles have the reason `abstain_fallback` and are listed in
`report["review"]`. Which policy is better depends on the data, so measure it
on datasets with author labels that the model was not trained on:

```bash
python -m annotuneagent.abstain --manifest datasets.tsv \
  --base Qwen3.5-4B-annotune.Q6_K.gguf --output abstain.json
```

`datasets.tsv` has the columns `path`, `cluster_key`, `label_key`, `species`,
and optionally `tissue`. The author labels must be dictionary names. Each
cluster is sent to the model once. `gained right/wrong` counts the clusters a
policy names and the current setting leaves blank. A policy is worth using
when that ratio is at least as good as the precision of the names already
written. On held-out TME Atlas OOD datasets (`current` precision 80.0%),
`agree` gained 1/2 (33.3%), `no_threshold` gained 2/4 (33.3%), and `marker`
gained 3/5 (37.5%), so `"blank"` remains the default. `ata.compare_abstain`
does the same for one AnnData.

## Absent markers

A positive marker is absent when at most 5% of the cluster and at least 15% of
the other cells express it. A gene that is rare everywhere is not counted,
because it may be dropout. The name model always sees these genes. By default
the check rule does not act on them. `TaskEndpoint(absent_policy="block")`, or
`--absent-policy block`, drops a name when at least half of its measured
positive markers are absent.

`python -m annotuneagent.ablate` takes the same manifest as
`annotuneagent.abstain` and compares the evidence classes, including this rule.

## Evidence profiles and `escalate`

`TaskEndpoint(evidence="high_neg")` is the default. It sends enriched
positive, unmeasured, and negative markers to the name model, and omits
`low_pos` and `absent_pos`. `--evidence high_only` also omits negative
markers; `--evidence full` keeps all evidence classes.

When the local model abstains, `run()` uses a two-pass dataset-level context:
Pass 1 collects high-confidence named clusters as sample anchors; Pass 2 first
checks closely related neighbor pairs (`pericyte`/`smooth muscle cell`,
`club cell`/`ciliated cell`, `B cell`/`plasma cell`, `basophil`/`mast cell`)
against anchored peers when the candidate passes the check rule, and then (if
configured) `ModelChain(escalate=TaskEndpoint(url=..., model=...))` or
`--escalate-url` / `--escalate-model` sends remaining abstained clusters—along
with `dataset_context` (`anchored_clusters`)—to an OpenAI-compatible endpoint.
Authentication reads `ANNOTUNE_ESCALATE_API_KEY` only and never forwards
`OPENAI_API_KEY`. The reply must still name a dictionary entry and pass the
check rule. For `pericyte`, `DCN` / `Dcn` is demoted from `neg_high` to
`neg_low` in the model payload and recorded as an advisory note rather than a
hard block in the check rule.

## Reasons

- `cytotoxic_mixture`: both NK and T programs are enriched (either both panels
  are specific, or one is specific with presence below 75% while the other has
  at least two enriched lead markers). The cluster stays unnamed so it can be
  split. A top-ranked `mature NK T cell` whose own panel is specific is written
  as that type. Kept subclusters are scored against all cells and passed to the
  name model when configured; once at least two distinct cell types resolve,
  each labeled child is written while any unresolved sibling stays blank for
  review.

- `no_marker_passed`: none of the name's cited markers passed the expression
  check. The name stays, the hint reads `no marker passed`, and the dotplot
  shows the best-measured cited genes. When the check rule kept that name, a
  different marker call does not replace it, unless the kept name is
  fibroblast, smooth muscle cell, macrophage, or monocyte and the marker is
  a program-specific type on another lineage. Otherwise a marker call that
  passed is written, and an unchecked marker call is tried once.
- A name the check rule accepted stays when no dictionary panel is detected
  in the majority of the cluster. The same is true when the name model and
  the marker score already agree.
  The hint lists the enriched genes that are not in those panels. A
  check-accepted parent title yields to a clear, check-clean marker descendant
  (unless both CD4 and CD8 arms are supported on a T cell cluster). Any
  check-accepted name yields to a program-specific marker on another lineage
  when its own program is off.
- `mixed_programs`: a cluster under 40 cells shows two programs. It stays
  unnamed. The hint lists the programs.
- `near_clear_cluster`: a cluster with an unclear name can inherit a clear
  neighbor's title when it touches only one lineage. Blank or abstained
  clusters are never hard-labeled from 2D UMAP coordinates; instead, when a
  single labeled neighbor carries at least 50% of the cluster's outgoing
  high-dimensional kNN connectivity (`obsp["connectivities"]`), a read-only
  `nearest kNN neighbor` hint is recorded.
- `low_quality`: a cluster is flagged only when it has no title of its own,
  no detected dictionary program (`program_on`), and at least half of its 20
  leading enriched genes are ribosomal proteins detected in at least 70% of
  the other cells. The hint is `ribosomal genes only`. A missing title does
  not flag a cluster. A high ribosomal count share does not flag a cluster
  that already has a title or a detected cell-type program. The cells stay in
  `adata` unless `run(..., drop_ribosomal=True)` is set.

`report["queue"]` lists clusters that still have at least one cell without a
title. A cluster whose cells are all named, including by a subcluster split,
is not in `queue`. A titled cluster that still carries a question is in
`report["review"]`.
