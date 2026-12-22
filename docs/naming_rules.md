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
  check-accepted fibroblast, smooth muscle cell, macrophage, or monocyte
  yields to a program-specific descendant. Any check-accepted name yields
  to a program-specific marker on another lineage when its own program is off.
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
