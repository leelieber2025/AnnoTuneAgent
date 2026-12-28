# Read the report

`run` returns a dictionary and prints a `Queries` block. Each block is one
cluster. AnnoTuneAgent does not send this text to the name model
or any other service. Copy the paragraph under the heading and
paste it into another model.

## The heading

```text
cluster 0  monocyte  no marker passed
```

The three fields are the cluster id, the written title, and the hint. A
cluster with no title prints `no label` in the middle. The heading stays in
the notebook. It is not part of the question.

`no marker passed` means the title `monocyte` was written, and none of its
cited markers passed the expression check. The name stays. The dotplot still
draws the best-measured cited genes for that type.

```text
cluster 2  CD14-positive monocyte  conflict: marker neutrophil
```

The written title is `CD14-positive monocyte`. The marker score named
`neutrophil`, and that name is not on the same Cell Ontology lineage as the
title. The hint records the other call. Several disagreements are joined
with commas.

## The paragraph to paste

```text
human, 1728 cells. What cell type is this cluster?
Enriched versus other cells: HLA-DRA (in 1.00, out 0.62, logfc 2.46); HLA-DRB1 (in 0.99, out 0.65, logfc 2.15); CD74 (in 1.00, out 0.93, logfc 1.84); LGALS2 (in 0.74, out 0.15, logfc 3.40); HLA-DPB1 (in 0.95, out 0.56, logfc 2.08); HLA-DRB5 (in 0.94, out 0.53, logfc 1.96); PID1 (in 0.70, out 0.19, logfc 2.78); CPVL (in 0.84, out 0.36, logfc 2.07); HLA-DPA1 (in 0.96, out 0.58, logfc 1.98); LYZ (in 1.00, out 0.65, logfc 3.01).
Also detected: CD14 (in 0.87, out 0.42, logfc 1.71); FCN1 (in 0.99, out 0.59, logfc 1.83); CSF1R (in 0.62, out 0.31, logfc 1.16); S100A8 (in 1.00, out 0.57, logfc 2.39); VCAN (in 0.94, out 0.50, logfc 1.59); S100A4 (in 1.00, out 0.95, logfc 0.81); ANXA1 (in 0.81, out 0.69, logfc 0.35).
```

The first line is the species, the tissue pages when `run` was given any, the
number of cells, and the question. Paste from this line through `Also
detected`.

`Enriched versus other cells` lists up to 20 genes that are higher in this
cluster than in the other cells, in Wilcoxon order. `in` is the fraction of
cells in the cluster where the gene is detected. `out` is that fraction in
the other cells. `logfc` is the Scanpy log fold change.

`Also detected` lists markers of dictionary programs that are on in this
cluster, detected in at least half of its cells, and not already in the
enriched list. The list stops at 16 genes.

A split adds one block for each child. The id is the child id, for example
`16.0`. That paragraph has a `Judgment` line before the enriched genes. The
genes are higher in that child than in the other cells. A child with no
single name says so in that line.

A cluster is flagged as `low_quality` only when it has no title of its own,
no detected dictionary program, and at least half of those 20 genes are
ribosomal proteins that are also detected in at least 70% of the other cells.
The heading hint is `ribosomal genes only`, the cluster stays in `adata`, and
it is listed in `report["review"]` with its enriched-gene paragraph. Pass
`run(..., drop_ribosomal=True)` to remove those cells instead. A missing title
alone does not flag it. A high ribosomal count share does not flag a cluster
that already has a title.

The check result is already in the written title. Use the paragraph when you
decide whether to keep or change that title in `annotation_code`.

The same paragraph is `query` on `report["clusters"]` and on
`report["review"]`.

## One row per cluster

`report["clusters"]` has one row per cluster. The columns stay separate. A
title is not a vote count.

| Column | What it is |
|---|---|
| `cluster` | Leiden id. A remaining child of a split is an extra row, for example `16.0` |
| `cells` | Cells in that cluster |
| `marker` | Name from the marker score, or none |
| `name` | First name copied by the name model. `failed` when the call failed. The action when the reply named nothing |
| `check` | Name kept or chosen by the check rule. Empty when the rule dropped the proposal |
| `label` | Title written onto the cells. Empty when the cluster stays unnamed |
| `hint` | The question printed after the title. Empty when there is nothing to ask. Weak agreement keeps its title and puts the doubt here. A name outside the dictionary lists the unexplained genes here. Endothelial cell is written instead of pericyte when an endothelial gene is enriched and no pericyte program gene is; the hint is `endothelial cell rather than pericyte`. When a split child is specific for both pericyte and smooth muscle cell, neither name is written and the hint is `pericyte or smooth muscle cell` |
| `query` | The paragraph to paste. Present for every cluster that has a Wilcoxon table, including each remaining child. A child paragraph includes the marker judgment |
| `status` | Cluster outcome (`named`, `review`, `removed`, etc.) |
| `reason` | Why the title was written or withheld |
| `model_error` | Why the name model gave no answer for this cluster. Empty when it answered or was not used |
| `ontology` | Cell Ontology id for the written title. `pending` means the id is not a reviewed row |

`adata.obs["annotune_label"]` is the title. Hints and status stay on the
report. The Leiden column is kept. `annotune_sub` is present only when a
cluster stays split.

A cluster with no title has a hint that says why. The parts are joined with
semicolons, and only the ones that apply are written:

| Part of the hint | Meaning |
|---|---|
| `model abstained, written from the marker score` | Written by `abstain_policy="agree"`, `"marker"`, or `"parent"`. The title is a fallback call, for review |
| `step: "escalate"` (in `record["rounds"]`) | Recorded when an optional `ModelChain(escalate=...)` fallback LLM adjudicated an abstained cluster (configured endpoint also appears in `report["provenance"]["model"]["escalate"]`) |
| `model abstained` | The name model answered `escalate` |
| `model proposed X, margin 0.30 below 0.75` | The model named X, and `abstain_threshold` turned it into an abstention |
| `model proposed X, blocked by CD3D` | A negative marker of X is enriched |
| `model call failed: ...` | No usable reply. The text is the first line of the error |
| `marker score: X 3.00, then Y 0.60` | The two best marker scores. `(close)` means the gap is under `min_margin` |
| `possible mixture: ...` | Two lineages each have enriched genes in part of the cluster |
| `3 of 4 X markers are not in the matrix: ...` | X cannot score well here, whatever the cells are |

## What to read first

`report["review"]` is the clusters to read first. The order is a reading
order, not an accuracy score.

| Priority | Which clusters |
|---|---|
| 0 | No title |
| 1 | A title written after the model abstained, a conflict, close marker scores, weak agreement, a name outside the dictionary, or endothelial cell rather than pericyte |
| 2 | A model call failed |
| 3 | Fewer than 20 cells |
| 4 | Any other hint |

`report["queue"]` lists clusters that still have at least one unlabeled cell.
A cluster whose cells are all named is not in `queue`, even when that cluster
has no single title of its own. A titled cluster with a hint is in `review`.

## The rest of the report

| Field | What it is |
|---|---|
| `records` | The working record for each cluster, including model rounds and the marker ranking |
| `dropped_hypotheses` | Dictionary types left out because none of their positive markers are in the matrix |
| `subclusters` | One split of a cluster the marker score did not label, of a cytotoxic mixture whose top panel is not a specific mature NK T cell, and of a cluster whose name call and another supported program are different lineages when the children receive more than one title. Two names produce at most two child clusters, and every cell in a labeled child takes that child's name. Those children are scored against every other cell. A child specific for both pericyte and smooth muscle cell stays unlabeled. A split whose cells all have one title is dropped. Empty when `subcluster=False` or nothing was split |
| `arbitration` | Clusters that were not given the status `named` |
| `merged` | Titles that group more than one cluster |
| `all_labeled` | True when every cell has a title |
| `written` | True when at least one cell has a title |
| `label_key` | The `obs` column that holds the title. `None` when nothing was written |
| `marker_dict` | Genes drawn in the dotplot, in column order |
| `marker_validation` | Measurement of each cited gene, and why it was kept or left out |
| `marker_status` | Per written type. `no_marker_passed_expression_check` is the check behind `no marker passed` |
| `marker_thresholds` | The cutoffs used for that check |
| `dotplot` | Path of the PDF when `dotplot_path` was set |
| `dotplot_error` | Why that PDF was not written. The rest of the report is still complete |
| `model_summary` | How many clusters the name model was asked about: `named`, `abstained`, `below_threshold`, `failed`, and the errors. `None` when no model was passed |
| `doublets` | Doublet summary stored by `prepare` |
| `tissue` | Tissue page or pages passed to `run` |
| `suggested_tissues` | Tissue pages detected from organ-specific markers when `tissue` was omitted |
| `tissues` | Tissue pages available for the species |
| `provenance` | Package versions, dictionary and prompt digests, the SHA-256 of the local GGUF, the server build, the abstain settings, and the run settings. Compare `provenance["model"]["weights"]["sha256"]` with the checksum in {doc}`load_model` |
| `annotation_code` | Python that redraws the UMAP and the dotplot from the written titles |

`annotation_code` copies the titles into `cluster2celltype`. Clusters with no
title are left out of that map and listed under `cluster_choices` when the
record has candidate names. `drop_clusters` starts empty. Put cluster ids in
that list, for example `["12"]` or `["12", "15"]`, to remove those cells
before the labels and plots. A cell type that then has no cells is left out
of the legend and the dotplot. Edit the map or `fine_order`, then run the
snippet on the annotated object. {doc}`../quickstart` records the expression
cutoffs used for the dotplot.
