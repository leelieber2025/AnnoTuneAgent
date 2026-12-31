# Changelog

All notable changes to this project are documented in this file.

## [0.2.9] - 2026-12-30

### Added

- Pan-epithelial lineage entries (`epithelial cell`, `CL:0000066`) for human
  and mouse in `markers.tsv` and `ontology_map.jsonl` to cover general and
  tumor-associated epithelial populations when organ-specific subtype markers
  are absent.
- Two-pass dataset-level context in `workflow.models`: Pass 1 collects
  high-confidence named clusters as sample anchors; Pass 2 resolves abstained
  clusters against anchored neighbor peers (`pericyte`/`smooth muscle cell`,
  `club cell`/`ciliated cell`, `B cell`/`plasma cell`, `basophil`/`mast cell`)
  when check-clean, and injects `dataset_context` (`anchored_clusters`) into
  optional `escalate` LLM calls.

### Changed

- Demoted advisory negative markers (`pericyte` `DCN` / `Dcn`) from `neg_high`
  to `neg_low` in `ranked_payload` so they no longer trigger unnecessary local
  model abstention while preserving advisory notes in `check_proposal`.
- Allowed `abstain_policy="agree"`, `"marker"`, and `"parent"` to recover
  low-margin proposals matching the top marker candidate whenever
  `check_proposal` agrees, even if the marker score margin is below
  `min_margin`.

## [0.2.8] - 2026-12-28

### Added

- Refine a check-accepted parent title to the marker score's clear, check-clean
  descendant when both agree on the same lineage (preserving `T cell` when both
  CD4 and CD8 arms are supported).

### Changed

- Updated the `escalate` prompt so external models abstain on cross-lineage
  mixtures, low-quality/ribosomal clusters, or unsupported clusters rather than
  forcing a guess.
- Tightened wording in `README.md`, documentation guides, tutorials, and code
  comments.

### Fixed

- Use `max_completion_tokens` for OpenAI `gpt-5*` / `o1` / `o3` / `o4` models
  (omitting `temperature` on `o1`/`o3`/`o4`) and accept `/openai` base URLs
  (such as Google Gemini's OpenAI-compatible endpoint) in `escalate`.
- Report effective `use_low_pos` (`False` under `high_neg` / `high_only`) in
  `report["provenance"]["model"]`.

## [0.2.7] - 2026-12-27

### Added

- `TaskEndpoint(absent_policy="block")` and `--absent-policy block`. The check
  rule drops a name when at least half of its measured positive markers are
  absent from the cluster and expressed in other cells. The default, `ignore`,
  keeps the titles of 0.2.6.
- `python -m annotuneagent.ablate` compares evidence classes (low-detection,
  absent, negative, unmeasured) on datasets with author labels, with `--rescore`,
  reference-quality filters (`--min-labeled`, `--min-purity`), and per-cluster
  action margins.
- `abstain_policy="parent"` backs off to the lowest common dictionary parent
  when a low-margin proposal and the top marker candidate differ and the check
  rule agrees with that parent.
- `TaskEndpoint(evidence=...)` and `--evidence high_neg|high_only|full` expose
  the evidence profiles directly in `run()` and the CLI. Default is now
  `"high_neg"` (enriched positive, unmeasured, and negative markers, omitting
  `low_pos` and `absent_pos`) to match the v15 GGUF weights, and
  `DEFAULT_ABSTAIN_THRESHOLD` is calibrated to `0.75` on the v15 validation set.
- Optional `ModelChain(escalate=...)` and `--escalate-url` / `--escalate-model`
  to adjudicate abstained clusters with an OpenAI-compatible stronger LLM while
  enforcing dictionary membership and `check_proposal` guardrails (reads
  `ANNOTUNE_ESCALATE_API_KEY` only; never forwards `OPENAI_API_KEY`).

### Fixed

- Refined 4 overly strict negative markers in `markers.tsv` (`CD14` on human
  `CD16-positive monocyte`, `GZMK` on human `CD8 TEMRA cell`, `Ccr2` on mouse
  `non-classical monocyte`, `Cd209a` on mouse `plasmacytoid dendritic cell`)
  and downgraded `DCN`/`Dcn` on human and mouse `pericyte` to advisory-only
  (warn in notes without hard veto). Note: because these refinements and the
  `high_only` ablation were analyzed on the 14 TME Atlas datasets, final
  independent evaluation of 0.2.7 must use new unseen datasets.

## [0.2.6] - 2026-12-25

### Added

- `TaskEndpoint(abstain_policy=...)` and `--abstain-policy`. `blank` is the
  default and keeps the titles of 0.2.5. `agree` writes a name that only the
  abstain threshold stopped, when the marker score and the check rule name the
  same type. `marker` also writes a specific marker label when the model
  proposed nothing. These names have the status `review` and the reason
  `abstain_fallback`.
- `compare_abstain`, and `python -m annotuneagent.abstain` for a list of
  datasets. The model is asked once per cluster and every policy is settled
  from the same replies.
- `report["provenance"]`: package versions, the dictionary and prompt digests,
  the SHA-256 of the local GGUF, the abstain settings, and the run settings.
- A test locks the rendered prompt and its tokens. `annotuneagent[models]`
  now requires `transformers>=4.45.2,<6`.

### Changed

Written names do not change in this group. Reports and messages do.

- A cluster with no title now says why in `hint`: what the name model proposed,
  the margin when the abstain threshold dropped it, the negative genes that
  blocked it, the two best marker scores, a possible mixture, and positive
  markers the matrix does not have.
- `report["model_summary"]` counts named, abstained, below-threshold, and failed
  model calls. Failed calls are logged as a warning, and each row of
  `report["clusters"]` has `model_error`.
- A dropped connection or a 429, 502, 503, or 504 reply is tried twice more.
  A local server that exits is started again once. After three server failures
  in a row the remaining clusters are not sent.
- The GGUF, `llama-server`, and a server already running are checked before
  scoring. `model_clusters` rejects an unknown cluster id.
- The tissue suggestion is a warning, logged before the models run.
- A titled cluster under 20 cells is flagged when no model ran, too.
- `run` warns when fewer than half of the dictionary's positive markers are in
  the matrix, and says when `var_names` are Ensembl ids or another species.
- `prepare` warns when no mitochondrial gene is found, when QC removes more than
  half of a sample, and when variable genes cannot be fit per sample. A missing
  sample value is an error.
- The command line prints one line for an input error and exits 2. It exits 3
  when every model call failed; the marker titles are still written. `--debug`
  shows the traceback. `--version` is added.

### Fixed

- Requests to a local server no longer go through `http_proxy`.
- A dotplot that cannot be written, for example a PDF open in another program,
  no longer discards the report. The reason is in `report["dotplot_error"]`.
- Packaged tables are read as UTF-8 on every system.

## [0.2.5] - 2026-12-21

### Changed

- The check rule reads the same fold change as the marker score (pseudocount 1 at CP10K). The name-model payload is unchanged.
- `run` flags ribosomal-only clusters and keeps their cells. `drop_ribosomal=True` removes them.
- `prepare` raises `ImportError` when a selected optional package is missing.
- Dictionary parents count as lineage when Cell Ontology does not link the two names.
- Human naive CD4 and CD8 T cell panels include `CD4` and `CD8A`/`CD8B`.

### Fixed

- Install scikit-image for Scrublet through `scanpy[scrublet]`.
- Scrublet calls follow the cells when barcodes repeat across samples.
- An empty cell no longer turns off the mitochondrial and top-gene QC rules.
- Raw counts with a leftover `uns["log1p"]` are rejected.
- The Wilcoxon cache is rebuilt when `var_names` change.
- Read gzipped two-column GEO gene tables, and refuse a sample with two mtx matrices.
- `run` rejects repeated cell names before scoring.
- Sparse specific markers still support a name in the check rule.
- A flagged ribosomal cluster keeps its gene query and is listed in `report["review"]`.
- HBEGF and RPS6K genes are no longer counted as hemoglobin or ribosomal genes.

## [0.2.4] - 2026-12-19

### Changed

- Name model is `Qwen3.5-4B-annotune.Q6_K.gguf`.
- Launch and stop local `llama-server.exe` directly on Windows (`CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`, `PATH` DLL lookup, and `proc.terminate()`), keeping `AnnoTuneLoader` as an optional GUI fallback in docs.
- Prioritize tissue-page and multi-positive candidates in `ranked_payload` so one-gene core or other-page types do not crowd out tissue-page hits.

## [0.2.3] - 2026-12-06

### Changed

- Batch `select_marker_panels` into a single `marker_statistics` pass across written labels.
- Scale local `llama-server` slots (`-np`) and context (`-c`) with `ANNOTUNE_MODEL_WORKERS`, and accept `--abstain-threshold none` on the CLI.
- Request structured JSON and `logprobs` on OpenAI-compatible chat endpoints, and strip code fences in `parse_decision`.
- Remove legacy `local_models`, `Decision.markers`, and unused v8/v9 payload helpers; rename matrix organ sniffing to `workflow.sniff_tissues`.
- Point local-model docs at `annotuneagent[models]` and `~/annotune-models`.

### Fixed

- Omit the `lora` field and cache empty `/lora-adapters` lists when `complete_url` calls a merged GGUF server.
- Resolve legacy gene aliases in `gene_vote` (including `requires_any`).
- Guard `load_tokenizer` with a lock under concurrent model workers.
- Pass `spmatrix=False` to `scipy.io.mmread` when supported.

## [0.2.2] - 2026-12-05

### Changed

- Multithread sparse cluster sums. Columns are split by stored counts, and `OMP_THREAD_LIMIT` caps the threads.
- Write mature NK T cell when that panel is specific and the NK leads have no `Ncr1` or `KLRF1`.
- Write immature neutrophil when the model abstains and mature neutrophil genes are absent.
- Omit closed clusters and unsupported names from `cluster_choices`.
- Require kNN share 0.75 when two names are supported.

### Fixed

- Keep `abstain_threshold=None` so URL workflows skip calibration.
- Pass `targeted_panel` through scoring, retests, and subclusters.
- Resolve gene aliases in marker validation and dotplots.

## [0.2.1] - 2026-12-04

### Changed

- Name model is `Qwen3.5-4B-annotune-v10.2-name.Q6_K.gguf`. The prompt schema stays `v10.1`.
- `--abstain-threshold` defaults to 0.5. A moderate negative keeps the model name when one marker supports it.
- `logfc` follows the normalization target. `fit_ranker`, `conformal_quantile`, and `mltools` are removed.

## [0.2.0] - 2026-12-04

### Added

- New `v10.1` name model (`Qwen3.5-4B-annotune-v10.1-name.Q6_K.gguf`), trained on 6,828 clusters across 180 datasets and 283 cell types.
- `v10.1` name prompt (`maxlen=3072`, compact JSON) with `pct_in`/`pct_out`, `low_pos`, `absent_pos`, `unmeasured_pos`, `neg_high`, and `neg_low`.
- Multi-page `tissue` input (e.g. `["bone", "muscle"]` or `"bone, muscle"`).
- Support markers `Bglap2` and `Pth1r` for mouse bone `osteoblast`, and add `immature neutrophil` (`bone` page, `CL:0000582`).

### Changed

- Settlement now trusts model proposals with verified support and respects explicit `escalate` abstentions, with rules acting as guardrails.
- `check_proposal` filters ambient negative markers (`pct_in - pct_out >= 0.05`) and counts `low_pos` toward `proposal_support`.
- Lower rule negative-marker score weight from `0.5` to `0.25`, and restrict rule veto on model proposals to severe negatives (`pct_in >= 0.50`, `logfc >= 2.0`) or fewer than two positive markers.
- Score initial subclusters against all cells, run the `v10.1` model on kept subclusters, and write labeled subclusters when multiple types resolve even if some sibling subclusters remain unlabeled.
- Expand `cytotoxic_mixture` to catch partial T+NK mixtures (e.g. ~60% T + ~40% NK) without flagging high-CD3 cytotoxic T cells.
- Replace 2D UMAP hard label copying on blank clusters with read-only high-dimensional kNN neighbor hints.
- Upgrade package status from Alpha to Beta.

### Fixed

- Replace `MZB1` with `TNFRSF17` in human `plasmacytoid dendritic cell` negative markers, and remove `CTSK`/`Ctsk` from `osteoblast` negative markers.
- Fix `<40`-cell unanimous check that still referenced the removed `ml` endpoint.
- Skip `eligible is False` candidates in `_detected_programs` and `_marker_judgment`.
- Prevent `ribosomal genes only` removal on clusters with a detected dictionary program.

## [0.1.10] - 2026-12-02

### Changed

- `uns["annotune_prep"]` keeps only the settings needed to read the matrix.
  QC thresholds, per-sample doublet rows, and cell and gene counts stay off
  the object. `write_h5ad` writes them to `<stem>_annotune_prep.json`.

### Added

- Tutorial `read_10x_local`: reads two local 10x samples (one h5, one mtx)
  with `read_10x`, runs `prepare` with one batch per sample, then annotates
  with `run` and splits the labels by sample.

## [0.1.9] - 2026-12-01

### Changed

- `ModelChain` holds the name endpoint only. `--ml-url` and `--ml-adapter`
  are removed. The check rule still keeps, replaces, or drops the name.
- A CLI run with `--species` and neither `--types` nor `--hypotheses` uses
  the built-in dictionary. `--cluster-key` is checked before the input is
  read. A missing optional package exits 2.
- Samples that share one GEO condition are reported with a warning.
  A saved marker dot plot closes its figure.
- The cluster workflow is the `annotuneagent.workflow` package. The public
  names also include `attach`, `dictionary_hypotheses`,
  `hypotheses_from_names`, `marker_names`, `suggest_tissues`,
  `tissue_pages`, `fit_ranker`, and `conformal_quantile`.
- Lint runs mypy, and ruff also checks bugbear and pyupgrade.

## [0.1.8] - 2026-11-20

### Changed

- A check-accepted fibroblast, smooth muscle cell, macrophage, or monocyte
  yields to a program-specific marker on another lineage, and to a
  program-specific descendant. One broad title does not replace another.
  Any check-accepted name yields when its own program is off and the marker
  is program-specific on another lineage.
- A name the check rule accepted stays when no dictionary panel is on.
  The same keep applies when the name model and the marker score agree,
  unless an ML call is on another lineage. The hint lists the uncovered genes.
- Tongue maps to the skin page. An author tissue that matches one page,
  such as large intestine, uses that page's aliases.
- Dictionary panels with one positive gene now have a second, except human
  juxtaglomerular cells (`REN`). Prostate basal cells add KRT14 and KRT15.
  Non-keratinized squamous epithelium is KRT4 and KRT13. Tenocytes add COMP
  and CILP. Lyve1-positive macrophages use LYVE1 and F13A1, with PRG4 as a
  negative. Mouse pericytes include Notch3. Superficial-zone chondrocytes
  use PRG4, SFRP1, and COL2A1. Mammary basal cells use KRT5, KRT14, and
  ACTA2. Smooth muscle treats KRT5 and KRT14 as negatives. Luminal mammary
  epithelium adds KRT19.
- Marker dot plots use square cells. The load-model tutorial downloads the
  one merged GGUF. Docs include the Bioconda install and weekly download
  badges.

## [0.1.7] - 2026-11-19

### Fixed

- Remove the unused merged-id list in `merge_same_labels`. `ruff` failed the
  0.1.6 tests job on that assignment. Annotation behavior matches 0.1.6.

## [0.1.6] - 2026-11-19

### Changed

- `run` calls the name model only. The check rule keeps that name, replaces
  it with the one other supported candidate, or drops it. A supporting marker
  has logfc above 0.5 and pct_in of at least 0.25. A blocking negative has
  pct_in of at least 0.25 and logfc of at least 1. A cluster whose name the
  check rule accepted is not split.
- The name prompt lists the top 35 Wilcoxon genes. An enriched support gene
  is appended only after a positive marker already qualifies. Low or
  undetected genes stay out.
- The name weight is one merged GGUF,
  `Qwen3.5-4B-annotune-v9k-name.Q6_K.gguf`. Pass it as `TaskEndpoint(base=...)`
  or `--base`. The server context for that call is 2048.
- `adata` gains `annotune_label`, and `annotune_sub` only when a cluster
  stays split. Status, hints, and merged cluster ids stay on the report.
- `write_h5ad` is no longer part of the public API. `--output-h5ad` still
  writes the file and stores the QC report as JSON.
- The marker dictionary adds rare types, including plasmablast,
  myofibroblast, BEST4+ enterocyte, mouse ILC1, muscle fiber subtypes,
  bone-marrow stroma, juxtaglomerular cells, urothelial basal and umbrella
  cells, spermatogenic stages, mammary luminal subsets, adrenal zones,
  decidual stroma, mouse trophoblast, and thymic epithelium. Human prostate
  luminal cells use ACP3. Human non-peptidergic nociceptors no longer treat
  CALCA as a negative. Mouse corneal epithelium uses Krt12 and Krt5.
  Colonocyte keeps CL:1000347.

### Fixed

- A cluster removed as `ribosomal genes only` still prints its enriched-gene
  paragraph.
- A later split can write `parent.child` ids after the subcluster column has
  been turned into a categorical.
- Subcluster PCA on a sparse matrix uses `arpack`.

## [0.1.5] - 2026-11-17

### Changed

- Mitochondrial QC uses 3 median absolute deviations on the upper side of
  log1p(percent), fit inside each sample. A cell is removed only when its
  mitochondrial share also exceeds 8%. `max_pct_mt` is still an optional
  hard cap.
- A title that the name model and the ML model already agree on stays written
  when its cited markers fail the expression check. A different marker call
  does not replace it, unless that marker program is specific and the agreed
  program is not on. Otherwise the hint stays `no marker passed`.
- The cluster query lists up to 20 enriched genes. It listed 10.
- A cluster is removed only when it has no title of its own and at least
  half of its 20 leading enriched genes are ribosomal proteins
  detected in at least 70% of the other cells. A missing title alone does
  not remove it. A cluster that already has a title stays. The hint is
  `ribosomal genes only`.
- `prepare` with `show=True` no longer draws the highly variable gene plot
  or the two scatters of total counts against gene count and mitochondrial
  percent.
- `run` no longer draws a UMAP colored by `annotune_cluster`. The merged ids
  stay in `obs["annotune_cluster"]`. The label UMAP is unchanged.
- `annotation_code` includes `drop_clusters`. The list starts empty. Cluster
  ids placed there are removed before the labels and plots. An empty Leiden
  category left by that removal is dropped. A cell type with no remaining
  cells is left out of the UMAP legend and the dotplot.
- A cluster whose cells were removed is not split afterwards.
- A split prints one Queries block for each remaining child, and adds that
  child to `report["clusters"]`. The paragraph gives the marker judgment and
  the genes enriched against the other cells.
- A cluster whose name and ML calls are endothelial cell and pericyte is
  split even when a child stays unlabeled. A labeled child names every
  cell in that child. Children of a lineage split are scored against every
  other cell. When pericyte and smooth muscle cell are both specific, neither
  name is written. The hint is `pericyte or smooth muscle cell`. When only
  one of those programs is specific, that name is written.
- Subclustering a cluster of fewer than 200 cells tries resolutions 0.1
  and 0.2. A cluster of 200 to 499 cells tries 0.2 and 0.4. Larger
  clusters still try 0.6, 1.0, and 1.4. Silhouette chooses. On 141 cells,
  0.2 keeps two groups.
- A split between two names keeps at most two child clusters. Resolutions
  that make more groups are skipped, and 0.05 and 0.1 are tried first.
  Every cell in a labeled child takes that child's name.

## [0.1.4] - 2026-11-16

### Fixed

- A cytotoxic mixture that is not fully split stays `review`, with reason
  `cytotoxic_mixture` and a hint that NK and T programs are both enriched.
  `evaluate` scores a workflow record by `written_label`, so that cluster is
  not counted as a marker hit. Pass `prediction_key="annotune_label"` to score
  the labels written on the cells.
- Child labels of a cytotoxic mixture are written only when every child has a
  label.
- `annotate` skips a support gene that is absent from the matrix.
- Adapter ids from `/lora-adapters` are cached only after the name file and
  the ml file are both parsed. A failed read, or a list that does not name
  both adapters, is tried again on the next request. Until then the load
  order is name 0 and ml 1.

### Changed

- `evidence_agreement` that is not program-specific stays written. The hint
  is `weak agreement on {label}` and the cluster stays in the review list.
  A one-gene panel cannot meet the specific test, so that agreement is left
  unchanged. When no candidate panel is detected in the majority, the status
  is `out_of_dictionary`, no name is written, and the hint lists genes that
  are high and not in the dictionary panels.
- A cluster with no title takes a name that is already written on a cluster
  it touches on the UMAP. Connection is the distance between the closest
  cells, within two typical neighbor spacings. The shorter distance wins.
  A name withheld as `out_of_dictionary` is not copied. The hint records the
  neighbor and the distance.
- A subcluster whose cells all receive one title is dropped. The parent
  keeps that title, and the child ids are not left as unresolved clusters.
  A cytotoxic mixture is left split.
- A cluster is split when the name model and the ML model name different
  lineages, including one the marker score already named. The split is kept
  only when the children receive more than one title.
- When no panel is detected and the calls are endothelial cell and pericyte,
  endothelial cell is written if an endothelial gene is enriched and no
  pericyte program gene is. The hint is `endothelial cell rather than pericyte`.
- Each ranking row records `presence`, the mean fraction of cluster cells
  that express the positive markers. Presence does not choose the name.
- Every cluster gets an enriched-gene query.
- `read_geo` stores each GEO characteristic on `obs`. A time point is also
  `obs["day"]`, and a treatment or stimulus is also `obs["treatment"]`. Those
  words are read from the sample title when the record does not name them.
  `obs={...}` adds or replaces sample-level columns with the same syntax as
  `groups`.
- The docs state that one missing positive gene stays in the panel and scores
  0. `ANNOTUNE_API_KEY` is documented for a server started with `--api-key`.
- A cluster whose top marker panel is a specific `mature NK T cell` is named
  as that type. NK and T programs that are both specific still withhold a
  title when another type ranks first.
- Limb `Schwann cell` uses `MOG`/`Mog` as the oligodendrocyte negative marker.
  `PLP1`/`Plp1` stays off that negative list because Schwann cells express it.

## [0.1.3] - 2026-11-11

### Added

- Dictionary rows for macrophage, mature NK T cell, choroid plexus epithelium,
  kidney connecting tubule epithelium, retinal horizontal and amacrine cells,
  skeletal muscle myoblast, ovarian stroma, Merkel cell, small-intestine
  transit amplifying cell, limb Schwann cell, and brain innate lymphoid cell.
- `evaluate(..., raw_label_key=...)`. A mapped name is the reference only when
  it is the majority of every author-labeled cell. An unmapped raw majority
  stays unmapped.
- `write_h5ad` saves a prepared AnnData with its QC report.
- `ANNOTUNE_API_KEY` is sent as a bearer token.

### Changed

- A marker score caps each gene's log2 fold change at 3. A fired negative marker
  subtracts half of one positive gene's share and still blocks a hard marker
  label.
- When a call touches both CD4 and CD8, the written title is T cell. A cluster
  whose NK and T panels are both specific is a cytotoxic mixture. A tissue
  macrophage or alveolar fibroblast named by a model is kept when its own
  panel is on. Effector-memory CD8 is not written when a MAIT marker is
  enriched.

### Fixed

- `dictionary_hits` order no longer depends on the input file name. The
  command line and the Python API use the same fixed seed.
- A negative marker that is absent from the matrix stays on the ML panel.
  `n_negative_unmeasured` counts it, and the marker score does not.
- `annotuneagent[models]` installs `jinja2`, which the chat template needs.
  `run` with model endpoints checks `transformers` and `jinja2` before
  scoring instead of failing at the first cluster.
- Model runs no longer stop on a one-cell cluster, an integer cluster
  column, or unused categories. Wilcoxon skips clusters with fewer than two
  cells; their model calls are recorded as failed.
- A label needs a positive gene that is enriched and detected in 25% of the
  cluster, the same rule as the score.
- A model URL with a trailing slash no longer posts to `//completion` (404).
- A server not started by this process is called with the adapter ids its
  `/lora-adapters` file names give, so `--lora ml.gguf,name.gguf` is not
  swapped. A server started with repeated `--lora` flags is recognized.
- `TaskEndpoint(system=...)` is used on the URL path.
- The report shows `escalate` for an ML escalation instead of `null`.
- `--hypotheses` reads UTF-8 with or without a BOM, accepts `support` and
  `requires_any`, and rejects non-list gene fields. `Hypothesis("x",
  positive="CD3E")` is one gene, not four letters.
- `read_geo` keeps an uncompressed `features.tsv` or `genes.tsv`.
- `evaluate` treats a cluster with no record as uncertain.

## [0.1.2] - 2026-11-10

### Added

- `geo_info` reads a GEO series record: sample titles, accessions, and
  characteristics, without the count matrices. `read_geo` downloads the
  samples you name and joins them. `groups` sets `obs["group"]`. The GEO
  title stays in `obs["sample"]`.
- A tutorial runs [GSE266598](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE266598)
  from the series page through `prepare` and annotation.

### Fixed

- The CLI refuses to write the JSON report, the labeled h5ad, or the marker
  PDF onto an input file, or to use one path for two of those outputs.
- A T-cell subtype with no receptor gene detected in 25% of the cluster is
  left out of `dictionary_hits`, is not a vote, and is not written when it is
  the only name still in the judgment.
- `read_geo` keeps an uncompressed 10x file uncompressed. Several h5 matrices
  use the one filtered file; otherwise the call raises. A sample title that
  contains spaces can be passed as one string.
- Reusing a server this process did not start checks `/props` and
  `/lora-adapters` again.

- `prepare` drops a stored neighbors record that has no `n_neighbors` before
  it builds the graph. Hao 2021 PBMC carries that record, and Scanpy raised
  `KeyError` on it.
- A marker score keeps every positive gene in the mean. A gene detected in
  fewer than 25% of the cells contributes 0. Dropping that gene let monocyte
  clusters match memory CD4 T cell on `S100a4` and `Cd44` alone.
- A name whose cited markers fail the expression check is not kept when the
  name and ML models agree on another lineage. A marker call that already
  failed is not written again in its place.
- A name under T cell cannot win the marker score unless `CD3D`, `CD3E`,
  `CD3G`, or `TRAC` is detected in at least 25% of the cluster. Mouse symbols
  are `Cd3d`, `Cd3e`, `Cd3g`, and `Trac`. The T cell row itself is unchanged.
- Human memory CD4 T cell uses `SLC4A10` and `TRAV1-2` as negative markers.

## [0.1.1] - 2026-11-09

### Fixed

- A running server is checked with `/props` and `/lora-adapters` when `/proc`
  is unavailable, so Windows and macOS can reuse a server this package did
  not start.
- A `TaskEndpoint` URL calls `/completion` and enables one LoRA adapter for
  that request. When `maxlen` is omitted, name allows 2048 tokens and ML
  allows 8192. An ML prompt does not fit in the name limit.
- A model request waits 600 seconds. `ANNOTUNE_TIMEOUT` or the `timeout`
  argument overrides it. Health checks stay at 2 seconds.
- On Windows, a process check does not call `os.kill`.

### Changed

- The load-model tutorial points Windows users to
  [AnnoTuneLoader](https://github.com/leelieber2025/AnnoTuneLoader).
- A tutorial explains each field of the `run` report. The `Queries` paragraph
  is text to paste into another model.

## [0.1.0] - 2026-11-09

First public release.

### Added

- `read_10x(base, samples)` reads one filtered 10x matrix per sample folder
  (h5 preferred over the mtx directory), makes gene and cell names unique,
  and joins the samples.
- `prepare` fits QC per sample and prints the numeric cutoffs: total counts,
  genes per cell, percent of counts in the top 20 genes, and mitochondrial
  percent together with the 8% floor. Ribosomal and hemoglobin shares are
  recorded and not used as filters.
- `prepare` normalization is `norm="log1p"` (default) or `norm="shifted"`.
  Neighbor-graph batch correction is `none`, `harmony`, `combat`,
  `scanorama`, `scvi`, or `scvi+harmony`.
- Scrublet and SOLO run per sample on the filtered unnormalized counts.
  `doublet_chip` is `"10k"` (0.8% multiplets per 1,000 recovered cells) or
  `"20k"` (0.4% per 1,000). `solo_expected_rates` replaces that rate.
  AmbiDose, when enabled, runs per sample.
- `run` collects three results for each cluster: the marker score, the name
  model, and the ML model. A judgment reads those results and writes the
  title. The title is a dictionary name. The name and ML models run when a
  model chain is passed. The name model copies a name from the marker
  dictionary. The ML model is trained on machine-learning measurements of
  the cluster (differential expression and marker-panel statistics) and
  copies a name from those candidates. A cluster can stay unnamed. A cluster
  with two programs and fewer than 40 cells keeps the name when marker,
  name, and ML agree. An unclear cluster can take the title of the one clear
  cluster it touches.
- `annotate` scores caller-supplied positive and negative markers.
  `evaluate` compares cluster labels with a majority author label.
- The CLI entry point is `annotuneagent`.

### Changed

- GGUF weights are not in the package. They are downloaded separately. The
  tokenizer, marker table, and Cell Ontology snapshot are installed with the
  package.
