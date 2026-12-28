# AnnoTuneAgent Documentation

[![PyPI version](https://img.shields.io/pypi/v/annotuneagent.svg)](https://pypi.org/project/annotuneagent/)
[![PyPI downloads](https://img.shields.io/pepy/dt/annotuneagent.svg?label=PyPI%20downloads)](https://pepy.tech/project/annotuneagent)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/annotuneagent.svg)](https://anaconda.org/bioconda/annotuneagent)
[![Bioconda downloads](https://img.shields.io/conda/dn/bioconda/annotuneagent.svg?label=Bioconda%20downloads)](https://anaconda.org/bioconda/annotuneagent)
[![Total downloads](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/leelieber2025/AnnoTuneAgent/badges/downloads.json)](https://github.com/leelieber2025/AnnoTuneAgent/blob/badges/history.json)
[![Python versions](https://img.shields.io/pypi/pyversions/annotuneagent.svg)](https://pypi.org/project/annotuneagent/)
[![CI](https://github.com/leelieber2025/AnnoTuneAgent/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/AnnoTuneAgent/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/leelieber2025/AnnoTuneAgent/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24092828.svg)](https://doi.org/10.5281/zenodo.24092828)

AnnoTuneAgent annotates clustered scRNA-seq. `prepare` runs QC, gene
selection, and Leiden clustering. `run` collects a marker score and a
name-model result. The check rule then keeps that name, replaces it, or drops
it. The marker score can still name the cluster when the check drops the
proposal. A cluster can stay unnamed. Clusters with the same title are merged.

The name model is one merged Q6_K GGUF, `Qwen3.5-4B-annotune.Q6_K.gguf` (v15,
paired with `evidence="high_neg"` by default).
It runs locally and copies
a name from the marker dictionary hits (`dictionary_hits`), or replies
`escalate` to abstain. When it abstains, `abstain_policy="parent"` can back
off to the common dictionary parent, or an optional external OpenAI-compatible
LLM (`ModelChain(escalate=...)`, authenticated via `ANNOTUNE_ESCALATE_API_KEY`
only) can adjudicate only the abstained clusters. The check is a
fixed rule. A positive marker supports a type when its log fold change is above
0.5 and it is detected in at least 25% of the cluster. A negative marker
blocks a type when it is that common, its log fold change is at least 1, and
it is higher inside the cluster than outside. A moderate negative keeps the
model name when at least one marker supports it. A severe negative
(`pct_in` at least 0.50 and log fold change at least 2) drops it.
The proposal stays when at least two regular markers support it and none block it.
It is replaced only when it is not supported and exactly one other candidate
is.

The name model runs when `models` is passed. Without it, `run` uses the marker
score only. The weights are on the Hugging Face Hub:
[lieberlee/annotune-qwen3.5-4b-gguf](https://huggingface.co/lieberlee/annotune-qwen3.5-4b-gguf).

```python
import annotuneagent as ata

adata = ata.prepare(adata, species="human")
report = ata.run(adata, "leiden", species="human", subcluster=False)
```

`prepare` expects raw integer counts. AmbiDose ambient subtraction is off
unless you pass `denoise=True` and the unfiltered droplet matrix.

| To | Pass |
|----|------|
| Name the sample column | `batch_key="sample"` |
| Remove doublets | `doublet_method="scrublet"` or `"solo"` |
| Set the chip type | `doublet_chip="10k"` (default) or `"20k"` |
| Set SOLO removal rates per sample | `solo_expected_rates={"sample_a": 0.08, "sample_b": 0.06}` |
| Cluster on scVI latent space | `batch_correction="scvi"` |
| Run Harmony on the scVI latent space | `batch_correction="scvi+harmony"` |
| Subtract ambient RNA | `denoise=True` and per-sample `raw`: a parent folder, or a dict keyed by sample |
| Change the Leiden resolution | `resolution=0.8` |
| Change the highly variable gene count | `n_top_genes=3000` |
| Use scFair for genes and resolution | `scfair=True` |

By default `prepare` selects 2000 genes with Scanpy `seurat_v3` and clusters at
resolution 0.4. A resolution you pass is used as given. With `scfair=True`,
scFair supplies the gene list and the resolution is half of its suggestion.

| Page | Contents |
|------|----------|
| {doc}`installation`, {doc}`quickstart` | Install, then a five-step first run |
| {doc}`tutorials/pbmc8k_annotation` | PBMC 8k: `prepare`, then the name model and the check rule |
| {doc}`tutorials/read_10x_local` | Local 10x output: `read_10x`, `prepare`, then annotation |
| {doc}`tutorials/gse266598_annotation` | GEO GSE266598: download, then `prepare` and annotation |
| {doc}`tutorials/load_model` | Download the weights and run a local or remote model server |
| {doc}`tutorials/report` | What each part of the `run` report is for, including the text to paste |
| {doc}`naming_rules` | Terms, and why a cluster is named, replaced, or left blank |
| {doc}`api/index` | Function signatures |
| {doc}`marker_sources` | Marker reference sources and verification decisions |

```{toctree}
:maxdepth: 1
:hidden:

installation
quickstart
tutorials/index
naming_rules
api/index
marker_sources
```

## Author

**Zhao Li (李钊)** <leelieber@gmail.com>
