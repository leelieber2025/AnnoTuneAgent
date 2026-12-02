# Tutorials

`prepare` is the first call. It prints the QC rules, then draws the QC
figures and the UMAP. `run` collects the marker score and the name-model
result. The check rule keeps, replaces, or drops that name. The model server
stays loaded between calls.

| Page | Contents |
|----------|----------|
| {doc}`pbmc8k_annotation` | Public PBMC 8k: `prepare`, then the name model and the check rule |
| {doc}`read_10x_local` | Cell Ranger output on disk: `read_10x`, `prepare` with one batch per sample, then annotation |
| {doc}`gse266598_annotation` | GEO series GSE266598: series record, download, `prepare`, annotation |
| {doc}`load_model` | Download the weights, then use a local server or connect to a remote one |
| {doc}`report` | What each part of the `run` report is for, including the text to paste |

{doc}`pbmc8k_annotation` uses the public 10x PBMC 8k count matrix (7,750 cells),
not the Scanpy PBMC 3k set. The matrix contains cells only, so AmbiDose is off.
The saved outputs come from this matrix.

```bash
pip install -e ".[dev,models]"
jupyter lab docs/tutorials/
```

`[models]` installs the tokenizer loader for local GGUF calls. Jupyter is not included; install it separately.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} PBMC 8k
:link: pbmc8k_annotation
:link-type: doc

`prepare`, then the name model and the check rule.
+++
Public PBMC 8k counts
:::

:::{grid-item-card} Local 10x output
:link: read_10x_local
:link-type: doc

One folder per sample, h5 or mtx, then `prepare` and `run`.
+++
Two public PBMC 1k runs
:::

:::{grid-item-card} GEO series
:link: gse266598_annotation
:link-type: doc

From the GSE266598 page to a written title.
+++
Two mouse calvarial 10x samples
:::

:::{grid-item-card} Load a model
:link: load_model
:link-type: doc

Run a local server at `http://127.0.0.1:8080`, or connect to a remote one.
+++
One merged GGUF, or a server that already has it loaded
:::

:::{grid-item-card} Read the report
:link: report
:link-type: doc

The `Queries` block is text to paste into another model.
+++
No extra install
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

pbmc8k_annotation
read_10x_local
gse266598_annotation
load_model
report
```
