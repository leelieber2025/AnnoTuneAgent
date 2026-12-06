# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Literature backed marker panels checked against the current expression matrix."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from .evidence import (
    evidence_from_stats,
    logfc_pseudocount,
    marker_statistics,
    resolve_gene_aliases,
)
from .markers import _page_list, load_entries

MIN_PCT_IN = 0.25
MIN_LOGFC = 0.5
MAX_PVALUE = 0.05
MAX_MARKERS_PER_TYPE = 4


def select_marker_panels(
    adata: AnnData,
    label_key: str,
    species: str | None,
    tissue: str | Sequence[str] | None,
) -> tuple[dict[str, list[str]], dict[str, list[dict[str, object]]], dict[str, str]]:
    """Keep cited positive and support markers that are expressed and enriched.

    Panels contain actual matrix column names. Validation rows retain the
    canonical ``gene`` and identify its resolved ``measured_gene``.

    A type with no passing marker is still drawn with its best-measured cited
    genes; its status stays ``no_marker_passed_expression_check``.

    The specificity contrast uses the strongest *other labeled type* so panels
    form diagonal blocks in a dotplot. The p-value tests the type against all
    other cells, including cells without a written label.
    """
    labels = adata.obs[label_key]
    names = list(dict.fromkeys(labels.dropna().astype(str)))
    panels: dict[str, list[str]] = {}
    checks: dict[str, list[dict[str, object]]] = {}
    status: dict[str, str] = {}
    pages = set(_page_list(tissue) or ())
    entries = {
        entry.cell_type: entry
        for entry in load_entries()
        if species == entry.species
        and (entry.scope == "any" or entry.scope in pages)
        and "lit=PMID:" in entry.evidence
    }
    observed = set(map(str, adata.var_names))
    # StringDtype NA stays NA through astype(str); a later equality is not a mask.
    label_text = labels.astype("string").fillna("").to_numpy()
    position = {name: i for i, name in enumerate(names)}
    type_codes = np.array([position.get(x, -1) for x in label_text])
    type_sizes = np.bincount(type_codes[type_codes >= 0], minlength=len(names))

    # Pre-resolve masks and measured genes across all testable types for a single batched pass.
    testable_names: list[str] = []
    testable_masks: list[np.ndarray] = []
    alias_maps: dict[str, dict[str, str]] = {}
    all_measured_genes: list[str] = []
    seen_measured: set[str] = set()

    for name in names:
        entry = entries.get(name)
        if entry is None:
            checks[name] = []
            status[name] = "no_literature_backed_dictionary_row"
            continue
        mask = label_text == name
        if mask.all():
            checks[name] = []
            status[name] = "no_other_cells_for_expression_test"
            continue
        cited = (*entry.positive, *entry.support)
        amap = resolve_gene_aliases(list(cited), observed)
        alias_maps[name] = amap
        testable_names.append(name)
        testable_masks.append(mask)
        for m_gene in amap.values():
            if m_gene not in seen_measured:
                seen_measured.add(m_gene)
                all_measured_genes.append(m_gene)

    batched_stats = (
        marker_statistics(adata, testable_masks, all_measured_genes)
        if testable_masks and all_measured_genes
        else [{} for _ in testable_masks]
    )
    stats_by_type = dict(zip(testable_names, batched_stats, strict=True))

    # Compute per-labeled-type linear means once for all measured cited genes.
    type_means_by_gene: dict[str, np.ndarray] = {}
    if all_measured_genes and len(names) > 0:
        kept = type_codes >= 0
        kept_codes = type_codes[kept]
        sub_mat = adata[:, all_measured_genes].X
        dense_sub = (
            np.asarray(sub_mat.toarray(), dtype=np.float64)
            if sparse.issparse(sub_mat)
            else np.asarray(sub_mat, dtype=np.float64)
        )
        if dense_sub.ndim == 1:
            dense_sub = dense_sub.reshape(-1, 1)
        linear_sub = np.expm1(dense_sub[kept])
        denom = np.maximum(type_sizes, 1)
        for col_idx, m_gene in enumerate(all_measured_genes):
            sums = np.bincount(kept_codes, weights=linear_sub[:, col_idx], minlength=len(names))
            type_means_by_gene[m_gene] = sums / denom

    pseudo = logfc_pseudocount(adata)
    for name in testable_names:
        entry = entries[name]
        rows: list[dict[str, object]] = []
        pmids = re.findall(r"PMID:\d+", entry.evidence)
        cited = (*entry.positive, *entry.support)
        alias_map = alias_maps[name]
        n_tests = len(alias_map)
        cluster_stats = stats_by_type[name]
        for gene in cited:
            if gene not in alias_map:
                rows.append(
                    {
                        "gene": gene,
                        "literature": entry.evidence,
                        "pmids": pmids,
                        "selected": False,
                        "reason": "not_measured",
                    }
                )
                continue
            measured_gene = alias_map[gene]
            evidence = evidence_from_stats(measured_gene, "positive", cluster_stats[measured_gene])
            means = type_means_by_gene[measured_gene]
            competitor_means = [float(m) for i, m in enumerate(means) if names[i] != name]
            strongest_other = max(competitor_means, default=evidence.mean_out)
            specificity_logfc = float(
                np.log2((evidence.mean_in + pseudo) / (strongest_other + pseudo))
            )
            adjusted_pvalue = (
                min(1.0, evidence.pvalue * n_tests) if evidence.pvalue is not None else None
            )
            reasons = []
            if evidence.pct_in < MIN_PCT_IN:
                reasons.append("low_detection")
            if evidence.logfc < MIN_LOGFC:
                reasons.append("not_enriched_vs_all_cells")
            if specificity_logfc < MIN_LOGFC:
                reasons.append("not_specific_vs_other_labels")
            if adjusted_pvalue is None or adjusted_pvalue > MAX_PVALUE:
                reasons.append("not_significant")
            rows.append(
                {
                    "gene": gene,
                    "literature": entry.evidence,
                    "pmids": pmids,
                    "measured_gene": measured_gene,
                    "pct_in": evidence.pct_in,
                    "mean_in": evidence.mean_in,
                    "mean_out": evidence.mean_out,
                    "logfc": evidence.logfc,
                    "strongest_other_mean": strongest_other,
                    "specificity_logfc": specificity_logfc,
                    "pvalue": evidence.pvalue,
                    "adjusted_pvalue": adjusted_pvalue,
                    "selected": False,
                    "reason": "+".join(reasons) if reasons else None,
                }
            )
        eligible = [row for row in rows if row["reason"] is None]
        eligible.sort(
            key=lambda row: (
                -float(row["specificity_logfc"]),  # type: ignore[arg-type]
                -float(row["pct_in"]),  # type: ignore[arg-type]
                str(row["gene"]),
            )
        )
        chosen = eligible[:MAX_MARKERS_PER_TYPE]
        for row in chosen:
            row["selected"] = True
        if chosen:
            panels[name] = [str(row["measured_gene"]) for row in chosen]
            status[name] = "selected"
        else:
            status[name] = "no_marker_passed_expression_check"
            # The type is still drawn, with its best cited genes, so the figure
            # shows what was checked. These rows stay selected=False.
            measured = [row for row in rows if "specificity_logfc" in row]
            measured.sort(
                key=lambda row: (
                    -float(row["specificity_logfc"]),  # type: ignore[arg-type]
                    -float(row["pct_in"]),  # type: ignore[arg-type]
                    str(row["gene"]),
                )
            )
            if measured:
                panels[name] = [
                    str(row["measured_gene"]) for row in measured[:MAX_MARKERS_PER_TYPE]
                ]
        checks[name] = rows
    return panels, checks, status


def plot_marker_panels(
    adata: AnnData,
    label_key: str,
    panels: dict[str, list[str]],
    order: list[str],
    path: Path | str | None = None,
) -> str | None:
    """Plot cited, data checked markers with matching type and marker order."""
    if not panels:
        return None
    part = adata[adata.obs[label_key].notna()].copy()
    ordered_panels = {name: panels[name] for name in order if name in panels}
    plot = sc.pl.dotplot(
        part,
        ordered_panels,
        groupby=label_key,
        categories_order=order,
        dendrogram=False,
        use_raw=False,
        standard_scale="var",
        show=False,
        return_fig=True,
    )
    _square_dot_cells(plot)
    if path is None:
        import matplotlib.pyplot as plt

        plt.show()
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        plot.fig.savefig(str(target), bbox_inches="tight")
    finally:
        import matplotlib.pyplot as plt

        plt.close(plot.fig)
    return str(target)


def _square_dot_cells(plot) -> None:
    """Keep each gene-by-type cell square so the saved figure is not stretched."""
    plot.make_figure()
    ax = plot.ax_dict.get("mainplot_ax")
    if ax is not None:
        ax.set_aspect("equal", adjustable="box")
