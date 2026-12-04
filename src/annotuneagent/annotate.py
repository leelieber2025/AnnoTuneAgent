# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Fixed cluster annotation loop."""

from __future__ import annotations

from collections.abc import Collection

from anndata import AnnData

from .arbitrate import (
    DEFAULT_MIN_MARGIN,
    TARGETED_PANEL_MAX_GENES,
    TARGETED_PANEL_MIN_GENES,
    arbitrate,
    score_hypothesis,
)
from .evidence import (
    GeneEvidence,
    cluster_ids,
    cluster_mask,
    evidence_from_stats,
    marker_statistics,
    resolve_gene_aliases,
    undeclared_groups,
    validate_expression,
)
from .hypotheses import Hypothesis


def _absent_gene(name: str) -> GeneEvidence:
    return GeneEvidence(name, "positive", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False)


def annotate(
    adata: AnnData,
    cluster_key: str,
    hypotheses: list[Hypothesis],
    *,
    min_margin: float = DEFAULT_MIN_MARGIN,
    clusters: Collection[str] | None = None,
) -> list[dict[str, object]]:
    """Score each cluster against ``hypotheses`` and return one record per cluster.

    ``clusters`` limits the records to those cluster ids. Each cluster is still
    compared with every other cell, so its record is the same either way.

    Expression is read from ``adata.X``. A positive gene absent from
    ``var_names`` scores 0 and stays in the panel mean. A negative gene
    absent from ``var_names`` is not a penalty. Declared markers that are
    present are scored together across clusters, using every CPU.
    Mann-Whitney p-values are reported and do not change the score.
    """
    if adata.n_obs == 0:
        raise ValueError("AnnData has no cells")
    if not hypotheses:
        raise ValueError("at least one hypothesis is required")
    validate_expression(adata)
    ids = cluster_ids(adata, cluster_key)
    if clusters is not None:
        wanted = {str(item) for item in clusters}
        ids = [item for item in ids if item in wanted]
    masks = [cluster_mask(adata, cluster_key, cluster) for cluster in ids]
    present = set(map(str, adata.var_names))
    declared_genes = list(
        dict.fromkeys(
            gene
            for hypothesis in hypotheses
            for gene in (
                *hypothesis.positive,
                *hypothesis.negative,
                *hypothesis.support,
                *hypothesis.requires_any,
            )
        )
    )
    alias_map = resolve_gene_aliases(declared_genes, present)
    measured_genes = list(dict.fromkeys(alias_map.values()))
    raw_measured = marker_statistics(adata, masks, measured_genes)
    measured = [
        {canon: row[actual] for canon, actual in alias_map.items() if actual in row}
        for row in raw_measured
    ]
    declared = set(measured_genes)
    extras = undeclared_groups(adata, masks, declared)
    records: list[dict[str, object]] = []
    for cluster, cluster_stats, extra in zip(ids, measured, extras, strict=True):
        scored = []
        for hypothesis in hypotheses:
            positive = [
                evidence_from_stats(gene, "positive", cluster_stats[gene])
                if gene in cluster_stats
                else _absent_gene(gene)
                for gene in hypothesis.positive
            ]
            negative = [
                evidence_from_stats(gene, "negative", cluster_stats[gene])
                for gene in hypothesis.negative
                if gene in cluster_stats
            ]
            support = [
                evidence_from_stats(gene, "positive", cluster_stats[gene])
                for gene in hypothesis.support
                if gene in cluster_stats
            ]
            required = None
            if hypothesis.requires_any:
                required = [
                    evidence_from_stats(gene, "positive", cluster_stats[gene])
                    for gene in hypothesis.requires_any
                    if gene in cluster_stats
                ]
            is_targeted = TARGETED_PANEL_MIN_GENES <= adata.n_vars < TARGETED_PANEL_MAX_GENES
            scored.append(
                score_hypothesis(
                    hypothesis,
                    positive,
                    negative,
                    support,
                    required,
                    targeted_panel=is_targeted,
                )
            )
        records.append(
            arbitrate(
                cluster,
                scored,
                min_margin=min_margin,
                de_not_in_markers=extra,
            )
        )
    return records
