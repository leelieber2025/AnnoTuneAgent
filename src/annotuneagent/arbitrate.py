# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Turn gene evidence into one cluster record. This is not a model tool."""

from __future__ import annotations

from dataclasses import dataclass

from .evidence import NEGATIVE_PRESENT_PCT, GeneEvidence, negative_penalty, positive_contribution
from .hypotheses import Hypothesis

# Score gap below this refuses a hard label.
DEFAULT_MIN_MARGIN = 0.15
# Matrices with 100..5000 genes are treated as targeted panels (e.g. Xenium/CosMx/MERSCOPE)
# where unmeasured positive markers should not halve a cell type's score.
TARGETED_PANEL_MIN_GENES = 100
TARGETED_PANEL_MAX_GENES = 5000
# One opposing gene weighs a quarter of one positive gene. Negatives are a reference.
# A fired negative still refuses a hard marker label; this weight only changes rank.
NEGATIVE_REFERENCE_WEIGHT = 0.25
# One very large fold change does not outrank a broader panel. The cap was the
# best marker ranking on the high-error train files.
LOGFC_CAP = 3.0
# A positive panel is on when at least half of its genes are detected in the cluster.
_PROGRAM_PCT = 0.5
# A program is specific when those genes are also scarce outside the cluster.
# Detection alone is not enough: CD3 is common in blood, so a blood NK cluster
# can carry CD3 without being a T-cell cluster.
_SPECIFIC_PCT_OUT = 0.25
_SPECIFIC_LOGFC = 1.0


@dataclass(frozen=True)
class ScoredHypothesis:
    hypothesis: Hypothesis
    positive: tuple[GeneEvidence, ...]
    negative: tuple[GeneEvidence, ...]
    score: float
    penalty: float
    eligible: bool = True

    def as_evidence(self) -> dict[str, object]:
        return {
            "positive": [gene.as_dict() for gene in self.positive],
            "negative": [gene.as_dict() for gene in self.negative],
        }


def score_hypothesis(
    hypothesis: Hypothesis,
    positive: list[GeneEvidence],
    negative: list[GeneEvidence],
    support: list[GeneEvidence] | None = None,
    required: list[GeneEvidence] | None = None,
    *,
    negative_weight: float | None = None,
    targeted_panel: bool = False,
) -> ScoredHypothesis:
    # Every positive gene stays in the mean, including one absent from the
    # matrix. A gene detected in fewer than 25% of the cells contributes 0.
    # Fold change is capped so one gene cannot stand for the panel.
    # In targeted-panel mode (e.g. spatial 300-1000 gene panels), normalize by
    # the measured positive markers (floored at 2) so unmeasured genes do not
    # artificially cap a valid panel.
    parts = [_capped_positive(gene) for gene in positive]
    if targeted_panel and parts:
        measured = sum(1 for gene in positive if gene.expressed)
        denom = max(2, measured) if measured > 0 else len(parts)
    else:
        denom = len(parts)
    score = float(sum(parts) / denom) if denom else 0.0
    score += float(sum(_capped_positive(gene) for gene in support or []))
    fired = [
        min(value, LOGFC_CAP)
        for value in (negative_penalty(gene) for gene in negative)
        if value > 0
    ]
    # Positives are the score. A fired negative subtracts ``negative_weight``
    # of one positive gene's share. The default weight is one quarter.
    weight = NEGATIVE_REFERENCE_WEIGHT if negative_weight is None else negative_weight
    penalty = weight * float(sum(fired) / denom) if fired and denom else float(sum(fired))
    # None means this name has no required gene. An empty list means the
    # required genes were absent from the matrix, so the name cannot win.
    eligible = (
        True if required is None else any(gene.pct_in >= NEGATIVE_PRESENT_PCT for gene in required)
    )
    return ScoredHypothesis(
        hypothesis=hypothesis,
        positive=tuple(positive),
        negative=tuple(negative),
        score=score - penalty,
        penalty=penalty,
        eligible=eligible,
    )


def _capped_positive(gene: GeneEvidence) -> float:
    if gene.pct_in < NEGATIVE_PRESENT_PCT or gene.logfc <= 0:
        return 0.0
    return min(gene.logfc, LOGFC_CAP)


def counted_positive(gene: GeneEvidence) -> bool:
    """A positive gene that adds to the score: enriched and detected in 25% of the cluster."""
    return gene.pct_in >= NEGATIVE_PRESENT_PCT and positive_contribution(gene) > 0


def program_detected(genes: tuple[GeneEvidence, ...] | list[GeneEvidence]) -> bool:
    """True when two positive genes, and at least half the panel, are detected.

    One detected gene is not a second program. A two-gene panel therefore needs
    both genes, including when the other gene is ambient.
    """
    return _panel_count(genes, specific=False)


def program_specific(genes: tuple[GeneEvidence, ...] | list[GeneEvidence]) -> bool:
    """True when the same panel is enriched against the other cells.

    Each counted gene is detected in at least half the cluster, in under 25%
    of other cells, and at least twofold higher. A gene that is common outside
    the cluster does not count.
    """
    return _panel_count(genes, specific=True)


def panel_presence(genes: tuple[GeneEvidence, ...] | list[GeneEvidence]) -> float:
    """Mean fraction of cluster cells that express the positive markers.

    A gene absent from the matrix is stored with ``pct_in`` 0 and stays in
    the mean. This is not enrichment, and it does not choose the name.
    """
    if not genes:
        return 0.0
    return sum(float(gene.pct_in) for gene in genes) / len(genes)


def _panel_count(genes: tuple[GeneEvidence, ...] | list[GeneEvidence], *, specific: bool) -> bool:
    if len(genes) < 2:
        return False
    counted = 0
    for gene in genes:
        if gene.pct_in < _PROGRAM_PCT:
            continue
        if specific and (gene.pct_out >= _SPECIFIC_PCT_OUT or gene.logfc < _SPECIFIC_LOGFC):
            continue
        counted += 1
    return counted >= 2 and counted * 2 >= len(genes)


def arbitrate(
    cluster: str,
    scored: list[ScoredHypothesis],
    *,
    min_margin: float = DEFAULT_MIN_MARGIN,
    de_not_in_markers: list[str] | None = None,
) -> dict[str, object]:
    if len(scored) < 1:
        raise ValueError("no hypotheses to arbitrate")
    ranked = sorted(scored, key=lambda item: (-item.score, item.hypothesis.name))
    eligible = [item for item in ranked if item.eligible]
    # A name that failed its required genes stays visible, after the names that can win.
    ordered = [*eligible, *[item for item in ranked if not item.eligible]]
    top = eligible[0] if eligible else None
    runner = eligible[1] if len(eligible) > 1 else None
    margin = 0.0 if top is None else top.score if runner is None else top.score - runner.score
    status = "label"
    blocked = top is None or top.penalty > 0
    # The same rule as the score: a positive gene below 25% detection contributes 0,
    # so it cannot be the positive enrichment a label needs.
    if top is not None:
        blocked = blocked or not any(counted_positive(gene) for gene in top.positive)
    if blocked or top is None:
        status = "uncertain"
    elif runner is not None and margin < min_margin:
        status = "uncertain"
    cell_type = None if top is None or status != "label" else top.hypothesis.name
    reasoning = _reasoning(top if top is not None else ranked[0], status)
    return {
        "cluster": str(cluster),
        "status": status,
        "cell_type": cell_type,
        "margin": margin,
        "score": 0.0 if top is None else top.score,
        "runner_up": None if runner is None else runner.hypothesis.name,
        "reasoning": reasoning,
        "evidence": {
            **(ranked[0] if top is None else top).as_evidence(),
            "de_not_in_markers": list(de_not_in_markers or []),
        },
        "ranking": [
            {
                "name": item.hypothesis.name,
                "score": item.score,
                "program_on": program_detected(item.positive),
                "program_specific": program_specific(item.positive),
                "presence": panel_presence(item.positive),
                "n_positive": len(item.positive),
                "eligible": item.eligible,
                "lead_genes": [
                    gene.gene for gene in item.positive if gene.pct_in >= 0.25 and gene.logfc >= 1.0
                ],
            }
            for item in ordered
        ],
        "hypotheses_tested": [item.hypothesis.name for item in ranked],
        "used_tools": ["score_positive_markers", "score_negative_markers", "run_de"],
    }


def _reasoning(top: ScoredHypothesis, status: str) -> str:
    up = [gene.gene for gene in top.positive if counted_positive(gene)]
    against = [gene.gene for gene in top.negative if negative_penalty(gene) > 0]
    parts: list[str] = []
    if up:
        parts.append(f"{', '.join(up)} enriched in the cluster")
    if against:
        parts.append(f"{', '.join(against)} enriched despite being negative markers")
    if not parts:
        parts.append("no positive enrichment")
    sentence = "; ".join(parts) + "."
    if status == "uncertain":
        return sentence + " No hard label."
    return sentence
