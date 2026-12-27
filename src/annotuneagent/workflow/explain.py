# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Hints that say why a cluster has no title, and checks on the input matrix.

Nothing here writes or removes a title. ``explain_records`` runs after every
naming rule, because an earlier hint would change which clusters count as clear.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from anndata import AnnData

from ..evidence import resolve_gene_aliases
from ..hypotheses import Hypothesis
from .rules import _HINTS, MIN_AUTOLABEL_CELLS, _lineage_resources, _same_lineage

logger = logging.getLogger(__name__)

# Reasons whose own hint already says what to look at.
_EXPLAINED = {"cytotoxic_mixture", "mixed_programs", "near_clear_cluster", "low_quality"}
# Below this share of measured dictionary genes, a blank title often means the
# matrix lacks the gene, not that the cluster lacks the program.
MIN_COVERAGE = 0.5
_ENSEMBL = re.compile(r"^ENS[A-Z]{0,4}G\d{6,}")
_SYMBOL_COLUMNS = ("gene_symbols", "gene_symbol", "feature_name", "gene_name", "symbol")


def explain_records(
    records: list[dict[str, Any]],
    sizes: dict[str, int],
    hypotheses: list[Hypothesis],
    present: set[str],
    *,
    species: str | None,
    min_margin: float,
    split: set[str] | None = None,
    n_dropped: int = 0,
) -> None:
    """Fill ``hint`` on records whose title is blank, and flag tiny titled ones.

    ``split`` holds parents whose cells are named by their subclusters.
    ``n_dropped`` is how many dictionary types had no marker in the matrix.
    """
    by_name = {item.name: item for item in hypotheses}
    for record in records:
        cluster = str(record["cluster"])
        if record.get("final_status") == "removed" or cluster in (split or ()):
            continue
        cells = sizes.get(cluster, 0)
        if record.get("written_label"):
            note = _HINTS["small_cluster"]
            if 0 < cells < MIN_AUTOLABEL_CELLS and note not in str(record.get("hint") or ""):
                _append(record, note)
            continue
        if record.get("final_reason") in _EXPLAINED:
            continue
        notes = [
            _model_note(record),
            _marker_note(record, min_margin, n_dropped),
            _mixture_note(record, species),
            _unmeasured_note(record, by_name, present),
            _HINTS["small_cluster"] if 0 < cells < MIN_AUTOLABEL_CELLS else None,
        ]
        for part in notes:
            if part:
                _append(record, part)


def _append(record: dict, note: str) -> None:
    current = record.get("hint")
    if not current:
        record["hint"] = note
    elif note not in str(current):
        record["hint"] = f"{current}; {note}"


def _round(record: dict, step: str) -> dict:
    return next((item for item in record.get("rounds") or [] if item.get("step") == step), {})


def _model_note(record: dict) -> str | None:
    """What the name model answered and why that name was not written."""
    answer = _round(record, "name")
    if not answer:
        return None
    if answer.get("status") == "failed":
        return f"{_HINTS['model_failure']}: {short_error(answer.get('error'))}"
    if answer.get("dropped"):
        return (
            f"model proposed {answer['dropped']}, "
            f"margin {float(answer['margin']):.2f} below {float(answer['threshold']):g}"
        )
    names = answer.get("names") or []
    if not names:
        return "model abstained"
    check = _round(record, "check")
    against = check.get("negative_genes") or []
    if against:
        return f"model proposed {names[0]}, blocked by {', '.join(against[:4])}"
    absent = check.get("absent_genes") or []
    if absent:
        return f"model proposed {names[0]}, absent markers {', '.join(absent[:4])}"
    if not check.get("proposal_support"):
        return f"model proposed {names[0]}, no marker supports it"
    return f"model proposed {names[0]}, not kept by the check rule"


def _leading(record: dict) -> list[dict]:
    return [
        row
        for row in record.get("ranking") or []
        if row.get("eligible") is not False and row.get("name") and float(row.get("score") or 0) > 0
    ]


def _marker_note(record: dict, min_margin: float, n_dropped: int = 0) -> str:
    """The two best marker scores, so the reader can judge the gap."""
    rows = _leading(record)
    if not rows:
        text = "no dictionary type has an enriched marker"
        if n_dropped:
            text += f" ({n_dropped} types have no marker in the matrix)"
        return text
    text = f"marker score: {rows[0]['name']} {float(rows[0]['score']):.2f}"
    if len(rows) > 1:
        gap = float(rows[0]["score"]) - float(rows[1]["score"])
        text += f", then {rows[1]['name']} {float(rows[1]['score']):.2f}"
        if gap < min_margin:
            text += " (close)"
    against = [
        str(gene.get("gene"))
        for gene in (record.get("evidence") or {}).get("negative") or []
        if gene.get("expressed")
    ]
    if against:
        text += f"; negative markers of {rows[0]['name']} enriched: {', '.join(against[:4])}"
    return text


def _mixture_note(record: dict, species: str | None) -> str | None:
    """Two lineages, each with its own enriched genes in part of the cluster."""
    rows = [row for row in _leading(record) if len(row.get("lead_genes") or []) >= 2]
    if not rows:
        return None
    first = rows[0]
    genes = set(first["lead_genes"])
    # A program in three quarters of the cells or more is the cluster's own.
    if float(first.get("presence") or 0) >= 0.75:
        return None
    dag = label_map = None
    if species:
        dag, label_map, _names = _lineage_resources()
    for row in rows[1:]:
        if genes & set(row["lead_genes"]) or float(row.get("presence") or 0) < 0.25:
            continue
        if _same_lineage(str(first["name"]), str(row["name"]), species, dag, label_map):
            continue
        return (
            f"possible mixture: {first['name']} genes in {_share(first)} of the cells, "
            f"{row['name']} genes in {_share(row)}"
        )
    return None


def _share(row: dict) -> str:
    return f"{100 * float(row.get('presence') or 0):.0f}%"


def _unmeasured_note(record: dict, by_name: dict[str, Hypothesis], present: set[str]) -> str | None:
    """Positive genes of the leading type that the matrix does not have."""
    rows = _leading(record)
    item = by_name.get(str(rows[0]["name"])) if rows else None
    if item is None:
        return None
    measured = resolve_gene_aliases(list(item.positive), present)
    missing = [gene for gene in item.positive if gene not in measured]
    if not missing:
        return None
    return (
        f"{len(missing)} of {len(item.positive)} {item.name} markers are not in the matrix: "
        f"{', '.join(missing[:6])}"
    )


def short_error(error: object, limit: int = 160) -> str:
    """First line of an error, short enough for a heading."""
    lines = [line.strip() for line in str(error or "").splitlines() if line.strip()]
    text = lines[0] if lines else "unknown error"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def no_marker_message(adata: AnnData, species: str | None) -> str:
    """Why no dictionary gene is in ``var_names``."""
    message = "no hypothesis has its positive markers in var_names"
    names = [str(name) for name in adata.var_names[:2000]]
    if not names:
        return message
    shown = ", ".join(names[:3])
    if sum(bool(_ENSEMBL.match(name)) for name in names) * 2 > len(names):
        column = next((key for key in _SYMBOL_COLUMNS if key in adata.var.columns), None)
        if column:
            fix = f"adata.var_names = adata.var[{column!r}].astype(str); adata.var_names_make_unique()"
        else:
            fix = "replace them with gene symbols first"
        return f"{message}. They are Ensembl ids ({shown}), and markers are gene symbols: {fix}"
    other = {"human": "mouse", "mouse": "human"}.get(str(species))
    if other and _looks_like(names, other) and not _looks_like(names, str(species)):
        return (
            f"{message}. The symbols look like {other} genes ({shown}), but species is {species!r}"
        )
    return f"{message}. The first names are {shown}"


def _looks_like(names: list[str], species: str) -> bool:
    """Human symbols are upper case. Mouse symbols start with one capital."""
    words = [name for name in names if len(name) >= 3 and name[:3].isalpha()]
    if not words:
        return False
    if species == "human":
        hits = sum(name[:3].isupper() for name in words)
    else:
        hits = sum(name[0].isupper() and name[1:3].islower() for name in words)
    return hits * 2 > len(words)


def warn_low_coverage(
    adata: AnnData, hypotheses: list[Hypothesis], *, targeted_panel: bool
) -> float:
    """Share of dictionary positive genes in the matrix. Warns when it is low."""
    genes = list(dict.fromkeys(gene for item in hypotheses for gene in item.positive))
    if not genes:
        return 1.0
    share = len(resolve_gene_aliases(genes, set(map(str, adata.var_names)))) / len(genes)
    if share >= MIN_COVERAGE or targeted_panel:
        return share
    raw = getattr(adata, "raw", None)
    if raw is not None and raw.n_vars > adata.n_vars:
        fix = (
            f"adata.raw has {raw.n_vars} genes: if it is log1p-normalized, "
            "run on adata.raw.to_adata()"
        )
    else:
        fix = (
            "if X holds only highly variable genes, use the full log1p matrix; "
            "for a targeted gene panel, pass targeted_panel=True"
        )
    logger.warning(
        "only %.0f%% of the dictionary's positive markers are in var_names (%d genes). "
        "Types whose markers are missing score low or stay blank; %s",
        100 * share,
        adata.n_vars,
        fix,
    )
    return share
