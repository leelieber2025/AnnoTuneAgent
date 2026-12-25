# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Cluster queries, report tables, review ranking, and editable annotation code."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import scanpy as sc
from anndata import AnnData

from ..decide import wilcoxon_order
from ..hypotheses import Hypothesis
from ..markers import tissue_text
from ..prepare import format_doublets
from .rules import (
    _detected_programs,
    _lineage_resources,
    _marker_judgment,
    _model_name,
    _ontology_note,
)
from .subcluster import SUBCLUSTER_KEY


def _needs_query(record: dict) -> bool:
    """Every cluster gets an enriched-gene query."""
    return True


def _print_queries(records: list[dict]) -> None:
    rows = [record for record in records if record.get("query")]
    if not rows:
        return
    print("Queries", flush=True)
    for record in rows:
        label = record.get("written_label") or "no label"
        hint = record.get("hint") or record.get("final_reason") or ""
        print(f"cluster {record['cluster']}  {label}  {hint}", flush=True)
        print(record["query"], flush=True)
        print(flush=True)


def _attach_queries(
    adata, cluster_key, records, hypotheses, species, tissue, *, with_judgment: bool = False
) -> None:
    """Pasteable gene features for every cluster."""
    pending = [record for record in records if _needs_query(record)]
    if not pending:
        return
    if adata.obs[cluster_key].nunique() >= 2:
        try:
            wilcoxon_order(adata, cluster_key)
        except ValueError:
            return
    dag = label_map = None
    if species:
        dag, label_map, _known = _lineage_resources(species)
    by_name = {item.name: item for item in hypotheses}
    for record in pending:
        if record.get("final_status") == "removed":
            continue
        text = _record_query(
            adata,
            cluster_key,
            record,
            by_name,
            species,
            tissue,
            dag,
            label_map,
        )
        if text and with_judgment:
            judgment = _marker_judgment(record)
            if judgment:
                lines = text.splitlines()
                lines.insert(1, judgment)
                text = "\n".join(lines)
        if text:
            record["query"] = text


def _record_query(
    adata,
    cluster_key,
    record: dict,
    by_name: dict[str, Hypothesis],
    species,
    tissue,
    dag,
    label_map,
    *,
    cells: int | None = None,
) -> str | None:
    """Enriched-gene paragraph for one cluster. ``cells`` overrides the current count."""
    cluster = str(record["cluster"])
    if cells is None:
        cells = int((adata.obs[cluster_key].astype(str) == cluster).sum())
    programs = [
        name for name, _score in _detected_programs(record.get("ranking"), species, dag, label_map)
    ]
    return _cluster_query(
        adata,
        cluster,
        species=species or "",
        tissue=tissue_text(tissue),
        cells=cells,
        programs=programs,
        by_name=by_name,
    )


def _cluster_query(
    adata,
    cluster: str,
    *,
    species: str,
    tissue: str,
    cells: int,
    programs: list[str],
    by_name: dict[str, Hypothesis],
) -> str | None:
    """Gene list a person can paste into a model and ask for a cell type."""
    result = adata.uns.get("rank_genes_groups")
    if not result or "names" not in result or "pts" not in result:
        return None
    key = str(cluster)
    try:
        names = [str(gene) for gene in result["names"][key]]
        changes = [float(value) for value in result["logfoldchanges"][key]]
        pct_in = result["pts"][key]
        pct_out = result["pts_rest"][key]
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    change_of = dict(zip(names, changes, strict=True))

    def feature(gene: str) -> str | None:
        if gene not in change_of:
            return None
        inside = float(pct_in.loc[gene])
        outside = float(pct_out.loc[gene])
        return f"{gene} (in {inside:.2f}, out {outside:.2f}, logfc {change_of[gene]:.2f})"

    enriched: list[str] = []
    seen: set[str] = set()
    for gene, change in zip(names, changes, strict=True):
        if gene in seen or change <= 0:
            continue
        seen.add(gene)
        text = feature(gene)
        if text:
            enriched.append(text)
        if len(enriched) >= 20:
            break
    present: list[str] = []
    for name in programs:
        item = by_name.get(name)
        if item is None:
            continue
        for gene in (*item.positive, *item.support):
            if gene in seen or gene not in change_of:
                continue
            if float(pct_in.loc[gene]) < 0.5:
                continue
            seen.add(gene)
            text = feature(gene)
            if text:
                present.append(text)
            if len(present) >= 16:
                break
        if len(present) >= 16:
            break
    if not enriched and not present:
        return None
    subject = species or "unknown species"
    if tissue:
        subject = f"{subject}, {tissue}"
    lines = [f"{subject}, {cells} cells. What cell type is this cluster?"]
    if enriched:
        lines.append("Enriched versus other cells: " + "; ".join(enriched) + ".")
    if present:
        lines.append("Also detected: " + "; ".join(present) + ".")
    return "\n".join(lines)


def _unresolved_pair(record: dict[str, Any]) -> list[str]:
    """Two names that still need a person, each with its own positive genes.

    A parent that already split, and a cluster removed as low quality, are
    closed. A second name with ``program_on`` false is not a real alternative.
    """
    if record.get("final_status") == "removed" or record.get("final_reason") in {
        "subcluster_labels",
        "low_quality",
    }:
        return []
    ranking = [row for row in record.get("ranking") or [] if row.get("name")]
    supported = [
        str(row["name"])
        for row in ranking
        if row.get("eligible") is not False and row.get("program_on") is True
    ]
    # One supported program drops names that have no positive genes of their own.
    # When none are supported, keep the previous top names for an open cluster.
    pool = list(dict.fromkeys(supported))
    if not pool:
        pool = [str(row["name"]) for row in ranking if row.get("eligible") is not False]
    names: list[str] = []
    by_name = {str(row.get("name")): row for row in ranking}
    for item in list(record.get("choices") or []):
        candidate = str(item)
        if candidate in names:
            continue
        if pool and candidate not in pool and supported:
            continue
        if by_name.get(candidate, {}).get("eligible") is False:
            continue
        names.append(candidate)
        if len(names) >= 2:
            break
    if len(names) < 2:
        for candidate in pool:
            if candidate in names:
                continue
            names.append(candidate)
            if len(names) >= 2:
                break
    return names[:2]


def _cluster_order(cluster: str) -> tuple:
    """Sort ``16`` before ``16.0`` and ``16.1``, and ``2`` before ``10``."""
    keys: list[tuple[int, int | str]] = []
    for part in str(cluster).split("."):
        try:
            keys.append((0, int(part)))
        except ValueError:
            keys.append((1, part))
    return tuple(keys)


def annotation_code(
    adata: AnnData,
    records: list[dict[str, Any]],
    cluster_key: str,
    label_key: str,
    marker_dict: dict[str, list[str]],
    type_order: list[str],
) -> str:
    """Editable code for labels, type order, UMAP, and checked marker dotplot."""
    group_key = SUBCLUSTER_KEY if SUBCLUSTER_KEY in adata.obs else cluster_key
    units = adata.obs[group_key].astype(str)
    assigned: dict[str, str] = {}
    choices: dict[str, list[str]] = {}
    for unit in units.unique():
        labels = adata.obs.loc[units == unit, label_key]
        unit_names = labels.dropna().astype(str).unique()
        if len(unit_names) == 1:
            assigned[str(unit)] = str(unit_names[0])
    for record in records:
        cluster = str(record["cluster"])
        if cluster in assigned:
            continue
        pair = _unresolved_pair(record)
        if pair:
            choices[cluster] = pair
    order = sorted(assigned, key=_cluster_order)
    mapping = {cluster: assigned[cluster] for cluster in order}
    lines = [
        "import pandas as pd",
        "import scanpy as sc",
        "",
        "# cluster2celltype maps each cluster id to its name.",
        "# fine_order is the UMAP legend and the dotplot row order.",
        "# marker_dict is the dotplot. Gene order inside a list is the column order.",
        "# drop_clusters removes those clusters before the labels and plots.",
        '# Put one id or several, for example ["12"] or ["12", "15"].',
        "drop_clusters = []",
        "if drop_clusters:",
        "    drop_ids = {str(item) for item in drop_clusters}",
        f"    adata = adata[~adata.obs[{group_key!r}].astype(str).isin(drop_ids)].copy()",
        f"    if isinstance(adata.obs[{group_key!r}].dtype, pd.CategoricalDtype):",
        f"        adata.obs[{group_key!r}] = adata.obs[{group_key!r}].cat.remove_unused_categories()",
        "",
        "cluster2celltype = {",
    ]
    for cluster, name in mapping.items():
        lines.append(f"    {cluster!r}: {name!r},")
    lines.append("}")
    if choices:
        lines.extend(["", "# unresolved clusters", "cluster_choices = {"])
        for cluster in sorted(choices, key=_cluster_order):
            lines.append(f"    {cluster!r}: {choices[cluster]!r},")
        lines.append("}")
    lines.extend(
        [
            "",
            "# Change this order to control the UMAP legend and dotplot rows.",
            "fine_order = [",
        ]
    )
    for name in type_order:
        lines.append(f"    {name!r},")
    lines.extend(
        [
            "]",
            "",
            f"assert {group_key!r} in adata.obs, 'run this on the annotated h5ad written by annotune'",
            f"was_blank = adata.obs[{label_key!r}].isna()",
            f"adata.obs['celltype'] = adata.obs[{group_key!r}].astype(str).map(cluster2celltype)",
            "adata.obs.loc[was_blank, 'celltype'] = pd.NA",
            "fine_order = [name for name in fine_order if (adata.obs['celltype'] == name).any()]",
            "adata.obs['celltype'] = pd.Categorical(",
            "    adata.obs['celltype'], categories=fine_order, ordered=True",
            ")",
            "print(adata.obs['celltype'].isna().sum(), 'cells without a label')",
            "print(adata.obs['celltype'].value_counts())",
            "if 'X_umap' in adata.obsm and len(adata):",
            "    sc.pl.umap(adata, color='celltype', frameon=False)",
            "",
            "# Cited dictionary markers. Types flagged no_marker_passed show their best measured genes.",
            "# A shared gene is kept only when that type would otherwise have no marker.",
            "# Edit these lists to customize the figure; marker_validation in the report has the measurements.",
            "marker_dict = {",
        ]
    )
    for name in type_order:
        if name in marker_dict:
            lines.append(f"    {name!r}: {marker_dict[name]!r},")
    lines.append("}")
    if marker_dict:
        lines.extend(
            [
                "# Keep marker columns in the same order as the cell type rows.",
                "ordered_marker_dict = {name: marker_dict[name] for name in fine_order if name in marker_dict}",
                "if ordered_marker_dict and adata.obs['celltype'].notna().any():",
                "    dotplot = sc.pl.dotplot(",
                "        adata[adata.obs['celltype'].notna()].copy(), ordered_marker_dict,",
                "        groupby='celltype', categories_order=fine_order,",
                "        dendrogram=False, use_raw=False, standard_scale='var',",
                "        show=False, return_fig=True,",
                "    )",
                "    dotplot.make_figure()",
                "    dotplot.ax_dict['mainplot_ax'].set_aspect('equal', adjustable='box')",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _cluster_rows(
    adata: AnnData,
    cluster_key: str,
    records: list[dict],
    species: str | None,
    children: list[dict] | None = None,
) -> list[dict[str, object]]:
    """One row per cluster, plus one row per remaining subcluster.

    Sources stay separate. Ontology is an exact map lookup.
    """
    label_map = _lineage_resources(species)[1] if species else None
    rows = []
    for record in records:
        cluster = str(record["cluster"])
        label = record.get("written_label")
        present = int((adata.obs[cluster_key].astype(str) == cluster).sum())
        rows.append(_cluster_row(record, cluster, present, label, species, label_map))
    if children and SUBCLUSTER_KEY in adata.obs.columns:
        groups = adata.obs[SUBCLUSTER_KEY].astype(str)
        for item in children:
            for record in item["records"]:
                cluster = str(record["cluster"])
                label = record.get("written_label")
                present = int((groups == cluster).sum())
                rows.append(_cluster_row(record, cluster, present, label, species, label_map))
    rows.sort(key=lambda row: _cluster_order(str(row["cluster"])))
    return rows


def _cluster_row(record, cluster, present, label, species, label_map) -> dict[str, object]:
    return {
        "cluster": cluster,
        "cells": present or int(record.get("cells_removed") or 0),
        "marker": record.get("cell_type"),
        "name": _model_name(record, "name"),
        "check": _model_name(record, "check"),
        "label": label,
        "hint": record.get("hint"),
        "query": record.get("query"),
        "status": record.get("final_status"),
        "reason": record.get("final_reason"),
        "ontology": _ontology_note(label_map, label, species),
        "model_error": record.get("model_error"),
    }


def _review_rows(clusters: list[dict[str, object]]) -> list[dict[str, object]]:
    """Clusters to read first. The rank is not an accuracy score."""
    ranked = []
    for row in clusters:
        priority = _review_priority(row)
        if priority is None:
            continue
        ranked.append(
            {
                "cluster": row["cluster"],
                "label": row["label"],
                "reason": row["reason"],
                "hint": row["hint"],
                "query": row.get("query"),
                "ontology": row["ontology"],
                "priority": priority,
            }
        )
    ranked.sort(key=lambda row: (row["priority"], _cluster_order(str(row["cluster"]))))
    return ranked


def _review_priority(row: dict[str, object]) -> int | None:
    reason = str(row.get("reason") or "")
    hint = str(row.get("hint") or "")
    if row.get("status") == "removed":
        return None
    if (
        reason
        in {
            "abstain_fallback",
            "weak_agreement",
            "out_of_dictionary",
            "model_agreement",
            "endothelial_not_pericyte",
        }
        or "endothelial cell rather than pericyte" in hint
    ):
        return 1
    if not row.get("label"):
        return 0
    if "evidence_conflict" in reason or hint.startswith("conflict") or "close marker" in hint:
        return 1
    if "model_failure" in reason or "model call failed" in hint:
        return 2
    if "small_cluster" in reason or hint.startswith("fewer than"):
        return 3
    if hint:
        return 4
    return None


def _show_annotation(adata, cluster_key: str, label_key: str, report: dict) -> None:

    shown = [
        {
            "cluster": row["cluster"],
            "cells": row["cells"],
            "marker": row["marker"],
            "name": row["name"],
            "check": row.get("check"),
            "label": row["label"],
            "hint": row["hint"],
            "reason": row["reason"],
        }
        for row in report["clusters"]
    ]
    table = pd.DataFrame(shown)
    try:
        from IPython.display import display

        display(table)
    except Exception:
        print(table.to_string(index=False))
    print(format_doublets(report["doublets"]))
    _print_dropped(report["dropped_hypotheses"])
    _print_review(report["review"])
    print("merged", report["merged"])
    sc.pl.umap(adata, color=label_key, legend_loc="right margin", frameon=False, show=True)


def _print_dropped(dropped: list[dict[str, Any]]) -> None:
    if not dropped:
        return
    print("Dropped hypotheses")
    for item in dropped:
        missing = ", ".join(str(gene) for gene in item["missing"])
        print(f"  {item['name']}: {item['reason']}: {missing}")


def _print_review(review: list[dict[str, Any]]) -> None:
    print("Review")
    if not review:
        print("  none")
        return
    print("  Order is for manual review. It is not an accuracy score.")
    for item in review:
        label = item["label"] or "no label"
        ontology = item.get("ontology") or {}
        suffix = ""
        if ontology.get("cl_id"):
            state = "pending" if ontology.get("pending") else ontology.get("status")
            suffix = f" [{ontology['cl_id']}, {state}]"
        detail = item["hint"] or item["reason"]
        print(f"  {item['cluster']}  {label}{suffix}  {detail}")


def merge_same_labels(adata: AnnData, cluster_key: str, label_key: str) -> list[dict[str, object]]:
    """Give cells that share a written name one cluster id.

    The original ``cluster_key`` stays. The merged id is returned for the
    report and is not written onto ``adata``. A cluster that still holds more
    than one written name is left as it is. Cells with no name keep their own
    id. Hints stay on the original records.
    """
    units = adata.obs[cluster_key].astype(str)
    if SUBCLUSTER_KEY in adata.obs:
        sub = adata.obs[SUBCLUSTER_KEY]
        sub_text = sub.astype(str)
        use_sub = sub.notna() & ~sub_text.isin(["", "nan", "None", "<NA>"])
        units = sub_text.where(use_sub, units)
    text = adata.obs[label_key].astype(str)
    named = (
        adata.obs[label_key].notna().to_numpy() & ~text.isin(["", "nan", "None", "<NA>"]).to_numpy()
    )
    unit = units.to_numpy()
    names = text.to_numpy()
    names_per_unit: dict[str, set[str]] = defaultdict(set)
    for uid, name, ok in zip(unit, names, named, strict=True):
        if ok:
            names_per_unit[str(uid)].add(str(name))
    by_name: dict[str, list[str]] = defaultdict(list)
    for uid, found in names_per_unit.items():
        if len(found) == 1:
            by_name[next(iter(found))].append(uid)
    merged: list[dict[str, object]] = []
    for name, members in by_name.items():
        ordered = sorted(members, key=_unit_key)
        chosen = ordered[0]
        if len(ordered) > 1:
            merged.append({"name": name, "cluster": chosen, "members": ordered})
    return merged


def _unit_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _one_donor(adata, donor: str | None) -> str | None:
    if donor is not None:
        return donor
    if "donor_id" in adata.obs.columns:
        values = adata.obs["donor_id"].astype(str).unique()
        if len(values) == 1:
            return str(values[0])
    return None
