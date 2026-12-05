# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Dictionary filtering, subclustering, and lineage-disagreement splitting."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from ..annotate import annotate
from ..evidence import cluster_mask
from ..hypotheses import Hypothesis
from ..markers import hypotheses_from_names, marker_names
from .rules import (
    _also_clean,
    _check_agreed,
    _checked_name,
    _proposal_name,
    _same_lineage,
    _split_against,
    cytotoxic_mixture,
)


def _wf():
    return sys.modules["annotuneagent.workflow"]


SUBCLUSTER_KEY = "annotune_sub"


SUBCLUSTER_RESOLUTIONS = (0.6, 1.0, 1.4)


_COARSE_SUBCLUSTER = 500


def dictionary_hypotheses(
    species: str,
    tissue: str | list[str] | tuple[str, ...] | None = None,
    user: list[Hypothesis] | None = None,
) -> list[Hypothesis]:
    """Core and tissue dictionary, with user rows replacing the same name."""
    names = marker_names(species, tissue)
    merged = {item.name: item for item in hypotheses_from_names(names, species, tissue)}
    for item in user or []:
        merged[item.name] = item
    return list(merged.values())


def _in_matrix(
    hypotheses: list[Hypothesis], var_names: set[str]
) -> tuple[list[Hypothesis], list[dict[str, object]]]:
    """Keep a type when at least one positive marker is measured.

    A support gene absent from the matrix is omitted. A negative gene absent
    from the matrix stays on the hypothesis and is not scored. A positive gene absent from the
    matrix stays in the panel and scores 0. One missing positive gene does
    not drop the type. A type whose positive markers are all absent is
    dropped, and that row names those genes.
    """
    kept: list[Hypothesis] = []
    dropped: list[dict[str, object]] = []
    all_genes = list(
        dict.fromkeys(
            gene
            for item in hypotheses
            for gene in (*item.positive, *item.support, *item.requires_any)
        )
    )
    from ..evidence import resolve_gene_aliases

    alias_map = resolve_gene_aliases(all_genes, var_names)
    for item in hypotheses:
        positives = tuple(gene for gene in item.positive if gene in alias_map)
        if not positives:
            dropped.append(
                {
                    "name": item.name,
                    "reason": "missing positive markers",
                    "missing": list(item.positive),
                }
            )
            continue
        # Absent positives stay on the hypothesis and score 0, so a short
        # measured subset cannot use the mean of only the genes that exist.
        # Absent negatives also stay so panel definitions match the dictionary.
        support = tuple(gene for gene in item.support if gene in alias_map)
        if support == item.support:
            kept.append(item)
        else:
            kept.append(
                Hypothesis(
                    item.name,
                    item.positive,
                    item.negative,
                    support,
                    requires_any=item.requires_any,
                )
            )
    return kept, dropped


def _variable_genes(part: AnnData) -> int:
    matrix = part.X
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        second = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel()
        variance = second - mean**2
    else:
        variance = np.asarray(matrix).var(axis=0)
    return int(np.count_nonzero(variance > 1e-8))


SILHOUETTE_SAMPLE = 2000


def _subcluster_resolutions(n_obs: int) -> tuple[float, ...]:
    """Resolutions to try. A small cluster is not searched from 0.6.

    On 141 cells, 0.6 makes four groups and 0.2 makes two. The two-group
    split has the higher silhouette. Below 200 cells the grid is 0.1 and
    0.2. From 200 to 499 it is 0.2 and 0.4. Larger clusters use 0.6, 1.0,
    and 1.4. Silhouette still chooses among the grid.
    """
    if n_obs < 200:
        return (0.1, 0.2)
    if n_obs < _COARSE_SUBCLUSTER:
        return (0.2, 0.4)
    return SUBCLUSTER_RESOLUTIONS


def _subcluster(part: AnnData, *, max_clusters: int | None = None) -> bool:
    if _variable_genes(part) < 2:
        return False
    n_comps = min(10, part.n_obs - 1, part.n_vars - 1)
    if n_comps < 2:
        return False
    solver = "arpack" if sparse.issparse(part.X) else "full"
    sc.pp.pca(part, n_comps=n_comps, svd_solver=solver, random_state=0)
    sc.pp.neighbors(part, n_pcs=n_comps)
    from sklearn.metrics import silhouette_score

    resolutions = _subcluster_resolutions(part.n_obs)
    if max_clusters == 2:
        # Two candidate names get two groups. Try coarser resolutions first.
        resolutions = tuple(dict.fromkeys((0.05, 0.1, *resolutions)))
    best_labels = None
    best_score = -1.0
    for resolution in resolutions:
        sc.tl.leiden(
            part,
            resolution=resolution,
            key_added="annotune_sub_try",
            flavor="igraph",
            n_iterations=2,
            random_state=0,
        )
        labels = part.obs["annotune_sub_try"].astype(str)
        n_groups = int(labels.nunique())
        if n_groups < 2 or n_groups >= part.n_obs:
            continue
        if max_clusters is not None and n_groups > max_clusters:
            continue
        if part.n_obs > SILHOUETTE_SAMPLE:
            groups = labels.groupby(labels).indices
            if len(groups) >= SILHOUETTE_SAMPLE:
                continue
            rng = np.random.default_rng(0)
            chosen = np.array([rng.choice(indices) for indices in groups.values()])
            remaining = np.setdiff1d(np.arange(part.n_obs), chosen, assume_unique=True)
            extra = rng.choice(remaining, SILHOUETTE_SAMPLE - len(chosen), replace=False)
            sample = np.concatenate((chosen, extra))
            score = float(silhouette_score(part.obsm["X_pca"][sample], labels.iloc[sample]))
        else:
            score = float(silhouette_score(part.obsm["X_pca"], labels))
        if score > best_score:
            best_score = score
            best_labels = labels.to_numpy()
    if best_labels is None:
        return False
    part.obs[SUBCLUSTER_KEY] = best_labels
    return True


def _endothelial_pericyte_calls(name: str | None, ml: str | None) -> bool:
    return {name, ml} == {"endothelial cell", "pericyte"}


_MURAL_NAMES = frozenset({"pericyte", "smooth muscle cell"})


_MURAL_HINT = "pericyte or smooth muscle cell"


_SPLIT_SCORE_KEY = "_annotune_split_score"


def _withhold_shared_mural(row: dict) -> bool:
    """Leave a child unnamed when pericyte and smooth muscle are both specific.

    The two panels share genes. A higher score is not a reason to write one
    of them. A child whose title is a different type is left as it is.
    """
    ranking = list(row.get("ranking") or [])
    specific = {
        str(item.get("name"))
        for item in ranking
        if item.get("program_specific") is True and str(item.get("name")) in _MURAL_NAMES
    }
    if specific != _MURAL_NAMES:
        return False
    label = row.get("cell_type")
    top = str(ranking[0].get("name")) if ranking else None
    if label is not None and str(label) not in _MURAL_NAMES:
        return False
    if label is None and top not in _MURAL_NAMES:
        return False
    ordered = [str(item.get("name")) for item in ranking if str(item.get("name")) in _MURAL_NAMES]
    row["status"] = "uncertain"
    row["cell_type"] = None
    row["hint"] = _MURAL_HINT
    row["choices"] = ordered[:2] if len(ordered) >= 2 else ["pericyte", "smooth muscle cell"]
    return True


def _annotate_split_children(
    adata, cluster_key, part, hypotheses, min_margin, *, targeted_panel=False
) -> list[dict[str, object]]:
    """Score each child against every other cell, including cells outside the parent.

    Comparison inside the parent alone treats a gene shared with the sibling
    as nonspecific. The temporary column is removed before this returns.
    """
    child = part.obs[SUBCLUSTER_KEY].astype(str)
    tagged = "split:" + child
    column = adata.obs[cluster_key].astype(str).copy()
    column.loc[part.obs_names] = tagged.to_numpy()
    adata.obs[_SPLIT_SCORE_KEY] = column
    try:
        wanted = list(dict.fromkeys(tagged.tolist()))
        rows = _wf()._annotate(
            adata,
            _SPLIT_SCORE_KEY,
            hypotheses,
            min_margin,
            clusters=wanted,
            targeted_panel=targeted_panel,
        )
    finally:
        if _SPLIT_SCORE_KEY in adata.obs.columns:
            del adata.obs[_SPLIT_SCORE_KEY]
    by_tag = {str(row["cluster"]): row for row in rows}
    ordered = []
    for tag in wanted:
        row = by_tag[tag]
        row["cluster"] = tag.removeprefix("split:")
        ordered.append(row)
    return ordered


def _install_split(adata, cluster_key: str, mask, part: AnnData, parent: str) -> None:
    """Write ``parent.child`` ids for one split. Other clusters keep their ids.

    The column is replaced as a whole. ``rank_genes_groups`` turns it into a
    categorical, and a categorical cannot gain ``parent.child`` through ``loc``.
    """
    chosen = np.asarray(mask)
    if SUBCLUSTER_KEY in adata.obs.columns:
        labels = adata.obs[SUBCLUSTER_KEY].astype(str).to_numpy(copy=True)
    else:
        labels = adata.obs[cluster_key].astype(str).to_numpy(copy=True)
    parent_labels = adata.obs[cluster_key].astype(str).to_numpy()[chosen]
    child_labels = part.obs[SUBCLUSTER_KEY].astype(str).to_numpy()
    labels[chosen] = [
        f"{parent_id}.{child}" for parent_id, child in zip(parent_labels, child_labels, strict=True)
    ]
    adata.obs[SUBCLUSTER_KEY] = labels


def _collapse_uniform_splits(adata, cluster_key, label_key, records, children, resolved):
    """Drop a split whose cells all have one title.

    A cytotoxic mixture stays split. Its title was withheld so the two
    programs would not be scored as one marker label.
    """
    if SUBCLUSTER_KEY not in adata.obs.columns:
        return children
    by_id = {str(row["cluster"]): row for row in records}
    kept = []
    for item in children:
        parent = str(item["parent"])
        record = by_id.get(parent)
        if record is not None and cytotoxic_mixture(record.get("ranking")):
            kept.append(item)
            continue
        mask = adata.obs[cluster_key].astype(str) == parent
        labels = adata.obs.loc[mask, label_key]
        names = [str(value) for value in labels.dropna().unique()]
        if len(names) != 1 or bool(labels.isna().any()):
            kept.append(item)
            continue
        # Child ids are categories. The parent id is not one of them.
        sub = adata.obs[SUBCLUSTER_KEY].astype(str)
        sub.loc[mask] = parent
        adata.obs[SUBCLUSTER_KEY] = sub
        name = names[0]
        resolved[parent] = {parent: name}
        if record is not None and not record.get("written_label"):
            record["written_label"] = name
            record["final_status"] = "named"
            if record.get("final_reason") == "subcluster_labels":
                record["final_reason"] = "marker_rule"
    if not kept:
        del adata.obs[SUBCLUSTER_KEY]
    return kept


def _split_lineage_disagreements(
    adata,
    cluster_key,
    records,
    kept,
    children,
    by_parent,
    resolved,
    *,
    min_margin,
    min_subcluster_cells,
    species,
    dag,
    label_map,
    arbitration,
    targeted_panel=False,
) -> None:
    """Split a cluster when the name call and another supported type differ.

    Check acceptance skips the split. The split stays when the children get
    more than one marker title. A marker title on the parent does not block
    this pass. A split
    that does not separate is left unset, and the parent title stays.
    Children are scored against every other cell. Endothelial cell against
    pericyte keeps a split when a child stays unlabeled. That child is left
    unlabeled when pericyte and smooth muscle cell are both specific, and
    the hint is ``pericyte or smooth muscle cell``. One specific program is
    written. Each labeled child names every cell in that child.
    """
    for record in records:
        cluster = str(record["cluster"])
        if record.get("final_status") == "removed" or record.get("final_reason") == "low_quality":
            continue
        if not (adata.obs[cluster_key].astype(str) == cluster).any():
            continue
        if cytotoxic_mixture(record.get("ranking")):
            continue
        if _check_agreed(record):
            continue
        name = _proposal_name(record, "name")
        other = _checked_name(record)
        if other == name:
            other = None
        if other is None:
            for candidate in _also_clean(record):
                if name and _split_against(name, candidate, record, species, dag, label_map):
                    other = candidate
                    break
        if other is None:
            for row in record.get("ranking") or []:
                candidate = str(row.get("name") or "")
                if (
                    row.get("program_specific")
                    and name
                    and _split_against(name, candidate, record, species, dag, label_map)
                ):
                    other = candidate
                    break
        if not name or not other or _same_lineage(name, other, species, dag, label_map):
            continue
        mapping = resolved.get(cluster) or {}
        if mapping and set(mapping) != {cluster}:
            continue
        mask = cluster_mask(adata, cluster_key, cluster)
        if int(mask.sum()) < min_subcluster_cells:
            continue
        part = adata[mask].copy()
        # Two names, so the split stops at two groups.
        if not _wf()._subcluster(part, max_clusters=2):
            continue
        if int(part.obs[SUBCLUSTER_KEY].astype(str).nunique()) > 2:
            continue
        child_records = _annotate_split_children(
            adata, cluster_key, part, kept, min_margin, targeted_panel=targeted_panel
        )
        pair = _endothelial_pericyte_calls(name, other)
        if pair:
            for row in child_records:
                _withhold_shared_mural(row)
        labeled_rows = [
            row for row in child_records if row.get("status") == "label" and row.get("cell_type")
        ]
        child_names = {str(row["cell_type"]) for row in labeled_rows}
        withheld = any(
            row.get("hint") == _MURAL_HINT and not row.get("cell_type") for row in child_records
        )
        if pair:
            if len(child_names) < 2 and not (child_names and withheld):
                continue
        elif not _children_labeled(child_records) or len(child_names) < 2:
            continue
        for child in child_records:
            child["parent"] = cluster
            child["cluster"] = f"{cluster}.{child['cluster']}"
        _install_split(adata, cluster_key, mask, part, cluster)
        resolved[cluster] = _child_label_map(labeled_rows)
        record["written_label"] = None
        record["hint"] = _MURAL_HINT if withheld else None
        record["arbitration"] = False
        record["final_status"] = "named"
        record["final_reason"] = "subcluster_labels"
        while cluster in arbitration:
            arbitration.remove(cluster)
        children[:] = [item for item in children if str(item["parent"]) != cluster]
        children.append({"parent": cluster, "records": child_records})
        by_parent[cluster] = child_records


def _publish_child_records(children: list[dict]) -> list[dict]:
    """Give each remaining child a title field the report can print."""
    rows = [row for item in children for row in item["records"]]
    for record in rows:
        if "written_label" not in record:
            if record.get("status") == "label" and record.get("cell_type"):
                record["written_label"] = record["cell_type"]
            else:
                record["written_label"] = None
        if not record.get("final_reason"):
            record["final_reason"] = (
                "marker_rule" if record.get("written_label") else "subcluster_labels"
            )
    return rows


def _annotate(adata, cluster_key, hypotheses, min_margin, clusters=None, *, targeted_panel=False):
    return annotate(
        adata,
        cluster_key,
        hypotheses,
        min_margin=min_margin,
        clusters=clusters,
        targeted_panel=targeted_panel,
    )


def kept_names(hypotheses: list[Hypothesis]) -> list[str]:
    return [item.name for item in hypotheses]


def _children_labeled(children: list[dict[str, object]]) -> bool:
    return bool(children) and all(row["status"] == "label" for row in children)


def _child_label_map(children: list[dict[str, object]]) -> dict[str, str]:
    return {str(row["cluster"]): str(row["cell_type"]) for row in children}


def _resolved_labels(adata, cluster_key, records, by_parent) -> dict[str, dict[str, str]]:
    resolved: dict[str, dict[str, str]] = {}
    for record in records:
        cluster = str(record["cluster"])
        children = list(by_parent.get(cluster, []))
        if cytotoxic_mixture(record.get("ranking")):
            child_map = {
                str(row["cluster"]): str(row["cell_type"])
                for row in children
                if row.get("status") == "label" and row.get("cell_type")
            }
            # One labeled child is not a name for the parent. The unlabeled
            # cells would stay blank while the report said the cluster was named.
            if children and len(child_map) == len(children):
                resolved[cluster] = child_map
            continue
        if record["status"] == "label":
            resolved[cluster] = {cluster: str(record["cell_type"])}
            continue
        child_map = {
            str(row["cluster"]): str(row["cell_type"])
            for row in children
            if row.get("status") == "label" and row.get("cell_type")
        }
        if child_map and (len(child_map) == len(children) or len(set(child_map.values())) >= 2):
            resolved[cluster] = child_map
    return resolved


def _retest_hypotheses(decision, pool: list[Hypothesis], used: set[str]) -> list[Hypothesis]:
    by_name = {item.name: item for item in pool}
    added: list[Hypothesis] = []
    for name in decision.names:
        item = by_name.get(name)
        if item is not None and name not in used:
            added.append(item)
            used.add(name)
    for item in decision.markers:
        if item.name not in used:
            added.append(item)
            used.add(item.name)
    return added


def _replace_record(records: list[dict[str, object]], updated: dict[str, object]) -> None:
    for index, record in enumerate(records):
        if str(record["cluster"]) == str(updated["cluster"]):
            records[index] = updated
            return


def _assign_labels(adata, cluster_key, resolved: dict[str, dict[str, str]]):
    labels = pd.Series(pd.NA, index=adata.obs_names, dtype="string")
    clusters = adata.obs[cluster_key].astype(str)
    sub = adata.obs[SUBCLUSTER_KEY].astype(str) if SUBCLUSTER_KEY in adata.obs.columns else None
    for cluster, mapping in resolved.items():
        mask = clusters == cluster
        if set(mapping) == {cluster}:
            labels.loc[mask] = mapping[cluster]
            continue
        if sub is None:
            continue
        labels.loc[mask] = sub.loc[mask].map(mapping)
    return labels
