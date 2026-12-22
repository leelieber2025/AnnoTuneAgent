# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Multi-view voting, neighbor title propagation, UMAP blank-fill, and ribosomal filtering."""

from __future__ import annotations

import logging
import re
import sys

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from ..decide import detection_fractions
from ..evidence import NEGATIVE_PRESENT_PCT
from ..markers import parents_for
from ..votes import agreed_name, subcluster_vote
from .reporting import _cluster_order, _record_query
from .rules import (
    _checked_name,
    _is_descendant,
    _lineage_resources,
    _proposal_name,
    _same_lineage,
)
from .subcluster import (
    _variable_genes,
)

logger = logging.getLogger(__name__)


def _wf():
    return sys.modules["annotuneagent.workflow"]


def _apply_votes(
    adata, cluster_key, records, by_parent, hypotheses, resolved, species, tissue
) -> None:
    """Write a label when three views agree. Record every vote either way."""
    pending = [record for record in records if str(record["cluster"]) not in resolved]
    if not pending:
        return
    parents = parents_for(species=species, tissue=tissue) if species else {}
    known_names = _lineage_resources(species or None)[2]
    logfc = _logfc_by_cluster(adata, cluster_key)
    labeled = {
        str(record["cluster"]): str(record["cell_type"])
        for record in records
        if record["status"] == "label" and record.get("cell_type")
    }
    for record in pending:
        cluster = str(record["cluster"])
        children = list(by_parent.get(cluster, []))
        votes = {
            "panel": _wf().panel_vote(record),
            "genes": _wf().gene_vote(hypotheses, logfc.get(cluster, {})),
            "subcluster": subcluster_vote(children),
            "neighbors": _wf()._neighbor_vote(adata, cluster_key, cluster, labeled),
        }
        record["votes"] = votes
        name = agreed_name(votes, parents)
        if name is None:
            record["escalate"] = "views_disagree"
            continue
        # A shared parent can be a coarse name the dictionary and ontology do not have.
        if known_names is not None and name not in known_names:
            record["escalate"] = "vote_name_not_in_ontology"
            continue
        resolved[cluster] = {cluster: name}
        record["vote_label"] = name


def _logfc_by_cluster(adata: AnnData, cluster_key: str) -> dict[str, dict[str, float]]:
    """Log fold change of every gene, including genes that are lower inside.

    The name payload reads this same Wilcoxon table. A gene detected in fewer
    than ``NEGATIVE_PRESENT_PCT`` of the cluster's cells is never reported as
    higher inside, because its fold change is unstable.
    """
    if adata.obs[cluster_key].nunique() < 2 or _variable_genes(adata) < 2:
        return {}
    try:
        _wf().wilcoxon_order(adata, cluster_key)
    except ValueError:
        return {}
    result = adata.uns.get("rank_genes_groups")
    if not result or "names" not in result:
        return {}
    tables: dict[str, dict[str, float]] = {}
    for cluster in adata.obs[cluster_key].astype(str).unique():
        key = str(cluster)
        try:
            names = [str(gene) for gene in result["names"][key]]
            changes = [float(value) for value in result["logfoldchanges"][key]]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        detected = detection_fractions(result["pts"], key, names) >= NEGATIVE_PRESENT_PCT
        tables[key] = {
            gene: change if seen or change < 0 else 0.0
            for gene, change, seen in zip(names, changes, detected, strict=True)
        }
    return tables


def _apply_neighbor_titles(adata, cluster_key, records, resolved, species, dag, label_map) -> None:
    """Give an unclear cluster the title of one clear cluster it touches.

    A title is clear when the check rule wrote it, or when no model ran and
    the marker rule wrote it without a hint. An unclear cluster takes
    that title when the neighbor graph or the UMAP places it with exactly one
    such lineage. A title the model already wrote on that lineage stays. Two
    clear lineages do not choose a title; a one-sided name from another lineage
    is withdrawn and the clear clusters are named in the hint.
    """
    if "connectivities" not in adata.obsp and "X_umap" not in adata.obsm:
        return
    by_id = {str(record["cluster"]): record for record in records}
    clear = {
        cluster: str(record["written_label"])
        for cluster, record in by_id.items()
        if _title_is_clear(record)
    }
    if not clear:
        return
    linked = _linked_clusters(adata, cluster_key)
    for record in records:
        cluster = str(record["cluster"])
        if (
            cluster in clear
            or record.get("final_reason") in {"subcluster_labels", "low_quality"}
            or record.get("final_status") == "removed"
        ):
            continue
        mapping = resolved.get(cluster)
        if mapping and set(mapping) != {cluster}:
            continue
        neighbors = []
        seen: set[str] = set()
        for other in sorted(linked.get(cluster, ()), key=_cluster_order):
            if other not in clear or other in seen:
                continue
            seen.add(other)
            neighbors.append((other, clear[other]))
        if neighbors:
            _title_from_clear_neighbors(
                record, cluster, neighbors, resolved, species, dag, label_map
            )


def _title_is_clear(record: dict) -> bool:
    label = record.get("written_label")
    if not label or record.get("final_status") != "named":
        return False
    if record.get("final_reason") == "subcluster_labels":
        return False
    if _checked_name(record) == str(label) and record.get("final_reason") == "check_rule":
        return True
    return (
        not record.get("rounds")
        and not record.get("hint")
        and record.get("final_reason") in {"marker_rule", "evidence_agreement", "votes"}
    )


def _title_from_clear_neighbors(record, cluster, neighbors, resolved, species, dag, label_map):
    labels = list(dict.fromkeys(label for _other, label in neighbors))
    groups = _label_groups(labels, species, dag, label_map)
    near = "near " + ", ".join(f"{other} {label}" for other, label in neighbors)
    written = record.get("written_label")
    written_fits = bool(written) and any(
        _same_lineage(str(written), label, species, dag, label_map) for label in labels
    )
    if len(groups) != 1:
        if written and not written_fits:
            _withdraw_title(record, cluster, near, resolved)
        else:
            _join_hint(record, near)
        return
    if written_fits:
        _join_hint(record, near)
        return
    chosen = _coarsest(groups[0], species, dag, label_map)
    if chosen is None:
        if written and not written_fits:
            _withdraw_title(record, cluster, near, resolved)
        else:
            _join_hint(record, near)
        return
    note = _other_calls(record, chosen)
    previous = record.get("written_label")
    if previous and previous != chosen:
        note = ", ".join(part for part in (note, str(previous)) if part)
    record["written_label"] = chosen
    record["final_status"] = "named"
    record["final_reason"] = "near_clear_cluster"
    record["hint"] = "; ".join(part for part in (note, near) if part)
    resolved[cluster] = {cluster: chosen}


def _withdraw_title(record, cluster, near, resolved) -> None:
    note = _other_calls(record, None)
    record["written_label"] = None
    record["final_status"] = "review"
    record["final_reason"] = "near_clear_cluster"
    record["hint"] = "; ".join(part for part in (note, near) if part)
    resolved.pop(cluster, None)


def _other_calls(record: dict, title: str | None) -> str:
    parts = []
    marker = record.get("cell_type") if record.get("status") == "label" else None
    if marker and marker != title:
        parts.append(f"marker {marker}")
    name = _proposal_name(record, "name")
    if name and name != title:
        parts.append(f"name {name}")
    return ", ".join(parts)


def _join_hint(record: dict, extra: str) -> None:
    current = record.get("hint")
    record["hint"] = extra if not current else f"{current}; {extra}"


def _label_groups(names: list[str], species, dag, label_map) -> list[list[str]]:
    parent = list(range(len(names)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            if _same_lineage(names[left], names[right], species, dag, label_map):
                parent[find(right)] = find(left)
    groups: dict[int, list[str]] = {}
    for index, name in enumerate(names):
        groups.setdefault(find(index), []).append(name)
    return list(groups.values())


def _coarsest(names: list[str], species, dag, label_map) -> str | None:
    unique = list(dict.fromkeys(names))
    if len(unique) == 1:
        return unique[0]
    parents = [
        name
        for name in unique
        if all(
            other == name or _is_descendant(other, name, species, dag, label_map)
            for other in unique
        )
    ]
    if len(parents) == 1:
        return parents[0]
    return None


def _linked_clusters(adata: AnnData, cluster_key: str) -> dict[str, set[str]]:
    """Clusters joined by the neighbor graph or by touching on the UMAP."""
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    linked: dict[str, set[str]] = {str(cluster): set() for cluster in pd.unique(labels)}
    if "connectivities" in adata.obsp:
        _add_links(linked, _connectivity_ratios(labels, adata.obsp["connectivities"]))
    if "X_umap" in adata.obsm:
        adjacency = _umap_adjacency(np.asarray(adata.obsm["X_umap"], dtype=float))
        _add_links(linked, _connectivity_ratios(labels, adjacency))
    return linked


def _add_links(linked: dict[str, set[str]], ratios: dict[str, list[tuple[str, float]]]) -> None:
    for cluster, pairs in ratios.items():
        linked.setdefault(cluster, set()).update(other for other, _ratio in pairs)


def _connectivity_ratios(labels: np.ndarray, adjacency) -> dict[str, list[tuple[str, float]]]:
    """PAGA's observed-over-expected edge ratio for each pair of clusters.

    A pair is returned only when the ratio is at least 1, the same comparison
    scanpy uses before capping the value for display.
    """
    matrix = sparse.csr_matrix(adjacency)
    n = matrix.shape[0]
    empty: dict[str, list[tuple[str, float]]] = {}
    if n == 0 or n != len(labels) or matrix.shape[1] != n:
        return empty
    ones = matrix.copy()
    ones.data = np.ones(len(ones.data), dtype=float)
    ones.setdiag(0)
    ones.eliminate_zeros()
    clusters = [str(cluster) for cluster in pd.unique(labels)]
    index = {name: pos for pos, name in enumerate(clusters)}
    codes = np.array([index[str(label)] for label in labels])
    size = len(clusters)
    outgoing = np.zeros((size, size), dtype=float)
    internal = np.zeros(size, dtype=float)
    coo = ones.tocoo()
    for row, col in zip(coo.row, coo.col, strict=True):
        left = codes[row]
        right = codes[col]
        if left == right:
            internal[left] += 1.0
        else:
            outgoing[left, right] += 1.0
    counts = np.bincount(codes, minlength=size).astype(float)
    strength = internal + outgoing.sum(axis=1)
    between = outgoing + outgoing.T
    result: dict[str, list[tuple[str, float]]] = {name: [] for name in clusters}
    denom = max(n - 1, 1)
    for left in range(size):
        for right in range(left + 1, size):
            observed = between[left, right]
            if observed <= 0:
                continue
            expected = (strength[left] * counts[right] + strength[right] * counts[left]) / denom
            ratio = observed / expected if expected else 1.0
            if ratio >= 1:
                result[clusters[left]].append((clusters[right], float(ratio)))
                result[clusters[right]].append((clusters[left], float(ratio)))
    return result


_RIBO_RE = re.compile(r"^rp(?:s(?:a|\d+(?:[axyl]\d*|rt)?)|l(?:p\d|\d+(?:al|[al]\d*)?))$")


def _ribosomal_gene(gene: str) -> bool:
    return bool(_RIBO_RE.match(str(gene).casefold()))


def _ribosomal_signature(adata: AnnData, cluster: str) -> bool:
    """True when the leading genes are ribosomal proteins shared with other cells.

    The window is the same 20 positive genes the query prints. At least half
    of them must be ribosomal, and the median share of other cells that
    express those genes must be at least 70%. A high ribosomal count share
    is not itself this test. A missing title is not either.
    """
    result = adata.uns.get("rank_genes_groups")
    if not result or "names" not in result or "pts_rest" not in result:
        return False
    key = str(cluster)
    try:
        names = [str(gene) for gene in result["names"][key]]
        changes = [float(value) for value in result["logfoldchanges"][key]]
        pct_out = result["pts_rest"][key]
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    chosen: list[str] = []
    for gene, change in zip(names, changes, strict=True):
        if change <= 0 or gene in chosen:
            continue
        chosen.append(gene)
        if len(chosen) >= 20:
            break
    if len(chosen) < 10:
        return False
    ribo = [gene for gene in chosen if _ribosomal_gene(gene)]
    if len(ribo) * 2 < len(chosen):
        return False
    try:
        outside = [float(pct_out.loc[gene]) for gene in ribo]
    except (KeyError, TypeError, ValueError):
        return False
    return bool(outside) and float(np.median(outside)) >= 0.7


def _has_detected_program(record: dict) -> bool:
    """True when the cluster already expresses a detected cell-type program."""
    for row in record.get("ranking") or []:
        if row.get("eligible") is False:
            continue
        if row.get("program_on") and (row.get("lead_genes") or float(row.get("score") or 0.0) > 0):
            return True
    return False


def _drop_ribosomal_clusters(
    adata,
    cluster_key,
    records,
    resolved,
    *,
    species=None,
    tissue=None,
    hypotheses=None,
    drop: bool = False,
) -> None:
    """Flag (or remove when ``drop=True``) an untitled ribosomal-only cluster.

    A missing title does not flag a cluster. The cluster is flagged only when
    it also has no program of its own in the leading genes and no detected
    dictionary program. A cluster that already has a written title stays.
    When ``drop=True``, the cells are removed from ``adata`` and the
    enriched-gene paragraph is stored before the cells leave.
    """
    try:
        _wf().wilcoxon_order(adata, cluster_key)
    except ValueError:
        return
    dag = label_map = None
    if species:
        dag, label_map, _known = _lineage_resources(species)
    by_name = {item.name: item for item in hypotheses or []}
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    mask = np.zeros(adata.n_obs, dtype=bool)
    for record in records:
        cluster = str(record["cluster"])
        if record.get("written_label") or record.get("final_reason") == "subcluster_labels":
            continue
        if _has_detected_program(record):
            continue
        if not _ribosomal_signature(adata, cluster):
            continue
        hit = labels == cluster
        matched = int(hit.sum())
        if matched == 0:
            continue
        record["written_label"] = None
        record["final_reason"] = "low_quality"
        record["hint"] = "ribosomal genes only"
        resolved.pop(cluster, None)
        if drop:
            mask |= hit
            record["final_status"] = "removed"
            record["cells_removed"] = matched
            text = _record_query(
                adata,
                cluster_key,
                record,
                by_name,
                species,
                tissue,
                dag,
                label_map,
                cells=matched,
            )
            if text:
                record["query"] = text
            logger.info(
                "run  drop low-quality  cluster %s  %d cells, ribosomal genes only",
                cluster,
                matched,
            )
        else:
            record["final_status"] = "review"
            logger.info(
                "run  flag low-quality  cluster %s  %d cells, ribosomal genes only",
                cluster,
                matched,
            )
    if drop and mask.any():
        adata._inplace_subset_obs(~mask)
        column = adata.obs[cluster_key]
        if isinstance(column.dtype, pd.CategoricalDtype):
            adata.obs[cluster_key] = column.cat.remove_unused_categories()


_KNN_HINT_MIN_SHARE = 0.50
# A pair of supported names outranks a neighbor that only just holds half the weight.
_KNN_HINT_CHOICE_SHARE = 0.75


def _supported_choice_pair(record: dict) -> bool:
    """True when two ranking names each have their own positive program."""
    names: list[str] = []
    ranking = [row for row in record.get("ranking") or [] if row.get("name")]
    if not any("program_on" in row for row in ranking):
        return False
    for row in ranking:
        if row.get("eligible") is False or row.get("program_on") is not True:
            continue
        name = str(row["name"])
        if name not in names:
            names.append(name)
        if len(names) >= 2:
            return True
    return False


def _hint_blank_labels_by_knn(adata, cluster_key, records, resolved) -> None:
    """Annotate an unlabeled cluster's hint with its dominant high-dimensional kNN neighbor.

    Uses the high-dimensional neighbor graph (``adata.obsp["connectivities"]``) rather
    than 2D UMAP coordinates, and only writes a hint when a single labeled neighbor
    carries at least half of the cluster's outgoing connectivity weight. A cluster
    with two supported names needs a three-quarter share before that hint is written.
    Never writes a hard ``written_label`` or overrides an abstention.
    """
    if "connectivities" not in adata.obsp:
        return
    graph = sparse.csr_matrix(adata.obsp["connectivities"])
    if graph.shape != (adata.n_obs, adata.n_obs):
        return
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    by_id = {str(record["cluster"]): record for record in records}
    donors: dict[str, str] = {}
    for cluster, record in by_id.items():
        if not record.get("written_label"):
            continue
        if record.get("final_reason") in {"out_of_dictionary", "subcluster_labels"}:
            continue
        donors[cluster] = str(record["written_label"])
    if not donors:
        return
    for record in records:
        cluster = str(record["cluster"])
        if (
            record.get("written_label")
            or record.get("final_reason") in {"subcluster_labels", "low_quality"}
            or record.get("final_status") == "removed"
        ):
            continue
        mapping = resolved.get(cluster)
        if mapping and set(mapping) != {cluster}:
            continue
        inside = np.flatnonzero(labels == cluster)
        if len(inside) == 0:
            continue
        sub = graph[inside].tocoo()
        totals: dict[str, float] = {}
        outgoing = 0.0
        for col, weight in zip(sub.col, sub.data, strict=True):
            other = str(labels[int(col)])
            if other == cluster:
                continue
            w = float(weight)
            outgoing += w
            if other in donors:
                totals[other] = totals.get(other, 0.0) + w
        if outgoing <= 0 or not totals:
            continue
        best_other, best_weight = max(totals.items(), key=lambda item: (item[1], item[0]))
        share = best_weight / outgoing
        floor = _KNN_HINT_CHOICE_SHARE if _supported_choice_pair(record) else _KNN_HINT_MIN_SHARE
        if share < floor:
            continue
        note = f"nearest kNN neighbor: {best_other} {donors[best_other]} (share {share:.2f})"
        record["hint"] = note if not record.get("hint") else f"{record['hint']}; {note}"


def _umap_adjacency(coords: np.ndarray):
    """Cells within one typical UMAP neighbor-spacing of each other."""
    from scipy.spatial import cKDTree

    n = coords.shape[0]
    if n < 2:
        return sparse.csr_matrix((n, n))
    distances, _indexes = cKDTree(coords).query(coords, k=2)
    spacing = float(np.median(distances[:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        return sparse.csr_matrix((n, n))
    rows, cols = cKDTree(coords).query_pairs(spacing, output_type="ndarray").T
    if len(rows) == 0:
        return sparse.csr_matrix((n, n))
    data = np.ones(len(rows) * 2, dtype=float)
    return sparse.csr_matrix(
        (data, (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=(n, n),
    )


def _neighbor_vote(
    adata: AnnData, cluster_key: str, cluster: str, labeled: dict[str, str]
) -> str | None:
    if "connectivities" not in adata.obsp:
        return None
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    inside = np.flatnonzero(labels == str(cluster))
    if len(inside) == 0:
        return None
    weights = np.asarray(adata.obsp["connectivities"][inside].sum(axis=0)).ravel()
    names = pd.Series(labels).map(labeled).to_numpy(dtype=object)
    usable = (weights > 0) & (labels != str(cluster)) & pd.notna(names)
    if not usable.any():
        return None
    totals = pd.Series(weights[usable]).groupby(names[usable]).sum()
    if totals.sum() <= 0:
        return None
    name = str(totals.idxmax())
    if totals.max() / totals.sum() < 0.15:
        return None
    return name
