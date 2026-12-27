# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0
# ruff: noqa: F401

"""Cluster workflow: marker score, the name model, then the check rule."""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from anndata import AnnData

from ..arbitrate import DEFAULT_MIN_MARGIN
from ..decide import fetch_name as fetch_name
from ..decide import propose_hypotheses
from ..decide import wilcoxon_order as wilcoxon_order
from ..evidence import cluster_ids, cluster_mask, require_unique_var_names, resolve_gene_aliases
from ..hypotheses import Hypothesis
from ..marker_plot import (
    MAX_MARKERS_PER_TYPE,
    MAX_PVALUE,
    MIN_LOGFC,
    MIN_PCT_IN,
    plot_marker_panels,
    select_marker_panels,
)
from ..markers import normalize_tissue, tissue_pages, tissue_text
from ..markers import parents_for as parents_for
from ..prepare import _timed, doublet_summary, prep_report
from ..votes import gene_vote as gene_vote
from ..votes import panel_vote as panel_vote
from .explain import explain_records, no_marker_message, warn_low_coverage
from .models import (
    ModelCalls,
    ModelChain,
    TaskEndpoint,
    _failure_text,
    _invoke,
    _is_runtime_failure,
    _open_local,
    _parse_name,
    _preflight,
    _renders_with_tokenizer,
    _require_model_imports,
    _run_models,
    _task_maxlen,
    log_model_summary,
    model_summary,
)
from .neighbors import (
    _add_links,
    _apply_neighbor_titles,
    _apply_votes,
    _coarsest,
    _connectivity_ratios,
    _drop_ribosomal_clusters,
    _hint_blank_labels_by_knn,
    _join_hint,
    _label_groups,
    _linked_clusters,
    _logfc_by_cluster,
    _neighbor_vote,
    _other_calls,
    _ribosomal_gene,
    _ribosomal_signature,
    _title_from_clear_neighbors,
    _title_is_clear,
    _umap_adjacency,
    _withdraw_title,
)
from .provenance import run_provenance
from .reporting import (
    _attach_queries,
    _cluster_order,
    _cluster_query,
    _cluster_row,
    _cluster_rows,
    _needs_query,
    _one_donor,
    _print_dropped,
    _print_queries,
    _print_review,
    _record_query,
    _review_priority,
    _review_rows,
    _show_annotation,
    _unit_key,
    annotation_code,
    merge_same_labels,
)
from .rules import (
    LABEL_KEY,
    MIN_AUTOLABEL_CELLS,
    MIN_SUBCLUSTER_CELLS,
    _also_clean,
    _check_agreed,
    _checked_name,
    _choose_label,
    _components,
    _detected_programs,
    _dictionary_gap,
    _finest,
    _flag_labels_without_markers,
    _guard_written_label,
    _is_descendant,
    _keep_gap_name,
    _keep_named_child,
    _label_is_specific,
    _lineage_resources,
    _load_lineage,
    _mait_instead_of_effector_cd8,
    _marker_call,
    _marker_judgment,
    _marker_past_broad_type,
    _marker_score,
    _marker_when_agreed_program_is_off,
    _mixed_programs,
    _model_name,
    _monocyte_over_platelet,
    _name_and_marker_name,
    _ontology_note,
    _outside,
    _prefer_endothelial,
    _program_hint,
    _program_hold,
    _proposal_name,
    _row_support,
    _same_lineage,
    _specific_marker_against_absent_program,
    _split_against,
    _sync_guard,
    _t_arm,
    _t_cell_if_both_arms,
    _unexplained_hint,
    cytotoxic_mixture,
    ontology_raw_labels,
    settle_cluster,
)
from .subcluster import (
    _SPLIT_SCORE_KEY,
    SILHOUETTE_SAMPLE,
    SUBCLUSTER_KEY,
    SUBCLUSTER_RESOLUTIONS,
    _annotate,
    _annotate_split_children,
    _assign_labels,
    _child_label_map,
    _children_labeled,
    _collapse_uniform_splits,
    _endothelial_pericyte_calls,
    _in_matrix,
    _install_split,
    _publish_child_records,
    _replace_record,
    _resolved_labels,
    _retest_hypotheses,
    _split_lineage_disagreements,
    _subcluster,
    _subcluster_resolutions,
    _variable_genes,
    _withhold_shared_mural,
    dictionary_hypotheses,
    kept_names,
)

logger = logging.getLogger(__name__)


_ORGAN_SIGNATURES: dict[str, dict[str, tuple[str, ...]]] = {
    "human": {
        "brain": ("SLC17A7", "MOG", "MBP", "GFAP", "AQP4", "SNAP25"),
        "lung": ("SFTPC", "SFTPB", "AGER", "SCGB1A1", "FOXJ1"),
        "liver": ("ALB", "CYP3A4", "APOB", "HP", "ASGR1"),
        "kidney": ("NPHS2", "UMOD", "AQP2", "SLC12A1", "CUBN"),
        "pancreas": ("INS", "GCG", "SST", "PRSS1", "CPA1"),
        "heart": ("MYH6", "MYH7", "TNNT2", "RYR2", "NPPA"),
        "skin": ("KRT1", "KRT10", "KRT14", "FLG", "DSG1"),
        "intestine": ("FABP1", "MUC2", "VIL1", "SI", "DEFA5"),
    },
    "mouse": {
        "brain": ("Slc17a7", "Mog", "Mbp", "Gfap", "Aqp4", "Snap25"),
        "lung": ("Sftpc", "Sftpb", "Ager", "Scgb1a1", "Foxj1"),
        "liver": ("Alb", "Cyp3a11", "Apob", "Hp", "Asgr1"),
        "kidney": ("Nphs2", "Umod", "Aqp2", "Slc12a1", "Cubn"),
        "pancreas": ("Ins1", "Ins2", "Gcg", "Sst", "Cpa1"),
        "heart": ("Myh6", "Myh7", "Tnnt2", "Ryr2", "Nppa"),
        "skin": ("Krt1", "Krt10", "Krt14", "Flg", "Dsg1a"),
        "intestine": ("Fabp1", "Muc2", "Vil1", "Sis", "Lyz1"),
    },
}


def sniff_tissues(adata: AnnData, species: str | None) -> list[str]:
    """Sniff organ-specific markers when ``tissue`` was omitted and suggest ``--tissue`` pages."""
    if not species or adata.n_obs == 0:
        return []
    sigs = _ORGAN_SIGNATURES.get(species.strip().lower())
    if not sigs:
        return []
    present = set(map(str, adata.var_names))
    available = set(tissue_pages(species))
    candidate_organs = {
        organ: genes for organ, genes in sigs.items() if not available or organ in available
    }
    if not candidate_organs:
        return []
    all_sig_genes = list(dict.fromkeys(g for genes in candidate_organs.values() for g in genes))
    alias_map = resolve_gene_aliases(all_sig_genes, present)
    measured = list(dict.fromkeys(alias_map.values()))
    if not measured:
        return []
    sub = adata[:, measured].X
    if hasattr(sub, "toarray"):
        dense = sub.toarray()
    else:
        import numpy as np

        dense = np.asarray(sub)
    col_pos = {gene: idx for idx, gene in enumerate(measured)}
    suggested: list[str] = []
    for organ, genes in candidate_organs.items():
        hits = 0
        for gene in genes:
            actual = alias_map.get(gene)
            if actual is None:
                continue
            vals = dense[:, col_pos[actual]]
            if float((vals > 0).mean()) >= 0.02 and float(vals.mean()) >= 0.1:
                hits += 1
        if hits >= 2:
            suggested.append(organ)
    return suggested


def run(
    adata: AnnData,
    cluster_key: str,
    *,
    species: str | None = None,
    tissue: str | Sequence[str] | None = None,
    hypotheses: list[Hypothesis] | None = None,
    user_hypotheses: list[Hypothesis] | None = None,
    min_margin: float = DEFAULT_MIN_MARGIN,
    targeted_panel: bool = False,
    catalog: list[Hypothesis] | None = None,
    models: ModelChain | None = None,
    stage: str = "",
    source: str | None = None,
    donor: str | None = None,
    model_clusters: Collection[str] | None = None,
    subcluster: bool = True,
    min_subcluster_cells: int = MIN_SUBCLUSTER_CELLS,
    label_key: str = LABEL_KEY,
    dotplot_path: Path | str | None = None,
    show: bool = False,
    drop_ribosomal: bool = False,
) -> dict[str, Any]:
    """Collect the marker score and the name result, then write the title.

    ``tissue`` is one dictionary page, or several such as ``["bone", "muscle"]``.
    A comma-separated string names the same pages. Each page is added to the
    core dictionary.

    The marker score and the name model each return a result. The check rule
    keeps the name, replaces it, or drops it, and the marker score can still
    name the cluster when the check drops the proposal. The title is a
    dictionary name. A cluster can stay unnamed. The name model runs when
    ``models`` is set. It copies a cell-type name from the marker dictionary.
    The check is not a model. A positive marker supports a type when its log
    fold change is above 0.5 and it is detected in at least 25% of the
    cluster. A negative marker blocks a type only when it is that common and
    its log fold change is at least 1. Clear clusters are written to
    ``label_key``. Uncertain clusters are subclustered once. A split whose
    cells all receive one title is dropped. A cluster is also split when the
    name call and another supported type are different lineages and the
    children receive more than one title. Children of that split are scored
    against every other cell. When those types are endothelial cell and
    pericyte, a child that stays unlabeled does not drop the split. A child
    that is specific for both pericyte and smooth muscle cell is left
    unlabeled, with the hint ``pericyte or smooth muscle cell``. One specific
    program is written. A labeled child names every cell in that child.
    A cluster whose NK and T panels are both specific is split even when the
    marker score named it, unless the top panel is a specific mature NK T
    cell. Child labels of that mixture are written only when every child has
    a label. Each step logs when it starts and how many seconds it took.
    Every cluster prints a gene query that can be pasted into another model.
    Each remaining child prints one too, with its marker judgment and the
    genes enriched against the other cells. A local server started for the
    name adapter stays loaded after this call.

    With ``models``, the name model is asked for every cluster, or only those
    in ``model_clusters``. That includes clusters the marker score already
    named. The check rule can write a different title.

    ``targeted_panel`` normalizes marker scores by measured positive markers
    (at least two), for assays with a deliberately restricted gene panel.

    Untitled clusters whose only enrichment is shared ribosomal genes are
    flagged as ``low_quality`` by default and left in ``adata``; pass
    ``drop_ribosomal=True`` to remove those cells in place.

    ``adata`` is changed in place. The only annotation column added is
    ``label_key``. ``annotune_sub`` is added only when a cluster stays split,
    and a column from an earlier run is removed first. Status and hints stay
    on the report. It also sets ``uns['log1p']`` when the
    matrix passes the log1p check, and ``uns['rank_genes_groups']`` when it
    runs Wilcoxon.
    """
    tissue = normalize_tissue(tissue, species)
    if hypotheses is None:
        if species is None:
            raise ValueError("species is required when hypotheses are omitted")
        hypotheses = dictionary_hypotheses(species, tissue, user_hypotheses)
    elif user_hypotheses:
        merged = {item.name: item for item in hypotheses}
        for item in user_hypotheses:
            merged[item.name] = item
        hypotheses = list(merged.values())
    require_unique_var_names(adata)
    if not adata.obs_names.is_unique:
        raise ValueError("obs_names are not unique; call adata.obs_names_make_unique() first")
    if models is not None:
        if models.name.evidence == "high_only":
            hypotheses = [replace(item, negative=()) for item in hypotheses]
        _require_model_imports(models)
        _preflight(models)
        if model_clusters is not None:
            known_ids = set(cluster_ids(adata, cluster_key))
            unknown = sorted({str(item) for item in model_clusters} - known_ids)
            if unknown:
                raise ValueError(
                    f"model_clusters {unknown} are not in obs[{cluster_key!r}]; "
                    f"it has {', '.join(sorted(known_ids, key=_cluster_order))}"
                )
    if SUBCLUSTER_KEY in adata.obs.columns:
        del adata.obs[SUBCLUSTER_KEY]
    kept, dropped = _in_matrix(hypotheses, set(map(str, adata.var_names)))
    if len(kept) < 1:
        raise ValueError(no_marker_message(adata, species))
    warn_low_coverage(adata, hypotheses, targeted_panel=targeted_panel)
    pool = list(catalog) if catalog is not None else list(kept)
    started = time.perf_counter()
    with _timed("run  score markers") as note:
        records = _annotate(adata, cluster_key, kept, min_margin, targeted_panel=targeted_panel)
        labeled = sum(record["status"] == "label" for record in records)
        note["detail"] = f"{labeled} of {len(records)} clusters labeled"
    suggested = sniff_tissues(adata, species) if tissue is None else []
    if suggested:
        logger.warning(
            "tissue was omitted, so only the core dictionary is scored. Organ markers suggest "
            "tissue=%r (--tissue %s)",
            suggested,
            ",".join(suggested),
        )
    used = {item.name for item in kept}
    extras: list[Hypothesis] = []
    seen = set(used)
    for record in records:
        if record["status"] == "label":
            continue
        for item in propose_hypotheses(pool, list(record["evidence"]["de_not_in_markers"]), seen):
            if item.name not in seen:
                extras.append(item)
                seen.add(item.name)
    extras, _ = _in_matrix(extras, set(map(str, adata.var_names)))
    if extras:
        kept = [*kept, *extras]
        with _timed("run  score added markers") as note:
            records = _annotate(adata, cluster_key, kept, min_margin, targeted_panel=targeted_panel)
            note["detail"] = f"{len(extras)} added"
    children: list[dict[str, object]] = []
    if subcluster:
        with _timed("run  subcluster") as note:
            for record in records:
                if record["status"] == "label" and not cytotoxic_mixture(record.get("ranking")):
                    continue
                mask = cluster_mask(adata, cluster_key, str(record["cluster"]))
                if int(mask.sum()) < min_subcluster_cells:
                    continue
                part = adata[mask].copy()
                if not _subcluster(part):
                    continue
                child_records = _annotate_split_children(
                    adata, cluster_key, part, kept, min_margin, targeted_panel=targeted_panel
                )
                for child in child_records:
                    child["parent"] = str(record["cluster"])
                    child["cluster"] = f"{record['cluster']}.{child['cluster']}"
                _install_split(adata, cluster_key, mask, part, str(record["cluster"]))
                children.append({"parent": str(record["cluster"]), "records": child_records})
            note["detail"] = f"{len(children)} clusters"
    by_parent: dict[str, list[dict[str, Any]]] = {
        str(item["parent"]): item["records"]  # type: ignore[misc]
        for item in children
    }
    resolved = _resolved_labels(adata, cluster_key, records, by_parent)
    with _timed("run  Wilcoxon"):
        _apply_votes(adata, cluster_key, records, by_parent, kept, resolved, species, tissue)
    arbitration: list[str] = []
    added_hypotheses: list[Hypothesis] = []
    calls = ModelCalls()
    if models is not None:
        with _timed("run  load models"):
            _open_local(models)
        added_hypotheses = _run_models(
            adata,
            cluster_key,
            models,
            records,
            kept,
            pool,
            resolved,
            arbitration,
            species=species or "",
            tissue=tissue_text(tissue),
            stage=stage,
            source=source,
            donor=_one_donor(adata, donor),
            model_clusters=model_clusters,
            min_margin=min_margin,
            targeted_panel=targeted_panel,
            calls=calls,
        )
    dag = label_map = None
    if species:
        dag, label_map, _known = _lineage_resources()
    for record in records:
        if "final_status" in record or dag is None:
            continue
        cluster = str(record["cluster"])
        current = resolved.get(cluster)
        if current is not None and set(current) != {cluster}:
            continue
        cells = int((adata.obs[cluster_key].astype(str) == cluster).sum())
        revised = _program_hold(record, cells, species, dag, label_map)
        if revised is None:
            continue
        record.update(revised)
        if revised["written_label"]:
            resolved[cluster] = {cluster: str(revised["written_label"])}
        else:
            resolved.pop(cluster, None)
    for record in records:
        if "final_status" in record:
            continue
        cluster = str(record["cluster"])
        mapping = resolved.get(cluster, {})
        record["final_status"] = "named" if mapping else "review"
        record["final_reason"] = (
            "subcluster_labels"
            if mapping and set(mapping) != {cluster}
            else "votes"
            if mapping and record.get("vote_label") == mapping.get(cluster)
            else "marker_rule"
            if mapping
            else "unresolved_evidence"
        )
        record["written_label"] = mapping.get(cluster)
        record["hint"] = None
        if not mapping and cytotoxic_mixture(record.get("ranking")):
            record["final_reason"] = "cytotoxic_mixture"
            record["hint"] = "NK and T programs are both enriched"
        _sync_guard(record, resolved, species=species, dag=dag, label_map=label_map)
    _drop_ribosomal_clusters(
        adata,
        cluster_key,
        records,
        resolved,
        species=species,
        tissue=tissue,
        hypotheses=[*kept, *added_hypotheses],
        drop=drop_ribosomal,
    )
    _apply_neighbor_titles(adata, cluster_key, records, resolved, species, dag, label_map)
    _hint_blank_labels_by_knn(adata, cluster_key, records, resolved)
    if subcluster and models is not None:
        with _timed("run  split disagreements") as note:
            before = len(children)
            _split_lineage_disagreements(
                adata,
                cluster_key,
                records,
                kept,
                children,
                by_parent,
                resolved,
                min_margin=min_margin,
                targeted_panel=targeted_panel,
                min_subcluster_cells=min_subcluster_cells,
                species=species,
                dag=dag,
                label_map=label_map,
                arbitration=arbitration,
            )
            note["detail"] = f"{len(children) - before} clusters"
    if (
        models is not None
        and model_clusters is None
        and children
        and SUBCLUSTER_KEY in adata.obs.columns
    ):
        active_parents = {
            str(record["cluster"]): record
            for record in records
            if not record.get("written_label") and str(record["cluster"]) in by_parent
        }
        active_children = [child for parent_id in active_parents for child in by_parent[parent_id]]
        if active_children:
            with _timed("run  subcluster models") as note:
                child_resolved: dict[str, dict[str, str]] = {}
                child_arbitration: list[str] = []
                added_hypotheses.extend(
                    _run_models(
                        adata,
                        SUBCLUSTER_KEY,
                        models,
                        active_children,
                        kept,
                        pool,
                        child_resolved,
                        child_arbitration,
                        species=species or "",
                        tissue=tissue_text(tissue),
                        stage=stage,
                        source=source,
                        donor=_one_donor(adata, donor),
                        model_clusters=None,
                        min_margin=min_margin,
                        targeted_panel=targeted_panel,
                        calls=calls,
                    )
                )
                for parent_id, parent_record in active_parents.items():
                    parent_children = by_parent[parent_id]
                    child_map = {
                        str(child["cluster"]): str(child["written_label"])
                        for child in parent_children
                        if child.get("written_label")
                    }
                    if child_map and (
                        len(child_map) == len(parent_children) or len(set(child_map.values())) >= 2
                    ):
                        resolved[parent_id] = child_map
                        parent_record["written_label"] = None
                        parent_record["hint"] = None
                        parent_record["arbitration"] = False
                        parent_record["final_status"] = "named"
                        parent_record["final_reason"] = "subcluster_labels"
                        while parent_id in arbitration:
                            arbitration.remove(parent_id)
                    else:
                        resolved.pop(parent_id, None)
                note["detail"] = f"{len(active_children)} subclusters"
    _attach_queries(adata, cluster_key, records, [*kept, *added_hypotheses], species, tissue)
    labels = _assign_labels(adata, cluster_key, resolved)
    written = bool(labels.notna().any())
    adata.obs[label_key] = labels.astype("category")
    all_labeled = bool(written) and bool(labels.notna().all())
    with _timed("run  marker panels") as note:
        marker_dict, marker_validation, marker_status = select_marker_panels(
            adata, label_key, species, tissue
        )
        rejected_markers: set[str] = set()
        while True:
            rejected_markers.update(
                name
                for name, status in marker_status.items()
                if status == "no_marker_passed_expression_check"
            )
            if not _flag_labels_without_markers(
                records,
                resolved,
                marker_status,
                by_parent,
                species=species or None,
                dag=dag,
                label_map=label_map,
                rejected=rejected_markers,
            ):
                break
            labels = _assign_labels(adata, cluster_key, resolved)
            written = bool(labels.notna().any())
            adata.obs[label_key] = labels.astype("category")
            all_labeled = bool(written) and bool(labels.notna().all())
            marker_dict, marker_validation, marker_status = select_marker_panels(
                adata, label_key, species, tissue
            )
        _attach_queries(adata, cluster_key, records, [*kept, *added_hypotheses], species, tissue)
        note["detail"] = f"{len(marker_dict)} types"
    children = _collapse_uniform_splits(adata, cluster_key, label_key, records, children, resolved)
    child_records = _publish_child_records(children)
    if child_records and SUBCLUSTER_KEY in adata.obs.columns:
        _attach_queries(
            adata,
            SUBCLUSTER_KEY,
            child_records,
            [*kept, *added_hypotheses],
            species,
            tissue,
            with_judgment=True,
        )
    labels = _assign_labels(adata, cluster_key, resolved)
    written = bool(labels.notna().any())
    adata.obs[label_key] = labels.astype("category")
    all_labeled = bool(written) and bool(labels.notna().all())
    type_order = list(dict.fromkeys(adata.obs[label_key].dropna().astype(str)))
    present = set(map(str, adata.var_names))
    split_parents = {
        parent
        for parent, mapping in resolved.items()
        if set(mapping) != {parent} and SUBCLUSTER_KEY in adata.obs.columns
    }
    for rows, key in ((records, cluster_key), (child_records, SUBCLUSTER_KEY)):
        if not rows or key not in adata.obs.columns:
            continue
        explain_records(
            rows,
            adata.obs[key].astype(str).value_counts().to_dict(),
            [*kept, *added_hypotheses],
            present,
            species=species,
            min_margin=min_margin,
            split=split_parents,
            n_dropped=len(dropped),
        )
    plot = dotplot_error = None
    if dotplot_path is not None:
        # The labels and the report are finished. A figure must not discard them.
        try:
            plot = plot_marker_panels(adata, label_key, marker_dict, type_order, dotplot_path)
        except Exception as exc:
            dotplot_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "the dotplot was not written to %s: %s. If the file is open in another program, "
                "close it. The labels and the report are not affected",
                dotplot_path,
                dotplot_error,
            )
    code = annotation_code(
        adata,
        [*records, *(child for item in children for child in item["records"])],  # type: ignore[attr-defined]
        cluster_key,
        label_key,
        marker_dict,
        type_order,
    )
    merged_groups = merge_same_labels(adata, cluster_key, label_key)
    clusters = _cluster_rows(adata, cluster_key, records, species, children)
    report = {
        "records": records,
        "clusters": clusters,
        "review": _review_rows(clusters),
        "dropped_hypotheses": dropped,
        "subclusters": children,
        "queue": [
            str(record["cluster"])
            for record in records
            if labels[adata.obs[cluster_key].astype(str) == str(record["cluster"])].isna().any()
        ],
        "arbitration": arbitration,
        "merged": merged_groups,
        "all_labeled": all_labeled,
        "written": written,
        "label_key": label_key if written else None,
        "dotplot": plot,
        "dotplot_error": dotplot_error,
        "marker_dict": marker_dict,
        "marker_validation": marker_validation,
        "marker_status": marker_status,
        "cluster_key": cluster_key,
        "doublets": doublet_summary(prep_report(adata) or adata.uns.get("annotune_prep")),
        "tissue": tissue,
        "suggested_tissues": suggested,
        "model_summary": None if models is None else model_summary([*records, *child_records]),
        "tissues": tissue_pages(species) if species else [],
        "marker_thresholds": {
            "min_pct_in": MIN_PCT_IN,
            "min_logfc": MIN_LOGFC,
            "max_pvalue": MAX_PVALUE,
            "max_markers_per_type": MAX_MARKERS_PER_TYPE,
        },
        "annotation_code": code,
    }
    with _timed("run  provenance"):
        report["provenance"] = run_provenance(
            species=species,
            tissue=tissue,
            hypotheses=[*kept, *added_hypotheses],
            settings={
                "min_margin": float(min_margin),
                "targeted_panel": bool(targeted_panel),
                "subcluster": bool(subcluster),
                "min_subcluster_cells": int(min_subcluster_cells),
                "drop_ribosomal": bool(drop_ribosomal),
                "model_clusters": None
                if model_clusters is None
                else sorted(map(str, model_clusters)),
                "donor": donor,
                "stage": stage,
                "source": source,
            },
            models=models,
        )
    _print_queries(
        sorted(
            [*records, *child_records],
            key=lambda row: _cluster_order(str(row["cluster"])),
        )
    )
    if report["model_summary"] is not None:
        log_model_summary(report["model_summary"])
    logger.info(
        "run  done  %.1fs  %d of %d clusters named",
        time.perf_counter() - started,
        sum(bool(record.get("written_label")) for record in records),
        len(records),
    )
    if show:
        _show_annotation(adata, cluster_key, label_key, report)
        if marker_dict:
            plot_marker_panels(adata, label_key, marker_dict, type_order)
        print(code)
    return report
