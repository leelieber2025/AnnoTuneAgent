# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Lineage ontology helpers, cluster settling, and biological refinement rules."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from ..arbitrate import DEFAULT_MIN_MARGIN

logger = logging.getLogger(__name__)


LABEL_KEY = "annotune_label"


MIN_SUBCLUSTER_CELLS = 40


MIN_AUTOLABEL_CELLS = 20


_HINTS = {
    "small_cluster": f"fewer than {MIN_AUTOLABEL_CELLS} cells",
    "model_failure": "model call failed",
}


_LINEAGE = {"exact", "ancestor", "descendant"}


_SOURCE_TITLES = (("marker", "marker"), ("name", "name"))


def ontology_raw_labels() -> frozenset[str] | None:
    """Names mapped to a CL id in any species. None if the map is absent."""
    _dag, label_map, _names = _lineage_resources()
    if label_map is None:
        return None
    return frozenset(entry.raw_label for entry in label_map.entries if entry.cl_id)


def _lineage_resources(species: str | None = None):
    """DAG, map, and the names the map sends to a CL id for ``species``.

    All three are None when either file is missing. A name mapped only for
    the other species is not in the set.
    """
    from ..granularity import ontology_dir

    return _load_lineage(ontology_dir(), species)


@lru_cache(maxsize=8)
def _load_lineage(directory: Path, species: str | None):
    from ..granularity.cl_dag import load_ontology
    from ..granularity.ontology_map import load_map

    dag_path = directory / "cl_isa.json"
    map_path = directory / "ontology_map.jsonl"
    if not dag_path.is_file() or not map_path.is_file():
        return None, None, None
    label_map = load_map(map_path)
    names = set()
    for raw in {entry.raw_label for entry in label_map.entries}:
        found = label_map.lookup(raw, species)
        if found is not None and found.cl_id:
            names.add(raw)
    # The result is cached and shared, so callers get a set they cannot change.
    return load_ontology(dag_path), label_map, frozenset(names)


def settle_cluster(
    *,
    marker: str | None,
    name: str | None,
    added: list[str],
    cells: int | None = None,
    failed: bool = False,
    ontology_names: set[str] | None = None,
    species: str | None = None,
    ranking: list[dict] | None = None,
    margin: float | None = None,
    marker_labeled: bool = False,
    min_margin: float = DEFAULT_MIN_MARGIN,
    dag=None,
    label_map=None,
    unexplained: list[str] | None = None,
    check: dict[str, object] | None = None,
    fallback: str | None = None,
) -> dict[str, object]:
    """Write one name from marker score, name model, and check rule.

    ``fallback`` is the marker label the abstain policy allows. It is written
    for review, and only when no rule named the cluster.
    """
    proposals: list[dict[str, str]] = []
    if name:
        proposals.append({"source": "name", "name": name})
    if check is not None and check.get("action") == "replace" and check.get("name"):
        proposals.append({"source": "check", "name": str(check["name"])})
    spoken = {"marker": marker, "name": name}
    mixture = cytotoxic_mixture(ranking) and not _mature_nkt_intersection(name, ranking)
    if mixture:
        return {
            "proposals": proposals,
            "added": list(added),
            "written_label": None,
            "hint": "NK and T programs are both enriched",
            "arbitration": True,
            "final_status": "review",
            "final_reason": "cytotoxic_mixture",
        }
    if species and dag is None:
        dag, label_map, loaded = _lineage_resources(species)
        if ontology_names is None:
            ontology_names = loaded
    label, other, close = _choose_label(
        spoken,
        ontology_names,
        species=species,
        ranking=ranking,
        margin=margin,
        marker_labeled=marker_labeled,
        min_margin=min_margin,
        dag=dag,
        label_map=label_map,
        check=check,
        failed=failed,
    )
    rescued = label is None and fallback is not None and name is None and not failed
    if rescued:
        label = fallback
    notes_extra: list[str] = []
    parent = _t_cell_if_both_arms(
        label,
        spoken,
        ranking,
        margin,
        min_margin,
        species,
        dag,
        label_map,
    )
    if parent and parent != label:
        notes_extra.append("CD4 and CD8 are both supported")
        label = parent
    mait = _mait_instead_of_effector_cd8(label, ranking)
    if mait and mait != label:
        notes_extra.append("MAIT markers are enriched")
        label = mait
    if _mature_nkt_intersection(name, ranking) and not _nkt_name_rejected(check):
        if label != "mature NK T cell":
            notes_extra.append("T and NK markers meet on mature NK T cell")
        label = "mature NK T cell"
    leukocyte = _monocyte_over_platelet(label, ranking, species, dag, label_map)
    if leukocyte:
        if label and label != leukocyte:
            other = [f"marker {label}", *[item for item in other if item != f"marker {label}"]]
        label = leukocyte
    mixed = (
        cells is not None
        and cells < MIN_SUBCLUSTER_CELLS
        and _mixed_programs(ranking, species, dag, label_map)
    )
    unanimous = bool(
        marker and name and (marker == name or _same_lineage(marker, name, species, dag, label_map))
    )
    if mixed and not unanimous:
        label = None
    model_failed = failed
    hint = None
    if mixed and label is None:
        status, reason = "review", "mixed_programs"
        hint = _program_hint(ranking, species, dag, label_map)
    elif label is None:
        if model_failed:
            status, reason = "review", "model_failure"
        elif cells is not None and cells < MIN_AUTOLABEL_CELLS:
            status, reason = "review", "small_cluster"
        else:
            status, reason = "escalate", "check_rule" if check is not None else "no_supported_name"
    else:
        caveats: list[str] = []
        if other or close:
            caveats.append("evidence_conflict")
        if cells is not None and cells < MIN_AUTOLABEL_CELLS:
            caveats.append("small_cluster")
        if model_failed:
            caveats.append("model_failure")
        status = "named"
        plain = "check_rule" if check is not None else "evidence_agreement"
        reason = "+".join(caveats) if caveats else plain
        notes = []
        if other:
            notes.append("conflict: " + ", ".join(other))
        if close:
            notes.append("close marker scores")
        notes.extend(_HINTS[item] for item in caveats if item != "evidence_conflict")
        if mixed:
            notes.append(_program_hint(ranking, species, dag, label_map))
            if reason == "evidence_agreement":
                reason = "mixed_programs"
        notes.extend(notes_extra)
        if notes_extra and reason == "evidence_agreement":
            reason = "evidence_conflict"
        if notes:
            hint = "; ".join(notes)
    settled = {
        "proposals": proposals,
        "added": list(added),
        "written_label": label,
        "hint": hint,
        "arbitration": status != "named",
        "final_status": status,
        "final_reason": reason,
        "ranking": ranking,
        "evidence": {"de_not_in_markers": list(unexplained or [])},
    }
    if check is not None and check.get("name") and check.get("action") in {"agree", "replace"}:
        settled["check_name"] = str(check["name"])
    elif (
        check is not None
        and name
        and int(check.get("proposal_support") or 0) >= 1  # type: ignore[call-overload]
        and (
            str(check.get("reason") or "") not in {"conflict", "absent"}
            or (check.get("reason") == "conflict" and check.get("severe_negative") is False)
        )
    ):
        # Preserve a v10.1 model call that has verified marker support (incl. low_pos)
        # even when sparse/snRNA detection falls below the 50% majority panel cut.
        settled["check_name"] = str(name)
    if marker:
        settled["marker_name"] = marker
    _guard_written_label(settled, species=species, dag=dag, label_map=label_map)
    settled.pop("check_name", None)
    settled.pop("marker_name", None)
    settled.pop("ranking", None)
    settled.pop("evidence", None)
    if rescued and settled["written_label"]:
        note = "model abstained, written from the marker score"
        previous = settled["hint"]
        settled["hint"] = f"{note}; {previous}" if previous else note
        settled["final_status"] = "review"
        settled["final_reason"] = "abstain_fallback"
        settled["arbitration"] = True
    return settled


def _choose_label(
    spoken: dict[str, str | None],
    ontology_names: set[str] | None,
    *,
    species: str | None,
    ranking: list[dict] | None,
    margin: float | None,
    marker_labeled: bool,
    min_margin: float,
    dag,
    label_map,
    check: dict[str, object] | None = None,
    failed: bool = False,
) -> tuple[str | None, list[str], bool]:
    close = ranking is not None and len(ranking) >= 2 and margin is not None and margin < min_margin
    if check is not None:
        model_name = spoken.get("name")
        marker_name = spoken.get("marker")
        action = str(check.get("action") or "")
        reason = str(check.get("reason") or "")
        prop_support = int(check.get("proposal_support") or 0)  # type: ignore[call-overload]

        # When the v10 model explicitly abstained (not a transport/parse failure),
        # respect the abstention instead of letting rules force a fallback label,
        # unless ranking shows one unique program-specific specialized type while
        # all other clean candidates are non-specific broad types (e.g. osteoblast
        # co-expressing fibroblast collagens).
        if model_name is None:
            if not failed:
                specific_only = _unique_specific_over_broad(ranking, check, species, dag, label_map)
                if specific_only:
                    return specific_only, [], close
                stage = _immature_neutrophil_over_mature(ranking)
                if stage:
                    return stage, [], close
                return None, [], close
            spoken = {"marker": marker_name, "name": None}
        else:
            # Hard guardrail: a severe blocking negative marker (pct_in >= 0.50 & logfc >= 2.0)
            # or a negative conflict with <2 positive markers vetoes the proposal.
            # When v10.1 already saw a moderate negative marker and still proposed a type with
            # >=2 positive markers, trust the model and surface the negative marker as a note.
            # "absent" (absent_policy="block") is settled like a severe negative.
            if reason in {"conflict", "absent"}:
                severe_neg = check.get("severe_negative", True)
                if (
                    reason == "conflict"
                    and severe_neg is False
                    and prop_support >= 1
                    and (ontology_names is None or model_name in ontology_names)
                ):
                    raw_negs = check.get("negative_genes")
                    neg_list = (
                        [str(g) for g in raw_negs] if isinstance(raw_negs, (list, tuple)) else []
                    )
                    note = [f"negative {', '.join(neg_list)}"] if neg_list else ["negative marker"]
                    return model_name, note, close
                if (
                    marker_name
                    and marker_name != model_name
                    and _same_lineage(model_name, marker_name, species, dag, label_map)
                ):
                    return marker_name, [f"name {model_name}"], close
                if (
                    marker_name
                    and _t_cell_if_both_arms(
                        marker_name, spoken, ranking, margin, min_margin, species, dag, label_map
                    )
                    == "T cell"
                ):
                    return marker_name, [], close
                return None, [f"name {model_name}"], close

            # High-confidence agreement: check agreed OR model and marker agree without neg block.
            if (action == "agree" and check.get("name")) or (
                marker_name and marker_name == model_name
            ):
                chosen = (
                    str(check["name"]) if (action == "agree" and check.get("name")) else model_name
                )
                specific = _marker_past_broad_type(
                    chosen, marker_name, ranking, species, dag, label_map
                )
                if specific:
                    return specific, [], close
                refined = _refine_parent_to_clean_marker(
                    chosen,
                    marker_name,
                    check,
                    close,
                    spoken,
                    ranking,
                    margin,
                    min_margin,
                    species,
                    dag,
                    label_map,
                )
                if refined:
                    return refined, [], close
                off = _marker_when_agreed_program_is_off(
                    chosen, marker_name, ranking, species, dag, label_map
                )
                return off or chosen, [], close

            # Partial marker support (e.g. snRNA / single-marker dropout, no negative block):
            # trust the v10 model when mapped, and surface any alternative clean candidate.
            if prop_support >= 1 and (ontology_names is None or model_name in ontology_names):
                other_notes: list[str] = []
                if action == "replace" and check.get("name") and str(check["name"]) != model_name:
                    other_notes.append(f"check {check['name']}")
                return model_name, other_notes, close

            # Zero supporting markers for the proposed name: fall back to check's clean replacement
            # if there is uniquely one, otherwise escalate.
            if action == "replace" and check.get("name"):
                chosen = str(check["name"])
                specific = _marker_past_broad_type(
                    chosen, marker_name, ranking, species, dag, label_map
                )
                if specific:
                    return specific, [], close
                refined = _refine_parent_to_clean_marker(
                    chosen,
                    marker_name,
                    check,
                    close,
                    spoken,
                    ranking,
                    margin,
                    min_margin,
                    species,
                    dag,
                    label_map,
                )
                if refined:
                    return refined, [], close
                off = _marker_when_agreed_program_is_off(
                    chosen, marker_name, ranking, species, dag, label_map
                )
                return off or chosen, [], close
            return None, [], close
    items: list[tuple[str, str]] = [
        (key, str(spoken[key])) for key in ("marker", "name") if spoken[key]
    ]
    if not items:
        return None, [], close

    def accepted(value: str) -> bool:
        return ontology_names is None or value in ontology_names

    components = _components(items, species, dag, label_map)
    components.sort(key=len, reverse=True)
    marker_name = spoken["marker"]
    agreed = (
        components[0] if len(components) == 1 or len(components[0]) > len(components[1]) else None
    )
    pool = agreed if agreed is not None else items
    names = list(dict.fromkeys(value for _key, value in pool if accepted(value)))
    if not names:
        names = list(dict.fromkeys(value for _key, value in items if accepted(value)))
    if not names:
        if marker_labeled and spoken["marker"]:
            return spoken["marker"], _outside(components, spoken["marker"]), close
        return None, [], close
    scores = {value: _marker_score(value, ranking) for value in names}
    finest = _finest(names, species, dag, label_map)
    marker = spoken["marker"]
    if marker_labeled and marker is not None and marker in finest:
        chosen = marker
    elif any(score is not None for score in scores.values()):
        chosen = max(
            names,
            key=lambda value: (
                scores[value] is not None,
                scores[value] if scores[value] is not None else 0.0,
                value == marker,
                value,
            ),
        )
    elif len(names) == 1 and not any(
        row.get("name") == names[0] and row.get("eligible") is False for row in ranking or []
    ):
        chosen = names[0]
    else:
        return None, [], close
    refined = _keep_named_child(names, spoken, ranking, species, dag, label_map)
    if refined:
        logger.debug("rule keep_named_child: %s -> %s", chosen, refined)
        chosen = refined
    return chosen, _outside(components, chosen), close


# Parents that share genes with more specific types on other lineages.
_BROAD_TYPES = frozenset({"fibroblast", "smooth muscle cell", "macrophage", "monocyte"})


def _unique_specific_over_broad(
    ranking: list[dict] | None,
    check: dict[str, object],
    species: str | None,
    dag,
    label_map,
) -> str | None:
    """Return the sole program-specific non-broad clean candidate when all other clean candidates are non-specific.

    Covers two cases where a cautious model abstains on a clear specialized cluster:
    1) A single clean program-specific type (e.g. endothelial cell).
    2) One program-specific specialized type (e.g. osteoblast) alongside non-specific
       stromal/broad co-expression (e.g. fibroblast or myofibroblast collagens).
    True multi-lineage mixtures have either 0 or >=2 program-specific types and stay escalated.
    """
    del species, dag, label_map
    if not ranking:
        return None
    also_clean = check.get("also_clean")
    clean_names = [str(n) for n in also_clean] if isinstance(also_clean, (list, tuple)) else []
    if check.get("name") and str(check["name"]) not in clean_names:
        clean_names.append(str(check["name"]))
    if not clean_names:
        return None
    by_name = {str(row.get("name")): row for row in ranking if row.get("eligible") is not False}
    specific_non_broad = [
        n
        for n in clean_names
        if n not in _BROAD_TYPES and (by_name.get(n) or {}).get("program_specific") is True
    ]
    if len(specific_non_broad) != 1:
        return None
    winner = specific_non_broad[0]
    others = [n for n in clean_names if n != winner]
    if all((by_name.get(n) or {}).get("program_specific") is not True for n in others):
        return winner
    return None


def _marker_past_broad_type(label, marker, ranking, species, dag, label_map) -> str | None:
    """Replace a broad title with a program-specific descendant.

    The broad titles are fibroblast, smooth muscle cell, macrophage, and
    monocyte. A marker on another lineage does not replace the title.
    Another broad title does not either.
    """
    if not label or not marker or str(marker) == str(label):
        return None
    if str(label) not in _BROAD_TYPES or str(marker) in _BROAD_TYPES:
        return None
    if not any(
        row.get("name") == marker and row.get("program_specific") is True for row in ranking or []
    ):
        return None
    if _is_descendant(str(marker), str(label), species, dag, label_map):
        return str(marker)
    return None


def _refine_parent_to_clean_marker(
    label,
    marker,
    check: dict[str, object],
    close: bool,
    spoken: dict[str, str | None],
    ranking: list[dict] | None,
    margin: float | None,
    min_margin: float,
    species: str | None,
    dag,
    label_map,
) -> str | None:
    """Refine a check-accepted parent title to the clear, check-clean marker descendant."""
    if close or not label or not marker or str(marker) == str(label):
        return None
    also_clean = check.get("also_clean")
    clean_names = {str(n) for n in also_clean} if isinstance(also_clean, (list, tuple)) else set()
    if str(marker) not in clean_names:
        return None
    if not _is_descendant(str(marker), str(label), species, dag, label_map):
        return None
    if (
        _t_cell_if_both_arms(
            str(marker), spoken, ranking, margin, min_margin, species, dag, label_map
        )
        == "T cell"
    ):
        return None
    return str(marker)


def _marker_when_agreed_program_is_off(
    label, marker, ranking, species, dag, label_map
) -> str | None:
    """Use a specific marker on another lineage when the agreed program is off."""
    if not label or not marker or str(marker) == str(label):
        return None
    if _same_lineage(str(label), str(marker), species, dag, label_map):
        return None
    if not any(
        row.get("name") == marker and row.get("program_specific") is True for row in ranking or []
    ):
        return None
    agreed = next((row for row in ranking or [] if row.get("name") == label), None)
    if agreed is not None and agreed.get("program_on") is True:
        return None
    return str(marker)


_CD4 = "CD4-positive, alpha-beta T cell"


_CD8 = "CD8-positive, alpha-beta T cell"


_EFFECTOR_CD8 = {"effector memory CD8 T cell", "CD8 TEMRA cell"}


_MAIT_GENES = {"SLC4A10", "TRAV1-2", "Trav1"}


def _t_arm(name: str, species, dag, label_map) -> str | None:
    """Which of the two T-cell arms a name belongs to."""
    if name == _CD4 or _is_descendant(name, _CD4, species, dag, label_map):
        return "cd4"
    if name == _CD8 or _is_descendant(name, _CD8, species, dag, label_map):
        return "cd8"
    return None


def _t_cell_if_both_arms(
    chosen,
    spoken,
    ranking,
    margin,
    min_margin,
    species,
    dag,
    label_map,
) -> str | None:
    """Write T cell when the call touches both CD4 and CD8.

    A close runner-up counts. A distant runner-up does not. The child is the
    wrong call when the two arms disagree, and the parent stays in the lineage.
    """
    if not chosen or not species or dag is None or label_map is None:
        return None
    names = [str(chosen)]
    for key in ("marker", "name"):
        value = spoken.get(key)
        if value:
            names.append(str(value))
    if margin is not None and margin < min_margin:
        eligible = [
            row for row in ranking or [] if row.get("eligible") is not False and row.get("name")
        ]
        names.extend(str(row["name"]) for row in eligible[:2])
    arms = {_t_arm(name, species, dag, label_map) for name in names}
    arms.discard(None)
    if arms != {"cd4", "cd8"}:
        return None
    return "T cell"


def _mait_instead_of_effector_cd8(chosen, ranking) -> str | None:
    """Do not write effector-memory CD8 when a MAIT gene is enriched.

    Eligible MAIT keeps its own name. A blocked MAIT row still removes the
    effector-memory title and leaves T cell.
    """
    if chosen not in _EFFECTOR_CD8:
        return None
    for row in ranking or []:
        if row.get("name") != "MAIT cell":
            continue
        genes = set(row.get("lead_genes") or [])
        if not genes & _MAIT_GENES:
            continue
        if row.get("eligible") is False:
            return "T cell"
        return "MAIT cell"
    return None


# Parents whose generic panel (e.g. C1q/CD68 or collagen) can outscore a
# more specific descendant even when a model named that descendant and its
# own panel is detected. Each entry is (parent, allowed_children_or_None).
_NAMED_CHILD_RULES: tuple[tuple[str, frozenset[str] | None], ...] = (
    ("fibroblast", frozenset({"alveolar fibroblast"})),
    ("macrophage", None),
)


def _keep_named_child(names, spoken, ranking, species, dag, label_map) -> str | None:
    """Keep a model-named descendant of a broad parent when its own panel is on."""
    spoken_models = [name for name in (spoken.get("name"),) if name]
    for parent, allowed in _NAMED_CHILD_RULES:
        if parent not in names:
            continue
        children: list[str] = []
        for finer in spoken_models:
            if finer == parent or finer in children:
                continue
            if allowed is not None and (finer not in allowed or finer not in names):
                continue
            if not _is_descendant(finer, parent, species, dag, label_map):
                continue
            if not any(row.get("name") == finer and row.get("program_on") for row in ranking or []):
                continue
            children.append(finer)
        if len(children) == 1:
            return children[0]
    return None


_NK_SPECIFIC_MARKERS = frozenset({"Ncr1", "Klrb1c", "KLRF1", "NCAM1"})
# Ncr1 and KLRF1 mark NK cells. Mature NK T cells share Klrb1c, Nkg7, and CD3.
_NK_EXCLUSIVE = frozenset({"Ncr1", "NCR1", "KLRF1"})
# Genes that separate a mature neutrophil from the immature bone-marrow stage.
_MATURE_NEUTROPHIL = frozenset({"Retnlg", "Ly6g", "FCGR3B", "CXCR2"})


def _mature_nkt_intersection(name: str | None, ranking: list[dict] | None) -> bool:
    """True when the name is a specific mature NK T cell and NK-exclusive genes are absent.

    T and NK programs are both on in that cell. Ncr1 or KLRF1 on the NK panel
    is a separate NK program, so the cluster stays a mixture. Missing NK
    ``lead_genes`` also stays a mixture.
    """
    if name != "mature NK T cell":
        return False
    by_name = {str(row.get("name")): row for row in ranking or [] if row.get("name")}
    nkt = by_name.get("mature NK T cell")
    nk = by_name.get("NK cell")
    if nkt is None or nk is None or nkt.get("program_specific") is not True:
        return False
    if "lead_genes" not in nk:
        return False
    leads = {str(gene) for gene in (nk.get("lead_genes") or ())}
    return not (leads & _NK_EXCLUSIVE)


def _nkt_name_rejected(check: dict[str, object] | None) -> bool:
    """True when the check rule blocked the name with a severe negative or absent markers."""
    if check is None:
        return False
    if check.get("reason") == "absent":
        return True
    if str(check.get("reason") or "") != "conflict":
        return False
    return check.get("severe_negative", True) is not False


def _immature_neutrophil_over_mature(ranking: list[dict] | None) -> str | None:
    """Write immature neutrophil when its panel is specific and mature genes are absent.

    ``lead_genes`` holds positives with log fold-change at least 1. Retnlg, Ly6g,
    FCGR3B, or CXCR2 in the neutrophil leads keeps the parent call unresolved.
    """
    by_name = {str(row.get("name")): row for row in ranking or [] if row.get("name")}
    child = by_name.get("immature neutrophil")
    parent = by_name.get("neutrophil")
    if child is None or parent is None:
        return None
    if child.get("eligible") is False or child.get("program_specific") is not True:
        return None
    if "lead_genes" not in parent:
        return None
    leads = {str(gene) for gene in (parent.get("lead_genes") or ())}
    if leads & _MATURE_NEUTROPHIL:
        return None
    return "immature neutrophil"


def cytotoxic_mixture(ranking: list[dict] | None) -> bool:
    """NK and T are each enriched against the other cells in this cluster.

    Detection is not enough. Blood NK cells can carry CD3 because T cells
    dominate the sample. A title is withheld so the cluster can be split.
    A top-ranked mature NK T cell whose own panel is specific is that cell
    type, so the same two programs do not block it.

    Also catches partial T+NK mixtures (e.g. 60% T + 40% NK) where one
    program is ``program_specific`` with presence below 75% and the other
    has at least two enriched lead markers.
    """
    rows = [row for row in ranking or [] if row.get("name")]
    if rows:
        top = rows[0]
        if str(top.get("name")) == "mature NK T cell" and top.get("program_specific"):
            return False
    by_name = {str(row.get("name")): row for row in rows}
    nk = by_name.get("NK cell")
    tcell = by_name.get("T cell")
    if nk is None or tcell is None:
        return False
    if nk.get("program_specific") and tcell.get("program_specific"):
        return True
    nk_lead = [str(g) for g in (nk.get("lead_genes") or ())]
    t_lead = [str(g) for g in (tcell.get("lead_genes") or ())]
    nk_pres = float(nk.get("presence") or 0.0)
    t_pres = float(tcell.get("presence") or 0.0)
    if (
        tcell.get("program_specific")
        and t_pres < 0.75
        and len(nk_lead) >= 2
        and (nk_pres >= 0.30 or any(g in _NK_SPECIFIC_MARKERS for g in nk_lead))
    ):
        return True
    if nk.get("program_specific") and nk_pres < 0.75 and len(t_lead) >= 2 and t_pres >= 0.25:
        return True
    return False


def _components(
    items: list[tuple[str, str]], species, dag, label_map
) -> list[list[tuple[str, str]]]:
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(items)):
        for right in range(left + 1, len(items)):
            if _same_lineage(items[left][1], items[right][1], species, dag, label_map):
                parent[find(right)] = find(left)
    groups: dict[int, list[tuple[str, str]]] = {}
    for index, item in enumerate(items):
        groups.setdefault(find(index), []).append(item)
    return list(groups.values())


def _check_agreed(record: dict) -> bool:
    for item in record.get("rounds") or []:
        if item.get("step") == "check" and item.get("action") == "agree":
            return True
    return False


_DICT_PARENTS: dict[str, dict[str, str]] = {}


def _dictionary_parents(species: str | None) -> dict[str, str]:
    if not species:
        return {}
    key = species.casefold()
    cached = _DICT_PARENTS.get(key)
    if cached is None:
        from ..markers import load_entries

        cached = {
            entry.cell_type: entry.parent
            for entry in load_entries()
            if entry.species.casefold() == key and entry.parent
        }
        _DICT_PARENTS[key] = cached
    return cached


def _dict_is_descendant(finer: str, coarser: str, species: str | None) -> bool:
    if not finer or not coarser or finer == coarser:
        return False
    parents = _dictionary_parents(species)
    current = parents.get(finer)
    seen: set[str] = {finer}
    while current and current not in seen:
        if current == coarser:
            return True
        seen.add(current)
        current = parents.get(current)
    return False


def _dict_siblings(left: str, right: str, species: str | None) -> bool:
    if not left or not right or left == right:
        return False
    parents = _dictionary_parents(species)
    parent = parents.get(left)
    return bool(parent) and parent == parents.get(right)


def _split_against(name: str, candidate: str, record: dict, species, dag, label_map) -> bool:
    """True when ``candidate`` is outside the lineage of ``name``.

    After check accepts ``name``, a sibling stays in the same cluster.
    """
    if not candidate or _same_lineage(name, candidate, species, dag, label_map):
        return False
    if not _check_agreed(record):
        return True
    if _dict_siblings(name, candidate, species):
        return False
    if not species or dag is None or label_map is None:
        return True
    from ..granularity.relations import relation

    return relation(name, candidate, species, dag, label_map, formal=False)["relation"] != "sibling"


def _same_lineage(left: str, right: str, species, dag, label_map) -> bool:
    if left == right:
        return True
    if _dict_is_descendant(left, right, species) or _dict_is_descendant(right, left, species):
        return True
    if not species or dag is None or label_map is None:
        return False
    from ..granularity.relations import relation

    found = relation(left, right, species, dag, label_map, formal=False)
    return found["relation"] in _LINEAGE


def _finest(names: list[str], species, dag, label_map) -> list[str]:
    kept: list[str] = []
    for name in names:
        if any(
            other != name and _is_descendant(other, name, species, dag, label_map)
            for other in names
        ):
            continue
        kept.append(name)
    return kept


def _is_descendant(finer: str, coarser: str, species, dag, label_map) -> bool:
    if _dict_is_descendant(finer, coarser, species):
        return True
    if not species or dag is None or label_map is None:
        return False
    from ..granularity.relations import relation

    return (
        relation(finer, coarser, species, dag, label_map, formal=False)["relation"] == "descendant"
    )


def _marker_score(name: str, ranking: list[dict] | None) -> float | None:
    for row in ranking or []:
        if row.get("name") == name:
            # A T-cell name with no receptor gene keeps its score for inspection
            # and cannot win on it.
            if row.get("eligible") is False:
                return None
            return float(row["score"])
    return None


def _program_hold(record, cells, species, dag, label_map) -> dict[str, object] | None:
    """Apply the platelet and mixed-program rules when no model call settled the cluster."""
    if record.get("status") != "label" or dag is None or label_map is None:
        return None
    ranking = [dict(row) for row in record.get("ranking") or []]
    label = str(record["cell_type"]) if record.get("cell_type") else None
    if (
        cells is not None
        and cells < MIN_SUBCLUSTER_CELLS
        and _mixed_programs(ranking, species, dag, label_map)
    ):
        return {
            "written_label": None,
            "hint": _program_hint(ranking, species, dag, label_map),
            "final_status": "review",
            "final_reason": "mixed_programs",
            "arbitration": True,
        }
    leukocyte = _monocyte_over_platelet(label, ranking, species, dag, label_map)
    if leukocyte and leukocyte != label:
        return {
            "written_label": leukocyte,
            "hint": f"conflict: marker {label}",
            "final_status": "named",
            "final_reason": "evidence_conflict",
            "arbitration": True,
        }
    return None


def _monocyte_over_platelet(chosen, ranking, species, dag, label_map) -> str | None:
    """Platelet RNA on a monocyte program is an aggregate, not a platelet cluster."""
    if chosen not in {"platelet", "megakaryocyte"} or dag is None or label_map is None:
        return None
    best_name = None
    best_score = None
    for row in ranking or []:
        if not row.get("program_on"):
            continue
        name = str(row["name"])
        if not _same_lineage(name, "monocyte", species, dag, label_map):
            continue
        score = float(row["score"])
        if best_score is None or score > best_score:
            best_name = name
            best_score = score
    return best_name


def _detected_programs(ranking, species, dag, label_map) -> list[tuple[str, float]]:
    """Ontology programs whose positive panel is on, highest score first."""
    if dag is None or label_map is None:
        return []
    found: list[tuple[str, float]] = []
    seen: set[str] = set()
    for row in ranking or []:
        name = row.get("name")
        if row.get("eligible") is False or not name or not row.get("program_on") or name in seen:
            continue
        entry = label_map.lookup(str(name), species, formal=False)
        if entry is None or not entry.cl_id:
            continue
        seen.add(str(name))
        found.append((str(name), float(row["score"])))
    found.sort(key=lambda item: (-item[1], item[0]))
    return found


def _row_support(row: dict) -> str:
    """specific, detected, absent, or unknown for one ranking row."""
    if row.get("program_specific") is True:
        return "specific"
    if row.get("program_on") is True:
        return "detected"
    judged = "program_on" in row or "program_specific" in row
    if not judged:
        return "unknown"
    # One positive gene cannot satisfy program_detected. Do not treat that
    # as proof that the dictionary has no matching cell.
    count = row.get("n_positive")
    if count is not None and int(count) < 2:
        return "unknown"
    return "absent"


def _dictionary_gap(ranking) -> bool:
    """True when every judged panel is absent from the majority of the cluster."""
    supports = [_row_support(row) for row in ranking or []]
    if any(item in {"specific", "detected"} for item in supports):
        return False
    return any(item == "absent" for item in supports)


def _label_is_specific(label, ranking) -> bool:
    return any(
        row.get("name") == label and row.get("program_specific") is True for row in ranking or []
    )


def _keep_gap_name(record: dict, label: str, unexplained) -> None:
    """Keep ``label`` and list genes the dictionary did not cover."""
    record["written_label"] = label
    note = _unexplained_hint(unexplained)
    previous = record.get("hint")
    if previous and note not in str(previous):
        record["hint"] = f"{previous}; {note}"
    elif not previous:
        record["hint"] = note


def _marker_call(record: dict) -> str | None:
    saved = record.get("marker_name")
    if saved:
        return str(saved)
    if record.get("status") == "label" and record.get("cell_type"):
        return str(record["cell_type"])
    return None


def _name_and_marker_name(record: dict, species, dag, label_map) -> str | None:
    """Finer name when the name model and the marker score are one lineage."""
    name = _proposal_name(record, "name")
    marker = _marker_call(record)
    if not name or not marker:
        return None
    if name != marker and not _same_lineage(name, marker, species, dag, label_map):
        return None
    chosen = name
    if marker != chosen and _is_descendant(marker, chosen, species, dag, label_map):
        chosen = marker
    return chosen


def _unexplained_hint(genes) -> str:
    names = [str(gene) for gene in genes or [] if str(gene)]
    if not names:
        return "no candidate marker is in the majority of this cluster"
    return "unexplained: " + ", ".join(names[:10])


# Identity genes the endothelial panel can miss, and the pericyte program.
# Collagen is shared and is not read as either program.
_ENDO_GENES = frozenset({"emcn", "gng11", "pecam1", "cdh5", "kdr", "cldn5", "flt1"})


_PERI_GENES = frozenset({"rgs5", "pdgfrb", "kcnj8", "abcc9"})


def _prefer_endothelial(record: dict, unexplained) -> bool:
    """Endothelial cell when pericyte is the other call and only endothelium is enriched."""
    names = {str(item.get("name")) for item in record.get("proposals") or [] if item.get("name")}
    label = record.get("written_label")
    if label:
        names.add(str(label))
    if "endothelial cell" not in names or "pericyte" not in names:
        return False
    genes = {str(gene).casefold() for gene in unexplained or []}
    if not genes & _ENDO_GENES:
        return False
    return not genes & _PERI_GENES


def _guard_written_label(record: dict, *, species=None, dag=None, label_map=None) -> bool:
    """Keep a weak agreement and withhold a name the dictionary does not detect.

    ``evidence_agreement`` that is not program-specific stays written. The
    hint is ``weak agreement on {label}``. When no candidate panel is detected
    in the majority, the name is removed and the hint lists the unexplained
    genes. A name the check rule accepted stays, and those genes are still
    listed. The name also stays when the name model and the marker score are one
    lineage. The hint still lists those genes, and the reason is
    ``model_agreement``.
    Endothelial cell stays written when the other call is pericyte and the
    enriched genes support endothelium. A one-gene panel cannot be specific,
    so that agreement is left unchanged. Presence is not read here. Returns
    True when the name was removed.
    """
    if record.get("final_status") != "named" or not record.get("written_label"):
        return False
    reason = record.get("final_reason")
    if reason in {"subcluster_labels", "near_clear_cluster"}:
        return False
    ranking = record.get("ranking")
    evidence = record.get("evidence") or {}
    unexplained = evidence.get("de_not_in_markers") if isinstance(evidence, dict) else None
    label = str(record["written_label"])
    if _dictionary_gap(ranking):
        checked = _checked_name(record)
        if checked and _same_lineage(checked, label, species, dag, label_map):
            _keep_gap_name(record, label, unexplained)
            return False
        paired = _name_and_marker_name(record, species, dag, label_map)
        if paired and _same_lineage(paired, label, species, dag, label_map):
            _keep_gap_name(record, paired, unexplained)
            record["final_status"] = "review"
            record["final_reason"] = "model_agreement"
            record["arbitration"] = True
            return False
        if _prefer_endothelial(record, unexplained):
            record["written_label"] = "endothelial cell"
            record["hint"] = "endothelial cell rather than pericyte"
            record["final_status"] = "review"
            record["final_reason"] = "endothelial_not_pericyte"
            record["arbitration"] = True
            return False
        record["written_label"] = None
        record["hint"] = _unexplained_hint(unexplained)
        record["final_status"] = "out_of_dictionary"
        record["final_reason"] = "out_of_dictionary"
        record["arbitration"] = True
        return True
    if reason == "evidence_agreement" and not _label_is_specific(label, ranking):
        row = next((item for item in ranking or [] if item.get("name") == label), None)
        count = None if row is None else row.get("n_positive")
        # One positive gene is never program_specific. Leave that agreement as it is.
        if count is not None and int(count) < 2:
            return False
        record["hint"] = f"weak agreement on {label}"
        record["final_status"] = "review"
        record["final_reason"] = "weak_agreement"
        record["arbitration"] = True
        return False
    return False


def _sync_guard(record: dict, resolved: dict, *, species=None, dag=None, label_map=None) -> None:
    before = record.get("written_label")
    removed = _guard_written_label(record, species=species, dag=dag, label_map=label_map)
    cluster = str(record.get("cluster") or "")
    mapping = resolved.get(cluster)
    if not cluster or (mapping and set(mapping) != {cluster}):
        return
    if removed or not record.get("written_label"):
        if mapping:
            resolved.pop(cluster, None)
        return
    if record.get("written_label") != before:
        resolved[cluster] = {cluster: str(record["written_label"])}


def _marker_judgment(record: dict) -> str | None:
    """One line for a subcluster: the written name, or the programs that are on."""
    ranked = [
        row
        for row in record.get("ranking") or []
        if row.get("eligible") is not False and _row_support(row) in {"specific", "detected"}
    ]
    ranked.sort(key=lambda row: _row_support(row) != "specific")
    bits = [f"{row.get('name')} {_row_support(row)}" for row in ranked[:4]]
    named = record.get("status") == "label" and bool(record.get("cell_type"))
    label = str(record["cell_type"]) if named else None
    if label and bits:
        return f"Judgment: {label} ({'; '.join(bits)})."
    if label:
        return f"Judgment: {label}."
    if bits:
        return "Judgment: " + "; ".join(bits) + ". No single name."
    return None


def _program_hint(ranking, species, dag, label_map) -> str:
    names = [name for name, _score in _detected_programs(ranking, species, dag, label_map)]
    return "cell programs: " + ", ".join(names)


def _mixed_programs(ranking, species, dag, label_map) -> bool:
    """Two ontology lineages each have a detected positive program."""
    found = _detected_programs(ranking, species, dag, label_map)
    if len(found) < 2:
        return False
    groups = _components([("marker", name) for name, _score in found], species, dag, label_map)
    return len(groups) >= 2


def _outside(components: list[list[tuple[str, str]]], chosen: str) -> list[str]:
    home = next((group for group in components if any(name == chosen for _key, name in group)), [])
    home_keys = {key for key, _name in home}
    spoken = {key: name for group in components for key, name in group}
    return [
        f"{title} {spoken[key]}"
        for title, key in _SOURCE_TITLES
        if key in spoken and key not in home_keys
    ]


def _model_name(record: dict, step: str):
    for item in record.get("rounds") or []:
        if item.get("step") != step:
            continue
        if item.get("status") == "failed":
            return "failed"
        names = item.get("names") or []
        if names:
            return names[0]
        return item.get("action") or item.get("status")
    return None


def _ontology_note(label_map, label: object, species: str | None) -> dict[str, object] | None:
    """Exact map row for a written label. Unreviewed ids stay pending."""
    if label is None or label_map is None:
        return None
    entry = label_map.lookup(str(label), species)
    if entry is None or not entry.cl_id:
        return {"status": "unmapped"}
    return {
        "cl_id": entry.cl_id,
        "cl_label": entry.cl_label,
        "match": entry.match,
        "status": entry.status,
        "pending": entry.status != "reviewed",
    }


def _also_clean(record: dict) -> list[str]:
    """Other candidates the check rule found supported."""
    for item in record.get("rounds") or []:
        if item.get("step") == "check":
            return [str(name) for name in item.get("also_clean") or []]
    return []


def _checked_name(record: dict) -> str | None:
    """Name kept or chosen by the check rule, when that rule ran."""
    saved = record.get("check_name")
    if saved:
        return str(saved)
    for item in record.get("rounds") or []:
        if item.get("step") != "check" or item.get("action") not in {"agree", "replace"}:
            continue
        names = item.get("names") or []
        if names:
            return str(names[0])
    for item in record.get("proposals") or []:
        if item.get("source") == "check" and item.get("name"):
            return str(item["name"])
    return None


def _proposal_name(record: dict, step: str):
    """Name from one model. ``rounds`` is the run record. ``proposals`` is the settlement."""
    if record.get("rounds"):
        value = _model_name(record, step)
        if value in (None, "escalate", "failed"):
            return None
        return str(value)
    for item in record.get("proposals") or []:
        if item.get("source") != step:
            continue
        name = item.get("name")
        if name in (None, "escalate", "failed"):
            return None
        return str(name)
    return None


def _specific_marker_against_absent_program(record: dict, marker, label: str) -> bool:
    """True when the marker program is specific and the written program is off."""
    if not marker:
        return False
    ranking = record.get("ranking") or []
    marker_row = next((row for row in ranking if row.get("name") == marker), None)
    label_row = next((row for row in ranking if row.get("name") == label), None)
    if marker_row is None or marker_row.get("program_specific") is not True:
        return False
    return label_row is None or label_row.get("program_on") is not True


def _flag_labels_without_markers(
    records: list[dict],
    resolved: dict,
    marker_status: dict,
    by_parent: dict,
    *,
    species: str | None = None,
    dag=None,
    label_map=None,
    rejected: set[str] | None = None,
) -> bool:
    """Flag a written name when none of its cited markers passed.

    The name stays written and the record keeps a hint, so it is still queued
    for review. A marker call replaces it when that call passed, or once when
    it has not been checked, unless the check rule already accepted the written
    lineage. Agreement yields when the other marker program is
    specific and the agreed program is not on. A marker call that already
    failed is not tried again. Returns True when a name was replaced.
    """
    blocked = {
        name
        for name, status in marker_status.items()
        if status == "no_marker_passed_expression_check"
    }
    failed = set(blocked if rejected is None else rejected)
    if not blocked:
        return False
    changed = False
    for record in records:
        label = record.get("written_label")
        cluster = str(record["cluster"])
        mapping = resolved.get(cluster)
        if mapping and set(mapping) != {cluster}:
            missed = {unit for unit, name in mapping.items() if name in blocked}
            if not missed:
                continue
            for child in by_parent.get(cluster, []):
                if str(child["cluster"]) in missed:
                    child["final_reason"] = "no_marker_passed"
                    child["hint"] = "no marker passed"
            record["hint"] = "one or more subclusters have no marker that passed validation"
            continue
        if label not in blocked or mapping != {cluster: label}:
            continue
        marker = record.get("cell_type") if record.get("status") == "label" else None
        marker_passed = bool(marker) and marker_status.get(marker) == "selected"
        marker_untried = bool(marker) and marker not in marker_status and marker not in failed
        checked = _checked_name(record)
        checked_on_label = checked is not None and _same_lineage(
            checked, str(label), species, dag, label_map
        )
        program_yields = _specific_marker_against_absent_program(record, marker, str(label))
        if (
            marker
            and marker != label
            and (marker_passed or marker_untried)
            and not (checked_on_label and not program_yields)
        ):
            changed = True
            record["written_label"] = marker
            record["final_status"] = "named"
            record["final_reason"] = "marker_rule"
            record["hint"] = None
            resolved[cluster] = {cluster: str(marker)}
            _sync_guard(record, resolved, species=species, dag=dag, label_map=label_map)
            continue
        if record.get("final_reason") == "no_marker_passed":
            _sync_guard(record, resolved, species=species, dag=dag, label_map=label_map)
            continue
        record["final_status"] = "named"
        record["final_reason"] = "no_marker_passed"
        hint = record.get("hint")
        record["hint"] = "no marker passed" if not hint else f"{hint}; no marker passed"
        _sync_guard(record, resolved, species=species, dag=dag, label_map=label_map)
    return changed
