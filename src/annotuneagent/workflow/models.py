# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Name-model endpoints, local llama-server startup, and per-cluster model execution."""

from __future__ import annotations

import http.client
import logging
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .. import decide as _decide
from ..decide import (
    DEFAULT_ABSTAIN_THRESHOLD,
    SYSTEM_NAME,
    Decision,
    action_logit_margin,
    apply_abstain_threshold,
    check_proposal,
    cluster_payload,
    hit_names,
    name_grammar,
    parse_decision,
    wilcoxon_order,
)
from ..evidence import cluster_mask, marker_statistics, resolve_gene_aliases
from ..hypotheses import Hypothesis
from ..local_lora import complete as _ORIGINAL_COMPLETE
from .rules import _lineage_resources, settle_cluster
from .subcluster import _annotate, _in_matrix, _retest_hypotheses, kept_names

logger = logging.getLogger(__name__)


def _wf():
    return sys.modules["annotuneagent.workflow"]


@dataclass(frozen=True)
class TaskEndpoint:
    """One name model endpoint. ``ask`` overrides HTTP and local weights. ``system`` overrides the task prompt."""

    url: str | None = None
    adapter: str | None = None
    system: str = ""
    ask: Callable | None = None
    maxlen: int | None = None
    base: str = ""
    tokenizer: str | None = None
    server: str | None = None
    abstain_threshold: float | None = DEFAULT_ABSTAIN_THRESHOLD


@dataclass(frozen=True)
class ModelChain:
    name: TaskEndpoint


def _renders_with_tokenizer(models: ModelChain) -> bool:
    """True when this run will render a prompt with the packaged tokenizer.

    ``ask`` answers in process. A replaced ``fetch_*`` or ``complete`` is a
    stub and does not render, so it does not need the tokenizer stack.
    """
    from .. import local_lora

    pairs = ((models.name, _wf().fetch_name, _decide.fetch_name),)
    for endpoint, current, original in pairs:
        if endpoint.ask is not None:
            continue
        if endpoint.adapter or (endpoint.base and not endpoint.url):
            if local_lora.complete is _ORIGINAL_COMPLETE:
                return True
        elif endpoint.url and current is original:
            return True
    return False


def _require_model_imports(models: ModelChain) -> None:
    """Model calls render the chat template locally. Check that before any scoring."""
    if not _renders_with_tokenizer(models):
        return
    import importlib.util

    missing = [
        name for name in ("transformers", "jinja2") if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise ImportError(
            f"model calls need {', '.join(missing)}; run: pip install 'annotuneagent[models]'"
        )


def _failure_text(exc: BaseException) -> str:
    if type(exc).__name__ == "OutOfMemoryError":
        return "OutOfMemoryError"
    return str(exc)


def _is_runtime_failure(exc: BaseException) -> bool:
    return isinstance(exc, (OSError, ValueError, RuntimeError, http.client.HTTPException))


def _declared_genes(hypotheses: list[Hypothesis], present: set[str]) -> list[str]:
    declared = list(
        dict.fromkeys(
            gene for item in hypotheses for gene in (*item.positive, *item.support, *item.negative)
        )
    )
    resolved = resolve_gene_aliases(declared, present)
    return list(dict.fromkeys(resolved.values()))


def _check_measurements(
    adata,
    masks: list[Any],
    genes: list[str],
) -> list[dict[str, dict[str, float | str]]]:
    """Marker measurements using the same pseudocount=1 logFC as evidence scoring."""
    stats = marker_statistics(adata, masks, genes)
    out: list[dict[str, dict[str, float | str]]] = []
    for cluster_stats in stats:
        out.append(
            {
                gene: {
                    "gene": gene,
                    "logfc": float(row[4]),
                    "pct_in": float(row[0]),
                    "pct_out": float(row[1]),
                }
                for gene, row in cluster_stats.items()
            }
        )
    return out


def _open_local(models: ModelChain) -> bool:
    """Start llama-server for the name GGUF."""
    name = models.name
    if name.ask is not None and (name.adapter or name.base):
        raise ValueError("local adapters cannot be combined with ask callbacks")
    if name.url:
        return False
    if not name.adapter and not name.base:
        return False
    from ..local_lora import open_adapters, packaged_tokenizer

    base = name.base
    if not str(base).endswith(".gguf"):
        raise ValueError("local adapters require a GGUF --base")
    kwargs = {"url": name.server} if name.server else {}
    adapters = {"name": name.adapter} if name.adapter else {}
    open_adapters(
        adapters,
        gguf=base,
        tokenizer=name.tokenizer or packaged_tokenizer(),
        ctx=_task_maxlen(name, "name"),
        **kwargs,
    )
    return True


def _model_workers() -> int:
    raw = os.environ.get("ANNOTUNE_MODEL_WORKERS", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _run_models(
    adata,
    cluster_key: str,
    models: ModelChain,
    records: list[dict],
    kept: list[Hypothesis],
    pool: list[Hypothesis],
    resolved: dict,
    arbitration: list[str],
    *,
    species: str,
    tissue: str,
    stage: str,
    source: str | None,
    donor: str | None,
    model_clusters,
    min_margin: float,
    targeted_panel: bool = False,
) -> list[Hypothesis]:
    """Score model replies. A retest adds types for that cluster only."""
    chosen = None if model_clusters is None else {str(item) for item in model_clusters}
    found: list[Hypothesis] = []
    dag, label_map, known_names = _lineage_resources(species or None)
    try:
        tables = wilcoxon_order(adata, cluster_key)
    except ValueError:
        # No cluster can be tested. Each model call then fails on its own record.
        tables = {}
    selected: list[tuple[int, str, dict[str, object]]] = []
    for index, record in enumerate(records):
        cluster = str(record["cluster"])
        if chosen is not None and cluster not in chosen:
            continue
        payload = cluster_payload(
            adata,
            cluster_key,
            cluster,
            kept,
            species=species,
            tissue=tissue,
            stage=stage,
            source=source,
            donor=donor,
            tables=tables,
        )
        if "marker" in payload:
            raise RuntimeError("model payload must not contain a marker field")
        selected.append((index, cluster, payload))

    workers = min(_model_workers(), max(1, len(selected)))
    invoked: dict[int, tuple[Decision | None, Exception | None]] = {}
    if workers > 1:
        if _renders_with_tokenizer(models):
            from ..local_lora import load_tokenizer, runtime_tokenizer

            load_tokenizer(models.name.tokenizer or runtime_tokenizer())
        with ThreadPoolExecutor(max_workers=workers) as pool_exec:
            futures = {
                index: pool_exec.submit(
                    _invoke,
                    models.name,
                    payload,
                    _wf().fetch_name,
                    _parse_name,
                    SYSTEM_NAME,
                    "name",
                )
                for index, _cluster, payload in selected
            }
            for index, future in futures.items():
                invoked[index] = future.result()

    present_genes = set(map(str, adata.var_names))
    base_genes = _declared_genes(kept, present_genes)
    base_measurements: dict[str, dict[str, dict[str, float | str]]] = {}
    valid_clusters: list[str] = []
    valid_masks: list[Any] = []
    for _index, cluster, _payload in selected:
        mask = cluster_mask(adata, cluster_key, cluster)
        count = int(mask.sum())
        if 0 < count < adata.n_obs:
            valid_clusters.append(cluster)
            valid_masks.append(mask)
    if valid_masks:
        for cluster, measured in zip(
            valid_clusters,
            _check_measurements(adata, valid_masks, base_genes),
            strict=True,
        ):
            base_measurements[cluster] = measured

    for index, cluster, payload in selected:
        record = records[index]
        logger.info("run  models  cluster %s ...", cluster)
        model_started = time.perf_counter()
        rounds: list[dict[str, object]] = []
        if index in invoked:
            decision, name_error = invoked[index]
        else:
            decision, name_error = _invoke(
                models.name, payload, _wf().fetch_name, _parse_name, SYSTEM_NAME, "name"
            )
        name: str | None = None
        if name_error is not None:
            record["model_error"] = str(name_error)
            rounds.append({"step": "name", "status": "failed", "error": str(name_error)})
        else:
            name = decision.names[0] if decision is not None and decision.names else None
            rounds.append(
                {
                    "step": "name",
                    "action": None if decision is None else decision.action,
                    "names": [] if decision is None else list(decision.names),
                }
            )
        measurements = dict(base_measurements[cluster]) if cluster in base_measurements else None
        added: list[Hypothesis] = []
        if name is not None and record.get("status") != "label":
            proposal = Decision("retest", (name,))
            added = _retest_hypotheses(proposal, pool, set(kept_names(kept)))
            added, _ = _in_matrix(added, present_genes)
            if added:
                found.extend(added)
                updated = _annotate(
                    adata,
                    cluster_key,
                    [*kept, *added],
                    min_margin,
                    clusters=[cluster],
                    targeted_panel=targeted_panel,
                )[0]
                # The vote views were recorded on the record this one replaces.
                for field in ("votes", "vote_label", "escalate"):
                    if field in record:
                        updated[field] = record[field]
                records[index] = updated
                record = updated
                if record.get("status") == "label":
                    resolved[cluster] = {cluster: str(record["cell_type"])}
                if measurements is not None:
                    extra_genes = [
                        gene
                        for gene in _declared_genes(added, present_genes)
                        if gene not in measurements
                    ]
                    if extra_genes:
                        mask = cluster_mask(adata, cluster_key, cluster)
                        measurements.update(_check_measurements(adata, [mask], extra_genes)[0])
        ranking = [dict(row) for row in record.get("ranking") or []]
        open_rows = [row for row in ranking if row.get("eligible") is not False]
        top = str(open_rows[0]["name"]) if open_rows else None
        labeled = bool(
            record.get("status") == "label"
            and record.get("cell_type")
            and top == str(record["cell_type"])
        )
        if top is None and record.get("status") == "label" and record.get("cell_type"):
            blocked = any(
                str(row.get("name")) == str(record["cell_type"]) and row.get("eligible") is False
                for row in ranking
            )
            if not blocked:
                top = str(record["cell_type"])
                labeled = True
        unexplained = list((record.get("evidence") or {}).get("de_not_in_markers") or [])
        checked: dict[str, Any]
        if measurements is None:
            checked = {"action": "escalate", "name": None, "reason": "no_measurements"}
        else:
            checked = check_proposal(name, [*kept, *added], measurements)
        also_clean = checked.get("also_clean")
        rounds.append(
            {
                "step": "check",
                "action": checked["action"],
                "names": [] if not checked.get("name") else [checked["name"]],
                "reason": checked["reason"],
                "also_clean": list(also_clean) if isinstance(also_clean, (list, tuple)) else [],
            }
        )
        settled = settle_cluster(
            marker=top,
            name=name,
            check=checked,
            added=[item.name for item in added],
            cells=int(cluster_mask(adata, cluster_key, cluster).sum()),
            failed=name_error is not None,
            ontology_names=known_names,
            species=species or None,
            ranking=ranking,
            margin=None if record.get("margin") is None else float(record["margin"]),
            marker_labeled=labeled,
            min_margin=min_margin,
            dag=dag,
            label_map=label_map,
            unexplained=unexplained,
        )
        if settled["written_label"]:
            resolved[cluster] = {cluster: str(settled["written_label"])}
        elif settled["final_reason"] == "cytotoxic_mixture":
            mapping = resolved.get(cluster) or {}
            if mapping and set(mapping) != {cluster}:
                settled = {
                    **settled,
                    "written_label": None,
                    "arbitration": False,
                    "final_status": "named",
                    "final_reason": "subcluster_labels",
                }
            else:
                resolved.pop(cluster, None)
        elif settled["final_reason"] == "mixed_programs":
            resolved.pop(cluster, None)
        else:
            mapping = resolved.get(cluster) or {}
            if mapping and set(mapping) != {cluster}:
                settled = {
                    **settled,
                    "written_label": None,
                    "hint": None,
                    "arbitration": False,
                    "final_status": "named",
                    "final_reason": "subcluster_labels",
                }
            else:
                resolved.pop(cluster, None)
        record["rounds"] = rounds
        record["proposals"] = settled["proposals"]
        record["added"] = settled["added"]
        record["written_label"] = settled["written_label"]
        record["hint"] = settled["hint"]
        record["arbitration"] = settled["arbitration"]
        record["final_status"] = settled["final_status"]
        record["final_reason"] = settled["final_reason"]
        if settled["arbitration"]:
            arbitration.append(cluster)
        written = settled.get("written_label") or "no label"
        logger.info(
            "run  models  cluster %s  %.1fs  %s",
            cluster,
            time.perf_counter() - model_started,
            written,
        )
    return found


def _task_maxlen(endpoint: TaskEndpoint, _task: str = "name") -> int:
    if endpoint.maxlen is not None:
        return endpoint.maxlen
    return 3072


def _invoke(endpoint: TaskEndpoint, payload: dict, fetch, parse, system: str, task: str):
    """Ask one task. ``fetch(url, payload)`` serves a URL. ``parse(text, payload)`` reads local text."""
    try:
        if endpoint.ask is not None:
            return endpoint.ask(payload), None
        limit = _task_maxlen(endpoint, task)
        if endpoint.adapter or (endpoint.base and not endpoint.url):
            from ..local_lora import complete, last_call

            grammar = name_grammar(hit_names(payload)) if isinstance(payload, dict) else None
            text = complete(
                task,
                endpoint.system or system,
                payload,
                maxlen=limit,
                grammar=grammar,
                n_probs=5,
            )
            parsed = parse(text, payload)
            if isinstance(parsed, Decision):
                margin = action_logit_margin(last_call().get("completion_probabilities"))
                parsed = apply_abstain_threshold(parsed, margin, endpoint.abstain_threshold)
            return parsed, None
        if endpoint.url:
            extra: dict[str, Any] = {
                "maxlen": limit,
                "tokenizer": endpoint.tokenizer,
                "system": endpoint.system or system,
                "abstain_threshold": endpoint.abstain_threshold,
            }
            return fetch(endpoint.url, payload, **extra), None
        raise ValueError("task needs a url, an adapter, or an ask function")
    except Exception as exc:
        if _is_runtime_failure(exc):
            return None, exc
        raise


def _parse_name(text: str, payload: dict):
    return parse_decision(text, hit_names(payload))
