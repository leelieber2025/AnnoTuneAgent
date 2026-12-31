# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Name-model endpoints, local llama-server startup, and per-cluster model execution."""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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
from ..local_lora import ServerError
from ..local_lora import complete as _ORIGINAL_COMPLETE
from ..markers import parents_for
from .explain import short_error
from .rules import _lineage_resources, settle_cluster
from .subcluster import _annotate, _in_matrix, _retest_hypotheses, kept_names

logger = logging.getLogger(__name__)


def _wf():
    return sys.modules["annotuneagent.workflow"]


ABSTAIN_POLICIES = ("blank", "agree", "marker", "parent")
ABSENT_POLICIES = ("ignore", "block")
EVIDENCE_MODES = ("full", "high_only", "high_neg")


@dataclass(frozen=True)
class TaskEndpoint:
    """One name model endpoint. ``ask`` overrides HTTP and local weights. ``system`` overrides the task prompt.

    ``abstain_policy`` is what happens to a cluster when the model abstains, or
    when ``abstain_threshold`` turns its answer into an abstention:

    - ``"blank"`` leaves the title empty. This is the default.
    - ``"agree"`` writes the name when only the threshold stood in the way: the
      model proposed the type the marker score labeled, and the check rule
      agrees with it.
    - ``"marker"`` does that, and also writes a program-specific marker label
      the check rule agrees with when the model proposed nothing.
    - ``"parent"`` behaves like ``"agree"``, and when the low-margin proposal
      and the top marker candidate differ, backs off to their lowest common
      dictionary parent if the check rule agrees with it.

    A name written this way has the status ``review``.
    ``annotuneagent.abstain`` compares the policies on labeled data.

    ``absent_policy="block"`` lets the check rule drop a name when at least
    half of its measured positive markers are absent from the cluster and
    expressed in other cells. ``"ignore"``, the default, leaves that evidence
    to the model. ``use_low_pos=False`` stops the check rule from counting
    low-detection markers as support. ``annotuneagent.ablate`` uses both.
    """

    url: str | None = None
    adapter: str | None = None
    system: str = ""
    ask: Callable | None = None
    maxlen: int | None = None
    base: str = ""
    tokenizer: str | None = None
    server: str | None = None
    model: str = ""
    abstain_threshold: float | None = DEFAULT_ABSTAIN_THRESHOLD
    abstain_policy: str = "blank"
    absent_policy: str = "ignore"
    evidence: str = "high_neg"
    use_low_pos: bool = True

    def __post_init__(self) -> None:
        if self.abstain_policy not in ABSTAIN_POLICIES:
            raise ValueError(
                f"abstain_policy must be one of {', '.join(ABSTAIN_POLICIES)}, "
                f"got {self.abstain_policy!r}"
            )
        if self.absent_policy not in ABSENT_POLICIES:
            raise ValueError(
                f"absent_policy must be one of {', '.join(ABSENT_POLICIES)}, "
                f"got {self.absent_policy!r}"
            )
        if self.evidence not in EVIDENCE_MODES:
            raise ValueError(
                f"evidence must be one of {', '.join(EVIDENCE_MODES)}, got {self.evidence!r}"
            )


@dataclass(frozen=True)
class ModelChain:
    name: TaskEndpoint
    escalate: TaskEndpoint | None = None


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


# A busy or restarting server answers these, and the same request can then pass.
_RETRY_CODES = {429, 502, 503, 504}
MODEL_RETRIES = 2
_RETRY_SECONDS = 0.5
# With the 600 s default timeout, a hung server would hold every cluster in turn.
MAX_FAILURES_IN_A_ROW = 3


@dataclass
class ModelCalls:
    """Consecutive server failures, shared by the cluster and subcluster calls."""

    in_a_row: int = 0
    stopped: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def succeeded(self) -> None:
        with self.lock:
            self.in_a_row = 0

    def failed(self, text: str) -> None:
        with self.lock:
            self.in_a_row += 1
            if self.stopped is None and self.in_a_row >= MAX_FAILURES_IN_A_ROW:
                self.stopped = f"not asked after {self.in_a_row} failures in a row: {text}"
                logger.warning(
                    "the model server failed %d times in a row, so the remaining clusters are "
                    "not sent to it. Last error: %s",
                    self.in_a_row,
                    text,
                )


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)


def _is_server_failure(exc: BaseException) -> bool:
    """The server is at fault. A bad reply or a long prompt says nothing about the next one."""
    return isinstance(exc, (ServerError, OSError, http.client.HTTPException))


def _is_transient(exc: BaseException) -> bool:
    if _is_timeout(exc) or not _is_server_failure(exc):
        return False
    code = getattr(exc, "code", None)
    return code is None or code in _RETRY_CODES


def _error_text(exc: BaseException, endpoint: TaskEndpoint) -> str:
    """The error, with the address and the next step when the server is the cause."""
    from ..local_lora import _base_url, _reach_hint, request_timeout

    if endpoint.ask is not None:
        return _failure_text(exc)
    if _is_timeout(exc):
        return (
            f"no reply in {request_timeout():g} s; set ANNOTUNE_TIMEOUT to wait longer, "
            "or check that the server uses the GPU"
        )
    if endpoint.url and isinstance(exc, urllib.error.URLError) and not hasattr(exc, "code"):
        url = _base_url(endpoint.url)
        return f"cannot reach {url}: {exc.reason}. {_reach_hint(url)}"
    code = getattr(exc, "code", None)
    if code in {401, 403}:
        return f"{_failure_text(exc)} (set ANNOTUNE_API_KEY to the server's --api-key)"
    if code == 404 and endpoint.url:
        return (
            f"{_failure_text(exc)} (no /completion route there; TaskEndpoint(url=...) needs "
            "llama-server, not an OpenAI-style API)"
        )
    return _failure_text(exc) or type(exc).__name__


def _ask_model(
    endpoint: TaskEndpoint, payload: dict, fetch, calls: ModelCalls
) -> tuple[Any, str | None]:
    """One cluster's answer, or the reason there is none.

    A dropped connection or a busy server is tried again, and a local server
    that exited is started again once. After ``MAX_FAILURES_IN_A_ROW`` server
    failures the remaining clusters are not sent.
    """
    if endpoint.ask is not None:
        result, error = _invoke(endpoint, payload, fetch, _parse_name, SYSTEM_NAME, "name")
        return result, None if error is None else _error_text(error, endpoint)
    from ..local_lora import restart_if_stopped

    for attempt in range(MODEL_RETRIES + 1):
        if calls.stopped is not None:
            return None, calls.stopped
        result, error = _invoke(endpoint, payload, fetch, _parse_name, SYSTEM_NAME, "name")
        if error is None:
            calls.succeeded()
            return result, None
        if attempt == MODEL_RETRIES or not _is_transient(error):
            break
        time.sleep(_RETRY_SECONDS * 2**attempt)
        if not endpoint.url:
            restart_if_stopped()
    assert error is not None
    text = _error_text(error, endpoint)
    if _is_server_failure(error):
        calls.failed(short_error(text))
    return None, text


def model_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """How many clusters the name model was asked about, and what came back."""
    asked = answered = abstained = below = 0
    failed: list[str] = []
    errors: dict[str, list[str]] = {}
    for record in records:
        answer = next((r for r in record.get("rounds") or [] if r.get("step") == "name"), None)
        if answer is None:
            continue
        asked += 1
        cluster = str(record["cluster"])
        if answer.get("status") == "failed":
            failed.append(cluster)
            errors.setdefault(short_error(answer.get("error")), []).append(cluster)
        elif answer.get("names"):
            answered += 1
        elif answer.get("dropped"):
            below += 1
        else:
            abstained += 1
    return {
        "asked": asked,
        "named": answered,
        "abstained": abstained,
        "below_threshold": below,
        "failed": len(failed),
        "failed_clusters": failed,
        "errors": [{"error": text, "clusters": names} for text, names in errors.items()],
    }


def log_model_summary(summary: dict[str, Any]) -> None:
    logger.info(
        "run  models  %d asked: %d named, %d abstained, %d below the threshold, %d failed",
        *(summary[key] for key in ("asked", "named", "abstained", "below_threshold", "failed")),
    )
    if summary["failed"]:
        # A stopped run repeats the first error in every later cluster, so show that one.
        logger.warning(
            "the name model failed for %d of %d clusters. Their titles, if any, come from the "
            "markers alone. First error: %s",
            summary["failed"],
            summary["asked"],
            summary["errors"][0]["error"],
        )


def _preflight(models: ModelChain) -> None:
    """Find a missing file or a wrong server now, not after scoring and Wilcoxon."""
    if not _renders_with_tokenizer(models):
        return
    from ..local_lora import _base_url, _probe, _reach_hint, check_local_files, service_url

    name = models.name
    if name.url:
        url = _base_url(name.url)
        if _probe(url) is None:
            logger.warning("no model server answers at %s yet. %s", url, _reach_hint(url))
        return
    if not str(name.base).endswith(".gguf"):
        raise ValueError("local adapters require a GGUF --base")
    if _probe(_base_url(name.server) if name.server else service_url()) is not None:
        # It is already up. This compares its weights and does not start another.
        _open_local(models)
        return
    check_local_files(name.base, adapter=name.adapter, url=name.server)


def _common_parent(left: str, right: str, parents: dict[str, str]) -> str | None:
    """Lowest common dictionary ancestor of ``left`` and ``right``, or None."""
    right_chain: set[str] = set()
    cur: str | None = right
    while cur is not None and cur not in right_chain:
        right_chain.add(cur)
        cur = parents.get(cur)
    seen: set[str] = set()
    cur = left
    while cur is not None and cur not in seen:
        if cur in right_chain:
            return cur
        seen.add(cur)
        cur = parents.get(cur)
    return None


def _abstain_fallback(
    policy: str,
    decision: Decision | None,
    marker: str | None,
    ranking: list[dict[str, Any]],
    hypotheses: list[Hypothesis],
    measurements: dict[str, dict] | None,
    *,
    parents: dict[str, str] | None = None,
    **rule: Any,
) -> str | None:
    """The marker or parent label a policy may write after an abstention. See ``TaskEndpoint``."""
    if policy == "blank" or marker is None or measurements is None:
        return None
    dropped = None if decision is None else decision.dropped
    if dropped is None:
        specific = any(
            row.get("name") == marker and row.get("program_specific") is True for row in ranking
        )
        if policy != "marker" or not specific:
            return None
        candidate = marker
    elif dropped == marker:
        candidate = marker
    elif policy == "parent" and parents:
        lca = _common_parent(dropped, marker, parents)
        if lca is None:
            return None
        candidate = lca
    else:
        # Two different names are a conflict, not support for either.
        return None
    if check_proposal(candidate, hypotheses, measurements, **rule)["action"] != "agree":
        return None
    return candidate


def _escalate_chat_url(url: str) -> str:
    clean = url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith(("/v1", "/openai")):
        return clean + "/chat/completions"
    return clean + "/v1/chat/completions"


_NEIGHBOR_DISAMBIGUATION_PAIRS: tuple[tuple[str, str], ...] = (
    ("pericyte", "smooth muscle cell"),
    ("club cell", "ciliated cell"),
    ("B cell", "plasma cell"),
    ("basophil", "mast cell"),
)


def _anchor_neighbor_disambiguate(
    anchor_labels: set[str],
    decision: Decision | None,
    ranking: list[dict[str, Any]],
    hypotheses: list[Hypothesis],
    measurements: dict[str, dict] | None,
    **rule: Any,
) -> tuple[str, str] | None:
    """Resolve an abstained cluster against a closely related anchored peer in the same sample."""
    if not anchor_labels or measurements is None:
        return None
    open_top = [
        str(row["name"]) for row in ranking if row.get("eligible") is not False and row.get("name")
    ][:2]
    candidates: list[str] = []
    dropped = None if decision is None else decision.dropped
    if dropped:
        candidates.append(dropped)
    for name in open_top:
        if name not in candidates:
            candidates.append(name)
    for cand in candidates:
        for left, right in _NEIGHBOR_DISAMBIGUATION_PAIRS:
            peer = right if cand == left else left if cand == right else None
            if peer is None or peer not in anchor_labels or cand in anchor_labels:
                continue
            if check_proposal(cand, hypotheses, measurements, **rule)["action"] == "agree":
                return cand, peer
    return None


def _fetch_escalate(
    endpoint: TaskEndpoint,
    payload: dict[str, Any],
    allowed: list[str],
    timeout: float = 180.0,
    dataset_context: dict[str, Any] | None = None,
) -> Decision:
    """Ask an optional OpenAI-compatible model to name an abstained cluster."""
    if endpoint.ask is not None:
        if dataset_context:
            return endpoint.ask({**payload, "dataset_context": dataset_context})
        return endpoint.ask(payload)
    if not endpoint.url:
        raise ValueError("escalate endpoint requires url or ask")
    system = endpoint.system or (
        "You are a senior single-cell RNA-seq cell-type annotator reviewing a cluster where a "
        "smaller local model abstained. Given cluster marker evidence and allowed_names, choose "
        "the single most specific well-supported exact name from allowed_names. If sibling "
        "subtypes within one lineage cannot be separated, choose their shared parent in "
        "allowed_names. When dataset_context is provided, use the already-anchored clusters in "
        "the same sample to disambiguate closely related subtypes. If the cluster is a "
        "cross-lineage mixture, low-quality/ribosomal, or lacks clear marker support for any "
        "single lineage in allowed_names, abstain rather than guessing. Reply with strict JSON "
        'only: {"action": "retest", "name": "<exact allowed name>"} or {"action": "escalate"}.'
    )
    user_payload: dict[str, Any] = {"allowed_names": allowed, "evidence": payload}
    if dataset_context:
        user_payload["dataset_context"] = dataset_context
    user_msg = json.dumps(user_payload, ensure_ascii=False)
    model_name = (endpoint.model or "").strip().lower()
    is_o_series = model_name.startswith(("o1", "o3", "o4"))
    tok_key = (
        "max_completion_tokens" if (is_o_series or model_name.startswith("gpt-5")) else "max_tokens"
    )
    body: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        tok_key: endpoint.maxlen or 1024,
    }
    if not is_o_series:
        body["temperature"] = 0.0
    if endpoint.model:
        body["model"] = endpoint.model
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("ANNOTUNE_ESCALATE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        _escalate_chat_url(endpoint.url),
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(data["choices"][0]["message"].get("content") or "").strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", content)
        if match is None:
            raise
        parsed = json.loads(match.group(0))
    action = str(parsed.get("action") or "escalate").strip().lower()
    proposed = parsed.get("name")
    if action == "retest" and isinstance(proposed, str) and proposed in allowed:
        return Decision("retest", (proposed,))
    return Decision("escalate", ())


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
        logger.warning("ANNOTUNE_MODEL_WORKERS=%r is not a whole number; using 1", raw)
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
    calls: ModelCalls | None = None,
) -> list[Hypothesis]:
    """Score model replies. A retest adds types for that cluster only."""
    calls = ModelCalls() if calls is None else calls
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
        if models.name.evidence in {"high_only", "high_neg"}:
            from ..ablate import NEGATIVE, UNMEASURED, mask_payload

            keep = {UNMEASURED} if models.name.evidence == "high_only" else {UNMEASURED, NEGATIVE}
            payload = mask_payload(payload, keep)
        selected.append((index, cluster, payload))

    rule: dict[str, Any] = {
        "absent_policy": models.name.absent_policy,
        "use_low_pos": (
            False if models.name.evidence in {"high_only", "high_neg"} else models.name.use_low_pos
        ),
    }
    workers = min(_model_workers(), max(1, len(selected)))
    invoked: dict[int, tuple[Decision | None, str | None]] = {}
    if workers > 1:
        if _renders_with_tokenizer(models):
            from ..local_lora import load_tokenizer, runtime_tokenizer

            load_tokenizer(models.name.tokenizer or runtime_tokenizer())
        with ThreadPoolExecutor(max_workers=workers) as pool_exec:
            futures = {
                index: pool_exec.submit(_ask_model, models.name, payload, _wf().fetch_name, calls)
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

    # Pass 1: run local name model and preliminary settlement across all clusters
    # so high-confidence anchored clusters can provide dataset-level context in Pass 2.
    pass1_states: list[dict[str, Any]] = []
    anchors: list[dict[str, Any]] = []

    def _evaluate_cluster_name(
        index: int,
        cluster: str,
        name: str | None,
        name_error: str | None,
        decision: Decision | None,
        rounds: list[dict[str, object]],
        measurements: dict[str, dict[str, float | str]] | None,
    ) -> dict[str, Any]:
        record = records[index]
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
            checked = check_proposal(name, [*kept, *added], measurements, **rule)
        also_clean = checked.get("also_clean")
        against = checked.get("negative_genes")
        check_round: dict[str, object] = {
            "step": "check",
            "action": checked["action"],
            "names": [] if not checked.get("name") else [checked["name"]],
            "reason": checked["reason"],
            "also_clean": list(also_clean) if isinstance(also_clean, (list, tuple)) else [],
            "proposal_support": checked.get("proposal_support", 0),
            "negative_genes": list(against) if isinstance(against, (list, tuple)) else [],
        }
        absent = checked.get("absent_genes")
        if isinstance(absent, list) and absent:
            check_round["absent_genes"] = list(absent)
        rounds.append(check_round)
        fallback = None
        dropped_matches_top = (
            decision is not None and decision.dropped is not None and decision.dropped == top
        )
        if (
            name is None
            and name_error is None
            and (
                labeled
                or (models.name.abstain_policy == "parent" and top is not None)
                or (models.name.abstain_policy in {"agree", "marker"} and dropped_matches_top)
            )
        ):
            parent_map = parents_for(species=species, tissue=tissue) if species else None
            fallback = _abstain_fallback(
                models.name.abstain_policy,
                decision,
                top,
                ranking,
                [*kept, *added],
                measurements,
                parents=parent_map,
                **rule,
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
            fallback=fallback,
        )
        return {
            "record": record,
            "ranking": ranking,
            "added": added,
            "settled": settled,
            "measurements": measurements,
        }

    for index, cluster, payload in selected:
        record = records[index]
        logger.info("run  models  cluster %s ...", cluster)
        model_started = time.perf_counter()
        rounds: list[dict[str, object]] = []
        if index in invoked:
            decision, name_error = invoked[index]
        else:
            decision, name_error = _ask_model(models.name, payload, _wf().fetch_name, calls)
        name: str | None = None
        if name_error is not None:
            record["model_error"] = name_error
            rounds.append({"step": "name", "status": "failed", "error": name_error})
        else:
            name = decision.names[0] if decision is not None and decision.names else None
            rounds.append(
                {
                    "step": "name",
                    "action": None if decision is None else decision.action,
                    "names": [] if decision is None else list(decision.names),
                }
            )
            if decision is not None and decision.margin is not None:
                rounds[-1]["margin"] = round(float(decision.margin), 4)
            if decision is not None and decision.dropped is not None:
                rounds[-1]["dropped"] = decision.dropped
                rounds[-1]["threshold"] = models.name.abstain_threshold
        measurements = dict(base_measurements[cluster]) if cluster in base_measurements else None
        eval_state = _evaluate_cluster_name(
            index, cluster, name, name_error, decision, rounds, measurements
        )
        settled = eval_state["settled"]
        if name is not None and settled["written_label"] and settled["final_status"] == "named":
            anchors.append(
                {
                    "cluster": cluster,
                    "label": str(settled["written_label"]),
                    "n_cells": int(cluster_mask(adata, cluster_key, cluster).sum()),
                }
            )
        pass1_states.append(
            {
                "index": index,
                "cluster": cluster,
                "payload": payload,
                "started": model_started,
                "decision": decision,
                "name": name,
                "name_error": name_error,
                "rounds": rounds,
                "eval_state": eval_state,
            }
        )

    # Pass 2: use anchored clusters as dataset-level context for abstained clusters
    # (local neighbor disambiguation + optional escalate LLM with dataset_context).
    anchor_labels = {str(a["label"]) for a in anchors}
    dataset_context = {"anchored_clusters": anchors} if anchors else None

    for state in pass1_states:
        index = state["index"]
        cluster = state["cluster"]
        payload = state["payload"]
        model_started = state["started"]
        decision = state["decision"]
        name = state["name"]
        name_error = state["name_error"]
        rounds = state["rounds"]
        eval_state = state["eval_state"]
        settled = eval_state["settled"]

        if name is None and name_error is None:
            resolved_pass2: str | None = None
            neighbor_hit = (
                None
                if settled["written_label"]
                else _anchor_neighbor_disambiguate(
                    anchor_labels,
                    decision,
                    eval_state["ranking"],
                    [*kept, *eval_state["added"]],
                    eval_state["measurements"],
                    **rule,
                )
            )
            if neighbor_hit is not None:
                resolved_pass2, peer = neighbor_hit
                rounds.append(
                    {
                        "step": "anchor_context",
                        "action": "retest",
                        "names": [resolved_pass2],
                        "anchor_peer": peer,
                    }
                )
            elif models.escalate is not None:
                allowed_list = sorted(known_names)
                try:
                    esc_decision = _fetch_escalate(
                        models.escalate,
                        payload,
                        allowed_list,
                        dataset_context=dataset_context,
                    )
                except Exception as exc:
                    rounds.append(
                        {"step": "escalate", "status": "failed", "error": short_error(exc)}
                    )
                else:
                    esc_name = esc_decision.names[0] if esc_decision.names else None
                    if esc_name is not None and esc_name not in known_names:
                        esc_name = None
                    rounds.append(
                        {
                            "step": "escalate",
                            "action": esc_decision.action if esc_name else "escalate",
                            "names": [esc_name] if esc_name else [],
                        }
                    )
                    if esc_name is not None:
                        resolved_pass2 = esc_name

            if resolved_pass2 is not None:
                # Replace Pass 1 check round with Pass 2 check on the resolved name
                if rounds and rounds[-2].get("step") == "check":
                    del rounds[-2]
                eval_state = _evaluate_cluster_name(
                    index,
                    cluster,
                    resolved_pass2,
                    None,
                    decision,
                    rounds,
                    eval_state["measurements"],
                )
                settled = eval_state["settled"]

        record = eval_state["record"]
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
        written = str(settled.get("written_label") or "no label")
        if name_error is not None:
            skipped = name_error == calls.stopped
            written += "  (not asked)" if skipped else f"  (failed: {short_error(name_error)})"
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
