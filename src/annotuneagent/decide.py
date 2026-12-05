# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Name-model results and the check rule for one cluster.

The name model copies a cell-type name from the marker dictionary. The check
rule reads that proposal and the marker measurements. It keeps the name,
replaces it, or drops it. The workflow writes the title from that result and
the marker score.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import urllib.request
import weakref
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .evidence import NEGATIVE_PRESENT_PCT, resolve_gene_aliases
from .hypotheses import Hypothesis

SCHEMA_VERSION = "v10.1"

# Each task has its own prompt.
SYSTEM_NAME = (
    "You annotate one single-cell RNA-seq cluster. Reply with JSON only: "
    '{"action": "retest", "names": ["<exact name from dictionary_hits>"]} '
    'or {"action": "escalate", "names": []}. '
    "dictionary_hits is in shuffled order. "
    "Each gene in top_genes has logfc, pct_in (fraction of cells in cluster), "
    "and pct_out (fraction in other cells). "
    "For each candidate in dictionary_hits: "
    "pos_hit lists enriched positive markers; "
    "low_pos lists low-detection but specific positive markers (low pct_in, very low pct_out); "
    "absent_pos lists core positive markers that are expressed elsewhere in this sample "
    "(pct_out high) yet absent/depleted in this cluster; "
    "neg_high lists strongly expressed blocking negative markers; "
    "neg_low lists mildly enriched negative markers. "
    "Choose the most specific supported type when its positive markers are specific "
    "and key lineage markers are not absent or blocked. "
    "If fine-grained markers are absent_pos or ambiguous but a parent type in "
    "dictionary_hits is clearly supported, choose the parent type. "
    "If evidence is conflicting, mixed, or insufficient, reply escalate instead of guessing."
)

SYSTEM_DECIDE = SYSTEM_NAME

_ACTIONS = frozenset({"adopt_subcluster", "retest", "refuse", "escalate"})

# A marker counts as support only above this log2 fold change.
SUPPORT_LOGFC = 0.5

# Low-detection but highly specific positive markers (e.g. CD4, FOXP3, rare TFs).
LOW_POS_MIN_PCT_IN = 0.08
LOW_POS_MAX_PCT_OUT = 0.05
LOW_POS_MIN_LOGFC = 0.5
LOW_POS_MIN_PCT_DIFF = 0.05

# Background-filtered biological absence thresholds for positive markers.
ABSENT_MIN_PCT_OUT = 0.15
ABSENT_MAX_PCT_IN = 0.05
ABSENT_MAX_LOGFC = -0.5

# Stratified negative marker thresholds.
NEG_HIGH_PCT_IN = 0.25
NEG_HIGH_LOGFC = 1.0
NEG_LOW_PCT_IN = 0.10
NEG_LOW_LOGFC = 0.3
NEG_MIN_PCT_DIFF = 0.05

# Wilcoxon genes shown to the name model, in rank order. Marker genes from
# dictionary_hits that fall outside this head are appended.
GENE_HEAD = 35
MAX_HITS = 12
DEFAULT_NAME_MAXLEN = 3072

# dictionary_hits is shuffled so position is not rank. The seed does not
# include the input path: a renamed file and the Python API share one order.
_HIT_ORDER_SEED = "annotune-v10-hits"


@dataclass(frozen=True)
class Decision:
    action: str
    names: tuple[str, ...] = ()
    markers: tuple[Hypothesis, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "names": list(self.names),
            "markers": [
                {
                    "name": item.name,
                    "positive": list(item.positive),
                    "negative": list(item.negative),
                }
                for item in self.markers
            ],
        }


def _gene_list(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("marker genes must be a list")
    return tuple(str(gene) for gene in value)


def parse_decision(text: str, allowed: set[str] | None = None) -> Decision:
    """Parse a model reply. Names outside ``allowed`` are dropped.

    An empty ``allowed`` set drops every name. ``None`` keeps them all.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("decision is not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("decision must be an object")
    action = payload.get("action")
    if action not in _ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    raw_names = payload.get("names") or []
    raw_markers = payload.get("markers") or []
    if not isinstance(raw_names, list) or not isinstance(raw_markers, list):
        raise ValueError("names and markers must be lists")
    names = tuple(str(name) for name in raw_names if allowed is None or str(name) in allowed)
    markers: list[Hypothesis] = []
    for item in raw_markers:
        if not isinstance(item, dict):
            raise ValueError("marker entry must be an object")
        positive = _gene_list(item.get("positive"))
        negative = _gene_list(item.get("negative"))
        if not positive:
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("marker entry needs a name")
        markers.append(Hypothesis(name, positive=positive, negative=negative))
    if action == "retest" and not names and not markers:
        # A reply that only names types outside the hit list abstains.
        if allowed is not None and raw_names:
            return Decision("escalate")
        raise ValueError("retest needs a dictionary name or markers")
    if action != "retest":
        names = ()
        markers = []
    return Decision(action, names, tuple(markers))


def propose_hypotheses(
    catalog: list[Hypothesis],
    enriched: list[str],
    used: set[str],
    *,
    limit: int = 5,
) -> list[Hypothesis]:
    """Dictionary types whose positive markers overlap undeclared enriched genes."""
    genes = set(enriched)
    ranked: list[tuple[int, str, Hypothesis]] = []
    for item in catalog:
        if item.name in used:
            continue
        overlap = len(set(item.positive) & genes)
        if overlap:
            ranked.append((overlap, item.name, item))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [item for _, _, item in ranked[:limit]]


# The weak reference prevents a later AnnData object from reusing a dead one's id.
_WILCOXON: dict[int, tuple[weakref.ReferenceType, tuple, dict, dict]] = {}


def _gene_name(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def _buffer_digest(values) -> bytes:
    arr = np.asarray(values)
    digest = hashlib.blake2b(digest_size=8)
    digest.update(arr.dtype.str.encode())
    digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    if arr.size == 0 or arr.dtype.kind == "O":
        return digest.digest()
    flat = arr.reshape(-1)
    if not flat.flags.c_contiguous:
        flat = np.ascontiguousarray(flat)
    digest.update(memoryview(flat.data).cast("B"))
    return digest.digest()


def _matrix_token(matrix) -> tuple:
    """Content token so an in-place edit of ``X`` does not reuse an old table."""
    if sparse.issparse(matrix):
        return (
            "sparse",
            tuple(matrix.shape),
            str(matrix.format),
            int(matrix.nnz),
            _buffer_digest(matrix.data),
            _buffer_digest(matrix.indices),
            _buffer_digest(matrix.indptr),
        )
    values = np.asarray(matrix)
    return ("dense", tuple(values.shape), str(values.dtype), _buffer_digest(values))


def wilcoxon_order(adata, cluster_key: str) -> dict[str, list[tuple[str, float]]]:
    """Positive genes in ``rank_genes_groups`` score order.

    Writes ``uns['rank_genes_groups']``. Repeated calls reuse the table when
    the cluster labels and the values in ``X`` are unchanged.
    """
    import scanpy as sc

    labels = adata.obs[cluster_key].astype(str)
    counts = labels.value_counts()
    matrix = adata.X
    signature = (cluster_key, tuple(labels), id(matrix), _matrix_token(matrix))
    cache_key = id(adata)
    cached = _WILCOXON.get(cache_key)
    if cached is not None and cached[0]() is adata and cached[1] == signature:
        adata.uns["rank_genes_groups"] = cached[3]  # type: ignore[union-attr]
        return cached[2]
    if adata.obs[cluster_key].nunique() < 2:
        raise ValueError("wilcoxon needs at least two clusters")
    import warnings

    import pandas as pd

    # Scanpy needs a categorical column and at least two cells in every tested
    # group. Integer cluster ids, unused categories, and one-cell clusters made
    # it raise. A one-cell cluster has no table; it is still part of "rest".
    tested = [str(cluster) for cluster, size in counts.items() if int(size) >= 2]
    if not tested:
        raise ValueError("wilcoxon needs a cluster with at least two cells")
    groupby = "_annotune_wilcoxon_groups"
    while groupby in adata.obs.columns:
        groupby += "_"
    adata.obs[groupby] = pd.Categorical(labels.to_numpy(), categories=list(counts.index))
    try:
        # Scanpy inserts one column per cluster into a single frame.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            sc.tl.rank_genes_groups(
                adata,
                groupby=groupby,
                groups=tested,
                reference="rest",
                method="wilcoxon",
                use_raw=False,
                pts=True,
            )
    finally:
        del adata.obs[groupby]
    result = adata.uns["rank_genes_groups"]
    result["params"]["groupby"] = cluster_key
    tables: dict[str, list[tuple[str, float]]] = {}
    for cluster in counts.index:
        key = str(cluster)
        try:
            order = [_gene_name(gene) for gene in result["names"][key]]
            changes = [float(value) for value in result["logfoldchanges"][key]]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        rows: list[tuple[str, float]] = []
        seen: set[str] = set()
        for gene, change in zip(order, changes, strict=True):
            if gene in seen or change <= 0:
                continue
            seen.add(gene)
            rows.append((gene, change))
        tables[key] = rows
    _WILCOXON[cache_key] = (
        weakref.ref(adata, lambda _ref: _WILCOXON.pop(cache_key, None)),
        signature,
        tables,
        result,
    )
    return tables


def _detection(adata, cluster: str) -> dict[str, float]:
    result = adata.uns.get("rank_genes_groups")
    if not result or "pts" not in result:
        return {}
    frame = result["pts"]
    if cluster not in frame.columns:
        return {}
    return {_gene_name(gene): float(frame.loc[gene, cluster]) for gene in frame.index}


def _fmt_gene(gene: str, logfc: float, pct_in: float, pct_out: float) -> dict[str, object]:
    return {
        "g": gene,
        "fc": round(float(logfc), 2),
        "in": round(float(pct_in), 2),
        "out": round(float(pct_out), 2),
    }


def ranked_payload(
    order: list[tuple[str, float]],
    pct: dict[str, float],
    hypotheses: list[Hypothesis],
    *,
    pct_out: dict[str, float] | None = None,
    all_logfc: dict[str, float] | None = None,
    species: str = "",
    tissue: str = "",
    suspension: str = "",
    n_cells: int | None = None,
    stage: str = "",
    previous: dict[str, object] | None = None,
    source: str | None = None,
    donor: str | None = None,
    cluster: str | None = None,
) -> dict[str, object]:
    """v10 name-model user payload from Wilcoxon-ordered genes and detection rates."""
    del stage, previous, source
    by_gene = dict(order) if all_logfc is None else dict(all_logfc)
    pct_map = dict(pct)
    out_map = {} if pct_out is None else dict(pct_out)
    declared = list(
        dict.fromkeys(
            gene
            for item in hypotheses
            for gene in (*item.positive, *item.support, *item.negative, *item.requires_any)
        )
    )
    for canon, actual in resolve_gene_aliases(declared, set(by_gene)).items():
        if canon != actual:
            by_gene[canon] = by_gene[actual]
            if actual in pct_map:
                pct_map[canon] = pct_map[actual]
            if actual in out_map:
                out_map[canon] = out_map[actual]
    pct = pct_map

    top_genes: list[dict[str, object]] = [
        _fmt_gene(gene, change, pct.get(gene, 0.0), out_map.get(gene, 0.0))
        for gene, change in order[:GENE_HEAD]
    ]

    scored: list[tuple[float, str, dict[str, object]]] = []
    for item in hypotheses:
        pos_hit: list[str] = []
        low_pos: list[str] = []
        absent_pos: list[str] = []
        unmeasured_pos: list[str] = []
        score = 0.0

        for gene in item.positive:
            if gene not in by_gene:
                unmeasured_pos.append(gene)
                continue
            fc = float(by_gene[gene])
            pin = float(pct.get(gene, 0.0))
            pout = float(out_map.get(gene, 0.0))
            if fc > SUPPORT_LOGFC and pin >= NEGATIVE_PRESENT_PCT:
                pos_hit.append(gene)
                score += fc * max(0.0, pin - pout)
            elif (
                fc > LOW_POS_MIN_LOGFC
                and LOW_POS_MIN_PCT_IN <= pin < NEGATIVE_PRESENT_PCT
                and pout <= LOW_POS_MAX_PCT_OUT
                and (pin - pout) >= LOW_POS_MIN_PCT_DIFF
            ):
                low_pos.append(gene)
                score += 0.4 * fc * max(0.0, pin - pout)
            elif pout >= ABSENT_MIN_PCT_OUT and pin <= ABSENT_MAX_PCT_IN and fc <= ABSENT_MAX_LOGFC:
                absent_pos.append(gene)

        if pos_hit or low_pos:
            for gene in item.support:
                if gene in pos_hit or gene in low_pos or gene not in by_gene:
                    continue
                fc = float(by_gene[gene])
                pin = float(pct.get(gene, 0.0))
                pout = float(out_map.get(gene, 0.0))
                if fc > SUPPORT_LOGFC and pin >= NEGATIVE_PRESENT_PCT:
                    pos_hit.append(gene)
                elif (
                    fc > LOW_POS_MIN_LOGFC
                    and LOW_POS_MIN_PCT_IN <= pin < NEGATIVE_PRESENT_PCT
                    and pout <= LOW_POS_MAX_PCT_OUT
                    and (pin - pout) >= LOW_POS_MIN_PCT_DIFF
                ):
                    low_pos.append(gene)

        if item.requires_any and not any(
            float(pct.get(gene, 0.0)) >= LOW_POS_MIN_PCT_IN for gene in item.requires_any
        ):
            continue

        if not pos_hit and len(low_pos) < 2:
            continue

        neg_high: list[str] = []
        neg_low: list[str] = []
        for gene in item.negative:
            if gene not in by_gene:
                continue
            fc = float(by_gene[gene])
            pin = float(pct.get(gene, 0.0))
            pout = float(out_map.get(gene, 0.0))
            pct_diff = pin - pout
            if pin >= NEG_HIGH_PCT_IN and fc >= NEG_HIGH_LOGFC and pct_diff >= NEG_MIN_PCT_DIFF:
                neg_high.append(gene)
            elif pin >= NEG_LOW_PCT_IN and fc >= NEG_LOW_LOGFC and pct_diff >= NEG_MIN_PCT_DIFF:
                neg_low.append(gene)

        entry: dict[str, object] = {
            "name": item.name,
            "pos_hit": pos_hit,
            "low_pos": low_pos,
            "n_pos": len(item.positive),
            "absent_pos": absent_pos,
            "neg_high": neg_high,
            "neg_low": neg_low,
        }
        if unmeasured_pos:
            entry["unmeasured_pos"] = unmeasured_pos
        scored.append((score, item.name, entry))

    scored.sort(key=lambda row: (-row[0], row[1]))
    hits = [entry for _, _, entry in scored[:MAX_HITS]]

    seen = {str(item["g"]) for item in top_genes}
    for hit in hits:
        for field in ("pos_hit", "low_pos", "absent_pos", "neg_high", "neg_low"):
            genes_list = hit[field]
            assert isinstance(genes_list, list)
            for gene in genes_list:
                if gene in seen or gene not in by_gene:
                    continue
                top_genes.append(
                    _fmt_gene(gene, by_gene[gene], pct.get(gene, 0.0), out_map.get(gene, 0.0))
                )
                seen.add(gene)

    if cluster is not None:
        random.Random(f"{_HIT_ORDER_SEED}|{donor}|{cluster}").shuffle(hits)

    return {
        "schema": SCHEMA_VERSION,
        "species": species,
        "tissue": tissue,
        "suspension": suspension,
        "n_cells": n_cells,
        "top_genes": top_genes,
        "dictionary_hits": hits,
    }


def _cluster_suspension(adata, mask) -> str:
    if "suspension_type" not in adata.obs.columns:
        return ""
    values = adata.obs.loc[mask, "suspension_type"].dropna().astype(str)
    if values.empty:
        return ""
    return str(values.value_counts().index[0])


def cluster_payload(
    adata,
    cluster_key: str,
    cluster: str,
    hypotheses: list[Hypothesis],
    *,
    species: str = "",
    tissue: str = "",
    stage: str = "",
    previous: dict[str, object] | None = None,
    source: str | None = None,
    donor: str | None = None,
    tables: dict[str, list[tuple[str, float]]] | None = None,
) -> dict[str, object]:
    """v10 user message: top genes with pct_in/pct_out plus dictionary hits with absent_pos."""
    if tables is None:
        tables = wilcoxon_order(adata, cluster_key)
    key = str(cluster)
    order = tables.get(key, [])
    mask = adata.obs[cluster_key].astype(str) == key
    n_cells = int(mask.sum())
    suspension = _cluster_suspension(adata, mask)
    try:
        _pos, measurements = rank_measurements(adata, key)
    except (KeyError, TypeError, ValueError):
        measurements = {}
    if measurements:
        all_logfc = {gene: float(row["logfc"]) for gene, row in measurements.items()}
        pct_in = {gene: float(row["pct_in"]) for gene, row in measurements.items()}
        pct_out = {gene: float(row["pct_out"]) for gene, row in measurements.items()}
    else:
        all_logfc = None
        pct_in = _detection(adata, key)
        pct_out = {}
    return ranked_payload(
        order,
        pct_in,
        hypotheses,
        pct_out=pct_out,
        all_logfc=all_logfc,
        species=species,
        tissue=tissue,
        suspension=suspension,
        n_cells=n_cells,
        stage=stage,
        previous=previous,
        source=source,
        donor=donor,
        cluster=key,
    )


def wilcoxon_payload(
    adata,
    cluster_key: str,
    cluster: str,
    hypotheses: list[Hypothesis],
    *,
    species: str = "",
    tissue: str = "",
    stage: str = "",
    previous: dict[str, object] | None = None,
) -> dict[str, object]:
    """Training-order payload. ``cluster_payload`` uses this ranking."""
    return cluster_payload(
        adata,
        cluster_key,
        cluster,
        hypotheses,
        species=species,
        tissue=tissue,
        stage=stage,
        previous=previous,
    )


def rank_measurements(adata, cluster: str) -> tuple[list[dict], dict[str, dict]]:
    """Positive genes in Wilcoxon order, plus a measurement for every ranked gene.

    ``logfc`` is scanpy ``logfoldchanges``. It is not replaced by a detection-aware score.
    """
    result = adata.uns.get("rank_genes_groups")
    if not result:
        raise ValueError("rank_genes_groups is missing")
    key = str(cluster)
    names = [_gene_name(gene) for gene in result["names"][key]]
    changes = [float(value) for value in result["logfoldchanges"][key]]
    pct_in = detection_fractions(result["pts"], key, names)
    pct_out = detection_fractions(result["pts_rest"], key, names)
    measurements: dict[str, dict] = {}
    positive: list[dict] = []
    seen: set[str] = set()
    for gene, change, inside, outside in zip(names, changes, pct_in, pct_out, strict=True):
        row = {"gene": gene, "logfc": change, "pct_in": float(inside), "pct_out": float(outside)}
        measurements[gene] = row
        if change > 0 and gene not in seen:
            seen.add(gene)
            positive.append(row)
    return positive, measurements


def detection_fractions(frame, cluster: str, names: list[str]) -> np.ndarray:
    """Detection fraction of each gene in ``names``. A gene or cluster the table lacks is 0."""
    if cluster not in frame.columns:
        return np.zeros(len(names))
    return frame[cluster].reindex(names).fillna(0.0).to_numpy(dtype=float)


def _rounded_measurement(gene: str, row: dict) -> dict:
    return {
        "gene": gene,
        "logfc": round(float(row["logfc"]), 3),
        "pct_in": round(float(row["pct_in"]), 3),
        "pct_out": round(float(row["pct_out"]), 3),
    }


# Retained gene rows keep this many leading positive genes, then every other
# positive dictionary marker.
CACHE_HEAD = 24


def retained_measurements(
    positive: list[dict],
    hypotheses: list[Hypothesis],
    measurements: dict[str, dict],
) -> list[dict]:
    """Leading positive genes and positive dictionary markers, rounded to 3 decimals."""
    rows: list[dict] = []
    have: set[str] = set()
    for row in positive:
        if float(row["logfc"]) <= 0:
            continue
        gene = str(row["gene"])
        if gene in have:
            continue
        rows.append(_rounded_measurement(gene, row))
        have.add(gene)
        if len(rows) >= CACHE_HEAD:
            break
    for item in hypotheses:
        for gene in item.positive:
            if gene in have:
                continue
            src = measurements.get(gene)
            if src is None or float(src["logfc"]) <= 0:
                continue
            rows.append(_rounded_measurement(gene, src))
            have.add(gene)
    return rows


def payload_agreement(runtime: dict[str, Any], wilcoxon: dict[str, Any]) -> dict[str, object]:
    """Overlap of the two rankings. A mismatch is a contract gap, not a model error."""

    def ranked(payload: dict[str, Any]) -> list[str]:
        return [str(item["g"]) for item in list(payload["top_genes"])[:GENE_HEAD]]

    def hits(payload: dict[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
        return [
            (str(item["name"]), tuple(str(gene) for gene in item["pos_hit"]))
            for item in list(payload["dictionary_hits"])
        ]

    left = ranked(runtime)
    right = ranked(wilcoxon)
    left_hits = hits(runtime)
    right_hits = hits(wilcoxon)
    return {
        "top25_shared": len(set(left) & set(right)),
        "top25_runtime": len(left),
        "top25_wilcoxon": len(right),
        "same_top25_order": left == right,
        "hit_names_runtime": [name for name, _ in left_hits],
        "hit_names_wilcoxon": [name for name, _ in right_hits],
        "same_hit_names": [name for name, _ in left_hits] == [name for name, _ in right_hits],
        "same_hit_genes": left_hits == right_hits,
    }


def user_text(task: str, payload: dict | str) -> str:
    """Serialize one user message as compact JSON matching v10 training."""
    del task
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def post_chat(
    url: str,
    system: str,
    payload: dict | str,
    timeout: float = 60,
    *,
    task: str = "name",
) -> str:
    """POST one chat completion. ``system`` is the task prompt, not a shared default."""
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        endpoint += "/v1/chat/completions"
    body = {
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text(task, payload)},
        ],
    }
    from .local_lora import _auth_headers

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **_auth_headers()},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode())
    try:
        return str(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"chat reply has no message content: {str(data)[:200]}") from exc


def hit_names(payload: dict[str, Any]) -> set[str]:
    return {str(item["name"]) for item in payload.get("dictionary_hits") or []}


def name_grammar(names: Collection[str]) -> str:
    """GBNF grammar restricting name-model replies to escalate or a name from ``dictionary_hits``."""
    choices = sorted({str(name) for name in names if name})
    ws = 'ws ::= " "?\n'
    esc = '"{" ws "\\"action\\":" ws "\\"escalate\\"," ws "\\"names\\":" ws "[]" ws "}"'
    if not choices:
        return f"root ::= {esc}\n{ws}"
    alts = " | ".join(json.dumps(json.dumps(name, ensure_ascii=False)) for name in choices)
    ret = '"{" ws "\\"action\\":" ws "\\"retest\\"," ws "\\"names\\":" ws "[" name "]" ws "}"'
    return f"root ::= {esc} | {ret}\nname ::= {alts}\n{ws}"


def _logsumexp(values: list[float]) -> float:
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def action_logit_margin(completion_probabilities: list[dict[str, Any]] | None) -> float | None:
    """Compute ``log P(retest) - log P(escalate)`` at the action-value token position."""
    if not completion_probabilities:
        return None
    prefix = ""
    for step in completion_probabilities:
        tok = str(step.get("token") or step.get("content") or "")
        compact = prefix.replace(" ", "")
        if compact.endswith('{"action":"') or compact.endswith('"action":"'):
            top = step.get("top_logprobs") or step.get("probs") or []
            retest_lp: list[float] = []
            esc_lp: list[float] = []
            for item in top:
                if not isinstance(item, dict):
                    continue
                cand = str(item.get("token") or item.get("tok_str") or "")
                lp = item.get("logprob")
                if lp is None and item.get("prob") is not None:
                    prob = float(item["prob"])
                    lp = math.log(prob) if prob > 0 else -1e9
                if lp is None:
                    continue
                if cand.startswith("re") and "retest".startswith(cand):
                    retest_lp.append(float(lp))
                elif cand.startswith("esc") and "escalate".startswith(cand):
                    esc_lp.append(float(lp))
            if retest_lp and esc_lp:
                return _logsumexp(retest_lp) - _logsumexp(esc_lp)
            return None
        prefix += tok
    return None


def apply_abstain_threshold(
    decision: Decision,
    margin: float | None,
    threshold: float | None,
) -> Decision:
    """Override ``retest`` to ``escalate`` when the action logit margin falls below ``threshold``."""
    if (
        threshold is not None
        and margin is not None
        and decision.action == "retest"
        and margin < threshold
    ):
        return Decision("escalate")
    return decision


DEFAULT_ABSTAIN_THRESHOLD = 0.5


def fetch_name(
    url: str,
    payload: dict[str, object],
    timeout: float | None = None,
    *,
    maxlen: int = DEFAULT_NAME_MAXLEN,
    tokenizer: str | None = None,
    system: str | None = None,
    abstain_threshold: float | None = DEFAULT_ABSTAIN_THRESHOLD,
) -> Decision:
    """Name task on ``/completion``. One adapter is enabled for this request."""
    from .local_lora import complete_url, last_call

    allowed = hit_names(payload)
    text = complete_url(
        url,
        "name",
        system or SYSTEM_NAME,
        payload,
        maxlen=maxlen,
        timeout=timeout,
        tokenizer=tokenizer,
        grammar=name_grammar(allowed),
        n_probs=5,
    )
    decision = parse_decision(text, allowed)
    margin = action_logit_margin(last_call().get("completion_probabilities"))
    return apply_abstain_threshold(decision, margin, abstain_threshold)


NEG_SEVERE_PCT_IN = 0.50
NEG_SEVERE_LOGFC = 2.0


def _negative_high(row: dict | None) -> bool:
    if row is None:
        return False
    pin = float(row["pct_in"])
    pout = float(row.get("pct_out", 0.0))
    return (
        float(row["logfc"]) >= NEG_HIGH_LOGFC
        and pin >= NEG_HIGH_PCT_IN
        and (pin - pout) >= NEG_MIN_PCT_DIFF
    )


def _negative_severe(row: dict | None) -> bool:
    if row is None:
        return False
    pin = float(row["pct_in"])
    pout = float(row.get("pct_out", 0.0))
    return (
        float(row["logfc"]) >= NEG_SEVERE_LOGFC
        and pin >= NEG_SEVERE_PCT_IN
        and (pin - pout) >= NEG_MIN_PCT_DIFF
    )


def _low_positive_specific(row: dict) -> bool:
    pin = float(row["pct_in"])
    pout = float(row.get("pct_out", 0.0))
    return (
        float(row["logfc"]) > LOW_POS_MIN_LOGFC
        and LOW_POS_MIN_PCT_IN <= pin < NEGATIVE_PRESENT_PCT
        and pout <= LOW_POS_MAX_PCT_OUT
        and (pin - pout) >= LOW_POS_MIN_PCT_DIFF
    )


def check_proposal(
    proposal: str | None,
    hypotheses: list[Hypothesis],
    measurements: dict[str, dict],
) -> dict[str, object]:
    """Keep, replace, or drop a proposed name using marker measurements.

    A supporting marker has logfc above 0.5 and pct_in of at least 0.25.
    A blocking negative has pct_in of at least 0.25 and logfc of at least 1.
    The proposal stays with two supporting markers and no blocking negative.
    One other supported candidate replaces it. Any other case drops it.
    """
    by_name: dict[str, Hypothesis] = {}
    for item in hypotheses:
        by_name.setdefault(item.name, item)

    declared = list(
        dict.fromkeys(
            gene
            for item in by_name.values()
            for gene in (*item.positive, *item.support, *item.negative)
        )
    )
    resolved_measurements = dict(measurements)
    for canon, actual in resolve_gene_aliases(declared, set(resolved_measurements)).items():
        if canon != actual:
            resolved_measurements[canon] = resolved_measurements[actual]

    def support_info(item: Hypothesis) -> tuple[str, int, bool, list[str]]:
        pos_genes = list(dict.fromkeys((*item.positive, *item.support)))
        rows = [
            resolved_measurements[gene]
            for gene in pos_genes
            if gene in resolved_measurements
        ]
        support = trial_support(rows, list(item.negative), resolved_measurements)
        n_sup = int(support["n_positive_supported_detected"])
        n_low = int(support["n_positive_low_specific"])
        # Strict clean agreement still requires >=2 regular positive markers (so 88/12
        # mixed clusters are not blocked from subclustering), while proposal_support
        # includes low_pos so v10.1 calls on sparse/low-detection markers are kept.
        supported = n_sup >= 2
        blocked = bool(support["blocked_by_negative"])
        severe = bool(support["blocked_by_severe_negative"])
        neg_genes = list(support["negative_genes"])
        if supported and not blocked:
            return "clean", n_sup + n_low, False, []
        if blocked:
            return "conflict", n_sup + n_low, severe, neg_genes
        return "weak", n_sup + n_low, False, []

    info = {name: support_info(item) for name, item in by_name.items()}
    states = {name: st for name, (st, _n, _s, _g) in info.items()}
    state, prop_support, prop_severe, prop_neg_genes = (
        info.get(proposal, (None, 0, False, [])) if proposal else (None, 0, False, [])
    )
    clean = [
        name for name, item_status in states.items() if item_status == "clean" and name != proposal
    ]
    if state == "clean":
        return {
            "action": "agree",
            "name": proposal,
            "reason": "agree",
            "also_clean": clean,
            "proposal_support": prop_support,
            "severe_negative": False,
            "negative_genes": [],
        }
    if state == "conflict":
        return {
            "action": "escalate",
            "name": None,
            "reason": "conflict",
            "also_clean": clean,
            "proposal_support": prop_support,
            "severe_negative": prop_severe,
            "negative_genes": prop_neg_genes,
        }
    if len(clean) == 1:
        return {
            "action": "replace",
            "name": clean[0],
            "reason": "replace",
            "also_clean": [],
            "proposal_support": prop_support,
            "severe_negative": False,
            "negative_genes": [],
        }
    return {
        "action": "escalate",
        "name": None,
        "reason": "escalate",
        "also_clean": clean,
        "proposal_support": prop_support,
        "severe_negative": False,
        "negative_genes": [],
    }


def trial_support(positive: list[dict], negative: list[str], measurements: dict[str, dict]) -> dict:
    """Detection-aware support for marker measurements (aligned with v10.1 pos_hit & low_pos)."""
    detected = [
        row
        for row in positive
        if float(row["logfc"]) > SUPPORT_LOGFC and float(row["pct_in"]) >= NEGATIVE_PRESENT_PCT
    ]
    low_specific = [row for row in positive if _low_positive_specific(row)]
    neg_genes = [gene for gene in negative if _negative_high(measurements.get(gene))]
    severe = sum(_negative_severe(measurements.get(gene)) for gene in negative)
    mean = sum(float(row["logfc"]) for row in detected) / len(detected) if detected else None
    return {
        "n_positive_supported_detected": len(detected),
        "n_positive_low_specific": len(low_specific),
        "mean_detected_logfc": mean,
        "n_negative_high": len(neg_genes),
        "n_negative_severe": severe,
        "negative_genes": neg_genes,
        "blocked_by_negative": len(neg_genes) > 0,
        "blocked_by_severe_negative": severe > 0,
    }
