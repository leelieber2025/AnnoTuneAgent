# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Compare evidence classes on data with author labels.

Each arm removes a class of evidence from the model prompt and from the rules::

    python -m annotuneagent.ablate --manifest datasets.tsv \\
        --base Qwen3.5-4B-annotune.Q6_K.gguf --output ablation.json

The manifest is the one ``annotuneagent.abstain`` reads. Use datasets the model
was not trained on.

The released model was trained with every class. An arm that removes one is
also a prompt the model did not see in training, so a drop here mixes the worth
of that class with the unfamiliar prompt. For a paper, fine-tune one model per arm on
prompts passed through ``mask_payload``, then run each with ``--arms``.
``top_genes`` keeps the detection rates of the leading genes in every arm.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import logging
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from anndata import AnnData

from .abstain import _count, _read_manifest, _Replies, _ServerStopped, pool_counts
from .decide import DEFAULT_ABSTAIN_THRESHOLD, GENE_HEAD
from .evaluate import _ancestors, evaluate
from .markers import normalize_tissue, parents_for
from .workflow import ModelChain, TaskEndpoint, dictionary_hypotheses, run
from .workflow.models import _open_local, _preflight

logger = logging.getLogger(__name__)

LOW, ABSENT, NEGATIVE, UNMEASURED = "low", "absent", "negative", "unmeasured"
ALL = frozenset({LOW, ABSENT, NEGATIVE, UNMEASURED})
_FIELDS = {
    LOW: ("low_pos",),
    ABSENT: ("absent_pos",),
    NEGATIVE: ("neg_high", "neg_low"),
    UNMEASURED: ("unmeasured_pos",),
}


@dataclass(frozen=True)
class Arm:
    """``keep`` is the evidence besides enriched positives. ``block`` turns the absent rule on.

    ``rule_negative`` keeps negatives in the marker score and the check rule
    when ``keep`` takes them out of the prompt.
    """

    keep: frozenset[str] = ALL
    block: bool = False
    rule_negative: bool = False
    model: bool = True


# The first arm is the reference the others are compared with.
ARMS: dict[str, Arm] = {
    "full": Arm(),
    # Added one at a time.
    "high_only": Arm(frozenset({UNMEASURED})),
    "high_low": Arm(frozenset({UNMEASURED, LOW})),
    # Negatives without low-detection and absent markers: everywhere, or in the rules only.
    "high_neg": Arm(frozenset({UNMEASURED, NEGATIVE})),
    "high_neg_rule": Arm(frozenset({UNMEASURED}), rule_negative=True),
    # Left out one at a time. high_only, high_low, no_negative, full adds them in order.
    "no_negative": Arm(ALL - {NEGATIVE}),
    "no_low": Arm(ALL - {LOW}),
    "no_absent": Arm(ALL - {ABSENT}),
    "no_unmeasured": Arm(ALL - {UNMEASURED}),
    # The check rule reads absent markers too.
    "absent_rule": Arm(block=True),
    # Marker score alone.
    "marker_only": Arm(model=False),
}


def mask_payload(payload: dict[str, Any], keep: Collection[str]) -> dict[str, Any]:
    """Copy of a name-model payload without the evidence classes outside ``keep``.

    A removed class is an empty list, which is how a prompt with no such gene
    looks. A candidate that only that class supported leaves
    ``dictionary_hits``, and a gene listed only because of it leaves
    ``top_genes``. When this is used on training prompts, a target that is no
    longer in ``dictionary_hits`` has to become ``escalate``.
    """
    unknown = set(keep) - ALL
    if unknown:
        raise ValueError(f"unknown evidence {sorted(unknown)}; use {', '.join(sorted(ALL))}")
    gone = ALL - set(keep)
    masked = copy.deepcopy(payload)
    if not gone:
        return masked
    hits = []
    for hit in masked["dictionary_hits"]:
        for name in gone:
            for field in _FIELDS[name]:
                if field == "unmeasured_pos":
                    # The payload omits this field when it is empty.
                    hit.pop(field, None)
                else:
                    hit[field] = []
        if hit["pos_hit"] or len(hit["low_pos"]) >= 2:
            hits.append(hit)
    masked["dictionary_hits"] = hits
    named = {
        gene
        for hit in hits
        for field in ("pos_hit", "low_pos", "absent_pos", "neg_high", "neg_low")
        for gene in hit[field]
    }
    top = masked["top_genes"]
    masked["top_genes"] = top[:GENE_HEAD] + [row for row in top[GENE_HEAD:] if row["g"] in named]
    return masked


def compare_evidence(
    adata: AnnData,
    cluster_key: str,
    label_key: str,
    *,
    models: ModelChain,
    species: str,
    tissue: str | Sequence[str] | None = None,
    arms: Sequence[str] = tuple(ARMS),
    **run_options: Any,
) -> dict[str, Any]:
    """Run each arm on ``adata`` and count right, wrong, and blank clusters.

    A name is right when it is the majority author label of the cluster, its
    parent, or its child. ``prompts_changed`` is how many prompts of the arm
    the first arm did not send. An arm with few cannot show a difference made
    by the model. ``margin`` is the model's margin before the threshold. ``adata`` is
    not changed.
    """
    chosen = list(dict.fromkeys(arms))
    unknown = [arm for arm in chosen if arm not in ARMS]
    if unknown or not chosen:
        raise ValueError(f"arms must be some of {', '.join(ARMS)}, got {unknown or 'none'}")
    tissue = normalize_tissue(tissue, species)
    parents = parents_for(species=species, tissue=tissue)
    hypotheses = run_options.pop("hypotheses", None) or dictionary_hypotheses(species, tissue)
    without_negative = [replace(item, negative=()) for item in hypotheses]
    threshold = models.name.abstain_threshold
    if models.name.ask is None and any(ARMS[arm].model for arm in chosen):
        _preflight(models)
        _open_local(models)
    replies = _Replies(models)
    rows: dict[str, list[dict[str, Any]]] = {}
    margins: dict[str, dict[str, float]] = {}
    prompts: dict[str, list[str]] = {}
    for name in chosen:
        arm = ARMS[name]
        prompts[name] = []

        def ask(payload: dict, arm: Arm = arm, name: str = name):
            masked = mask_payload(payload, arm.keep)
            prompts[name].append(json.dumps(masked, sort_keys=True))
            return replies.ask(masked, threshold)

        endpoint = TaskEndpoint(
            ask=ask,
            abstain_threshold=threshold,
            abstain_policy=models.name.abstain_policy,
            absent_policy="block" if arm.block else "ignore",
            evidence="full",
            use_low_pos=LOW in arm.keep,
        )
        part = adata.copy()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                report = run(
                    part,
                    cluster_key,
                    species=species,
                    tissue=tissue,
                    # Without negatives, the prompt, the check, and the marker score all lose them.
                    hypotheses=hypotheses
                    if NEGATIVE in arm.keep or arm.rule_negative
                    else without_negative,
                    models=ModelChain(name=endpoint) if arm.model else None,
                    **run_options,
                )
        except _ServerStopped as exc:
            raise RuntimeError(f"the comparison needs every reply: {exc}") from exc
        scored = evaluate(
            report["records"],
            part,
            cluster_key,
            label_key,
            parents=parents,
            prediction_key=report["label_key"] or "annotune_label",
        )
        rows[name] = scored["clusters"]  # type: ignore[assignment]
        margins[name] = _margins(report["records"])
    base = rows[chosen[0]]
    # Negatives leave through the dictionary, so compare whole prompts between arms.
    sent = set(prompts[chosen[0]])
    changed = {name: sum(text not in sent for text in prompts[name]) for name in chosen}
    return {
        "threshold": threshold,
        "asked": len(replies.seen),
        "failed": sum(error is not None for _reply, error in replies.seen.values()),
        "policies": {
            name: {**_count(rows[name], base), "prompts_changed": changed[name]} for name in chosen
        },
        "clusters": [
            {
                "cluster": base[index]["cluster"],
                "n_cells": base[index]["n_cells"],
                "reference": base[index]["reference"],
                **{name: rows[name][index]["predicted"] for name in chosen},
                "right": {name: bool(rows[name][index]["coarse"]) for name in chosen},
                "margin": {name: margins[name].get(base[index]["cluster"]) for name in chosen},
            }
            for index in range(len(base))
        ],
    }


def _margins(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    found = {}
    for record in records:
        for step in record.get("rounds") or []:
            if step.get("step") == "name" and step.get("margin") is not None:
                found[str(record["cluster"])] = float(step["margin"])
    return found


GRAINS = ("exact", "coarser", "finer", "wrong", "blank")


def _grain(row: dict[str, Any], arm: str, parents: dict[str, str]) -> str:
    name, reference = row[arm], row["reference"]
    if name is None:
        return "blank"
    if name == reference:
        return "exact"
    if not row["right"][arm]:
        return "wrong"
    return "coarser" if name in _ancestors(reference, parents) else "finer"


def reference_quality(obs: Any, cluster_key: str, label_key: str) -> dict[str, tuple[float, float]]:
    """Per cluster: the share of cells with an author label, and the majority's share of those."""
    clusters = obs[cluster_key].astype(str)
    labels = obs[label_key].astype(object)
    known = labels.notna() & ~labels.astype(str).str.strip().str.lower().isin(["", "nan"])
    found = {}
    for cluster, cells in known.groupby(clusters):
        votes = labels[cells.index[cells]].astype(str).value_counts()
        top = float(votes.iloc[0] / votes.sum()) if len(votes) else 0.0
        found[str(cluster)] = (float(cells.mean()), top)
    return found


def rescore(
    saved: dict[str, Any],
    manifest: Sequence[dict[str, str]],
    *,
    min_labeled: float = 0.0,
    min_purity: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Split ``right`` of a saved comparison into exact, coarser, and finer names.

    ``right`` accepts the parent of the reference, so an arm can gain by
    naming T cell where another tries a subtype. No model is called. The
    returned results have ``right`` set to an exact match.

    The reference is the majority among labeled cells, so a few labeled cells
    can stand for a whole cluster. ``min_labeled`` and ``min_purity`` leave
    out clusters below that share of labeled cells, or of one label among
    them. They read ``obs`` from each h5ad.
    """
    where = {row["path"]: row for row in manifest}
    total = {arm: dict.fromkeys(GRAINS, 0) for arm in saved["arms"]}
    exact = []
    for result in saved["datasets"]:
        row = where[result["path"]]
        species = row["species"]
        tissue = normalize_tissue(row.get("tissue") or None, species)
        parents = parents_for(species=species, tissue=tissue)
        quality = None
        if min_labeled > 0 or min_purity > 0:
            import anndata as ad

            backed = ad.read_h5ad(row["file"], backed="r")
            quality = reference_quality(backed.obs, row["cluster_key"], row["label_key"])
            backed.file.close()
        clusters = []
        for item in result["clusters"]:
            if quality is not None:
                labeled, purity = quality.get(str(item["cluster"]), (0.0, 0.0))
                if labeled < min_labeled or purity < min_purity:
                    item = {**item, "reference": None}
            grains = {arm: _grain(item, arm, parents) for arm in total}
            clusters.append(
                {
                    **item,
                    "right": {arm: g == "exact" for arm, g in grains.items()},
                    "grain": grains,
                }
            )
            if item["reference"] is not None:
                for arm, grain in grains.items():
                    total[arm][grain] += 1
        exact.append({**result, "clusters": clusters})
    return exact, total


def format_rescore(exact: Sequence[dict[str, Any]], total: dict[str, dict[str, int]]) -> str:
    base = next(iter(total))
    lines = [
        f"{'arm':<15}"
        + "".join(f"{g:>9}" for g in GRAINS)
        + f"{'exact%':>9}  exact, right, wrong vs {base}"
    ]
    for arm, row in total.items():
        size = sum(row.values())
        text = ""
        if arm != base:
            groups = (("exact",), ("exact", "coarser", "finer"), ("wrong",))
            text = "   ".join(
                _points(paired_difference(_as(exact, group), arm, base)) for group in groups
            )
        rate = f"{100 * row['exact'] / size:.1f}" if size else "-"
        lines.append(f"{arm:<15}" + "".join(f"{row[g]:>9}" for g in GRAINS) + f"{rate:>9}  {text}")
    return "\n".join(lines)


def _as(results: Sequence[dict[str, Any]], grains: Collection[str]) -> list[dict[str, Any]]:
    """The results with ``right`` true for these grains."""
    return [
        {
            "clusters": [
                {**row, "right": {arm: grain in grains for arm, grain in row["grain"].items()}}
                for row in result["clusters"]
            ]
        }
        for result in results
    ]


def _points(change: dict[str, float] | None) -> str:
    if change is None:
        return ""
    text = f"{100 * change['difference']:+.1f}"
    if "low" in change:
        text += f" ({100 * change['low']:+.1f}, {100 * change['high']:+.1f})"
    return text


def paired_difference(
    results: Sequence[dict[str, Any]], arm: str, base: str, *, draws: int = 2000, seed: int = 0
) -> dict[str, float] | None:
    """Right-rate of ``arm`` minus ``base``, with a 95% interval over datasets.

    Whole datasets are resampled, because clusters of one dataset are not
    independent. Under five datasets there is no interval. A blank cluster is
    not right. Clusters with no reference label are left out.
    """
    sums, sizes = [], []
    for result in results:
        judged = [row["right"] for row in result["clusters"] if row["reference"] is not None]
        if judged:
            sums.append(sum(int(row[arm]) - int(row[base]) for row in judged))
            sizes.append(len(judged))
    if not sizes:
        return None
    total, size = np.asarray(sums, dtype=float), np.asarray(sizes, dtype=float)
    found = {"difference": float(total.sum() / size.sum())}
    if len(sizes) >= 5:
        pick = np.random.default_rng(seed).integers(0, len(sizes), (draws, len(sizes)))
        rates = total[pick].sum(axis=1) / size[pick].sum(axis=1)
        found["low"], found["high"] = (float(x) for x in np.quantile(rates, [0.025, 0.975]))
    return found


def format_arms(results: Sequence[dict[str, Any]]) -> str:
    """One line per arm. ``right%`` counts blanks as not right. ``precision`` leaves them out."""
    total = pool_counts(results)
    base = next(iter(total))
    lines = [
        f"{'arm':<15}{'named':>7}{'right':>7}{'wrong':>7}{'blank':>7}{'right%':>8}{'precision':>11}"
        f"{'prompts':>9}  vs {base} (points, 95% CI)"
    ]
    for arm, row in total.items():
        judged = row["clusters"] - row["no_reference"]
        named = row["right"] + row["wrong"]
        rate = f"{100 * row['right'] / judged:.1f}" if judged else "-"
        precision = f"{100 * row['right'] / named:.1f}%" if named else "-"
        text = "" if arm == base else _points(paired_difference(results, arm, base))
        lines.append(
            f"{arm:<15}{row['named']:>7}{row['right']:>7}{row['wrong']:>7}{row['blank']:>7}"
            f"{rate:>8}{precision:>11}{row['prompts_changed']:>9}  {text}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m annotuneagent.ablate",
        description="Compare evidence classes on datasets with author labels.",
    )
    parser.add_argument("--manifest", type=Path, required=True, help="TSV, one dataset per row")
    parser.add_argument("--output", type=Path, help="JSON, rewritten per dataset")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--base", help="merged name GGUF")
    where.add_argument(
        "--rescore",
        type=Path,
        metavar="JSON",
        help="split the right names of a saved output into exact, coarser, and finer; no model",
    )
    parser.add_argument(
        "--min-labeled", type=float, default=0.0, help="with --rescore: share of cells labeled"
    )
    parser.add_argument(
        "--min-purity", type=float, default=0.0, help="with --rescore: share of the majority label"
    )
    where.add_argument("--name-url", help="llama-server that already has the weights")
    parser.add_argument("--server", help="local server address used with --base")
    parser.add_argument("--abstain-threshold", type=float, default=DEFAULT_ABSTAIN_THRESHOLD)
    parser.add_argument(
        "--arms", default=",".join(ARMS), help="comma-separated; the first is the reference"
    )
    args = parser.parse_args(argv)
    if args.rescore:
        saved = json.loads(args.rescore.read_text(encoding="utf-8"))
        exact, total = rescore(
            saved,
            _read_manifest(args.manifest),
            min_labeled=args.min_labeled,
            min_purity=args.min_purity,
        )
        before = sum(c["reference"] is not None for d in saved["datasets"] for c in d["clusters"])
        kept = sum(c["reference"] is not None for d in exact for c in d["clusters"])
        print(f"{kept} of {before} clusters with a reference are scored")
        print(format_rescore(exact, total))
        return 0
    if args.output is None:
        parser.error("--output is required")
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    if not arms or set(arms) - set(ARMS):
        parser.error(f"--arms must be some of {', '.join(ARMS)}")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    import scanpy as sc

    models = ModelChain(
        name=TaskEndpoint(
            url=args.name_url,
            base=args.base or "",
            server=args.server,
            abstain_threshold=args.abstain_threshold,
        )
    )
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    rows = _read_manifest(args.manifest)
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['path']}", file=sys.stderr, flush=True)
        try:
            result = compare_evidence(
                sc.read_h5ad(row["file"]),
                row["cluster_key"],
                row["label_key"],
                models=models,
                species=row["species"],
                tissue=row.get("tissue") or None,
                arms=arms,
            )
        except RuntimeError as exc:
            print(f"stopped at {row['path']}: {exc}", file=sys.stderr)
            return 1
        except (ValueError, KeyError, OSError) as exc:
            logger.warning("skipped %s: %s", row["path"], exc)
            skipped.append({"path": row["path"], "error": str(exc)})
        else:
            results.append({"path": row["path"], **result})
        differences = {arm: paired_difference(results, arm, arms[0]) for arm in arms[1:]}
        saved = {
            "arms": arms,
            "pooled": pool_counts(results),
            "differences": differences,
            "datasets": results,
            "skipped": skipped,
        }
        args.output.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    if not results:
        print("no dataset was compared", file=sys.stderr)
        return 2
    print(format_arms(results))
    failed = sum(result["failed"] for result in results)
    if failed or skipped:
        print(f"{failed} model calls failed, {len(skipped)} datasets skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
