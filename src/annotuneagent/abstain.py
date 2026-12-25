# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Compare abstain policies on data with author labels.

Each cluster is sent to the name model once. The stored replies are then
settled under every policy, so the policies differ in nothing else::

    python -m annotuneagent.abstain --manifest datasets.tsv \\
        --base Qwen3.5-4B-annotune.Q6_K.gguf --output abstain.json

``datasets.tsv`` has a header row with ``path``, ``cluster_key``, ``label_key``,
``species``, and optionally ``tissue``. Each ``.h5ad`` is clustered and
log1p-normalized, and its author labels are dictionary names. Use datasets
the model was not trained on.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from anndata import AnnData

from .decide import DEFAULT_ABSTAIN_THRESHOLD, Decision, apply_abstain_threshold
from .evaluate import evaluate
from .markers import normalize_tissue, parents_for
from .workflow import ModelChain, TaskEndpoint, run
from .workflow.models import ModelCalls, _ask_model, _open_local, _preflight

logger = logging.getLogger(__name__)

# The first row is the reference the others are compared with.
POLICIES = ("current", "no_threshold", "agree", "marker")
_COUNTS = ("clusters", "named", "right", "exact", "wrong", "blank", "split", "no_reference")
_CHANGES = ("gained_right", "gained_wrong", "lost_right", "lost_wrong")


def _endpoint(policy: str, threshold: float | None, ask) -> TaskEndpoint:
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {', '.join(POLICIES)}, got {policy!r}")
    if policy == "no_threshold":
        return TaskEndpoint(ask=ask, abstain_threshold=None)
    kept = "blank" if policy == "current" else policy
    return TaskEndpoint(ask=ask, abstain_threshold=threshold, abstain_policy=kept)


class _ServerStopped(Exception):
    """The server failed several times in a row. ``run`` does not catch this."""


class _Replies:
    """The model's own answers, before any threshold. Each payload is asked once."""

    def __init__(self, models: ModelChain) -> None:
        self.endpoint = replace(models.name, abstain_threshold=None)
        self.calls = ModelCalls()
        self.seen: dict[str, tuple[Decision | None, str | None]] = {}

    def ask(self, payload: dict, threshold: float | None) -> Decision | None:
        key = json.dumps(payload, sort_keys=True)
        if key not in self.seen:
            from . import workflow

            self.seen[key] = _ask_model(self.endpoint, payload, workflow.fetch_name, self.calls)
            if self.calls.stopped is not None:
                raise _ServerStopped(self.calls.stopped)
        decision, error = self.seen[key]
        if error is not None:
            # Every policy sees the same failure.
            raise RuntimeError(error)
        if decision is None:
            return None
        return apply_abstain_threshold(decision, decision.margin, threshold)


def compare_abstain(
    adata: AnnData,
    cluster_key: str,
    label_key: str,
    *,
    models: ModelChain,
    species: str,
    tissue: str | Sequence[str] | None = None,
    policies: Sequence[str] = POLICIES,
    **run_options: Any,
) -> dict[str, Any]:
    """Run each policy on ``adata`` and count right, wrong, and blank clusters.

    ``current`` is the threshold of ``models`` with no fallback, ``no_threshold``
    turns the threshold off, and ``agree`` and ``marker`` are the values of
    ``TaskEndpoint(abstain_policy=...)``. A name counts as right when it is the
    majority author label of the cluster, its parent, or its child.
    ``gained_right`` and ``gained_wrong`` are clusters named under a policy and
    not under the first one. ``adata`` is not changed.
    """
    chosen = list(dict.fromkeys(policies))
    if not chosen:
        raise ValueError("policies is empty")
    tissue = normalize_tissue(tissue, species)
    parents = parents_for(species=species, tissue=tissue)
    threshold = models.name.abstain_threshold
    if models.name.ask is None:
        _preflight(models)
        _open_local(models)
    replies = _Replies(models)
    rows: dict[str, list[dict[str, Any]]] = {}
    for policy in chosen:
        limit = None if policy == "no_threshold" else threshold
        endpoint = _endpoint(policy, threshold, lambda payload, t=limit: replies.ask(payload, t))
        part = adata.copy()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                report = run(
                    part,
                    cluster_key,
                    species=species,
                    tissue=tissue,
                    models=ModelChain(name=endpoint),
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
        rows[policy] = scored["clusters"]  # type: ignore[assignment]
    base = rows[chosen[0]]
    return {
        "threshold": threshold,
        "asked": len(replies.seen),
        "failed": sum(error is not None for _reply, error in replies.seen.values()),
        "policies": {policy: _count(rows[policy], base) for policy in chosen},
        "clusters": [
            {
                "cluster": base[index]["cluster"],
                "n_cells": base[index]["n_cells"],
                "reference": base[index]["reference"],
                **{policy: rows[policy][index]["predicted"] for policy in chosen},
            }
            for index in range(len(base))
        ],
    }


def _count(rows: list[dict[str, Any]], base: list[dict[str, Any]]) -> dict[str, int]:
    found = dict.fromkeys((*_COUNTS, *_CHANGES), 0)
    for row, before in zip(rows, base, strict=True):
        found["clusters"] += 1
        named, had = row["status"] == "label", before["status"] == "label"
        found["named"] += named
        found["blank"] += row["status"] == "uncertain"
        found["split"] += row["status"] == "mixed"
        if row["reference"] is None:
            found["no_reference"] += 1
            continue
        found["right"] += bool(row["coarse"])
        found["exact"] += bool(row["exact"])
        found["wrong"] += named and not row["coarse"]
        if named and not had:
            found["gained_right" if row["coarse"] else "gained_wrong"] += 1
        elif had and not named:
            found["lost_right" if before["coarse"] else "lost_wrong"] += 1
    return found


def pool_counts(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Sum the counts of several ``compare_abstain`` results."""
    total: dict[str, dict[str, int]] = {}
    for result in results:
        for policy, counts in result["policies"].items():
            into = total.setdefault(policy, dict.fromkeys(counts, 0))
            for key, value in counts.items():
                into[key] += value
    return total


def format_counts(total: dict[str, dict[str, int]]) -> str:
    """One line per policy. Precision is right names over names with a reference."""
    head = f"{'policy':<14}{'named':>7}{'right':>7}{'exact':>7}{'wrong':>7}{'blank':>7}{'precision':>11}"
    lines = [f"{head}{'gained right/wrong':>20}{'lost right/wrong':>18}"]
    for policy, row in total.items():
        judged = row["right"] + row["wrong"]
        precision = f"{100 * row['right'] / judged:.1f}%" if judged else "-"
        gained = f"{row['gained_right']}/{row['gained_wrong']}"
        lost = f"{row['lost_right']}/{row['lost_wrong']}"
        lines.append(
            f"{policy:<14}{row['named']:>7}{row['right']:>7}{row['exact']:>7}{row['wrong']:>7}{row['blank']:>7}"
            f"{precision:>11}{gained:>20}{lost:>18}"
        )
    return "\n".join(lines)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = {"path", "cluster_key", "label_key", "species"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
        rows = [{key: (value or "").strip() for key, value in row.items() if key} for row in reader]
    for row in rows:
        # A relative path is relative to the manifest, not to the shell.
        row["file"] = str((path.parent / Path(row["path"]).expanduser()).resolve())
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m annotuneagent.abstain",
        description="Compare abstain policies on datasets with author labels.",
    )
    parser.add_argument("--manifest", type=Path, required=True, help="TSV, one dataset per row")
    parser.add_argument("--output", type=Path, required=True, help="JSON, rewritten per dataset")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--base", help="merged name GGUF")
    where.add_argument("--name-url", help="llama-server that already has the weights")
    parser.add_argument("--server", help="local server address used with --base")
    parser.add_argument("--abstain-threshold", type=float, default=DEFAULT_ABSTAIN_THRESHOLD)
    args = parser.parse_args(argv)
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
            result = compare_abstain(
                sc.read_h5ad(row["file"]),
                row["cluster_key"],
                row["label_key"],
                models=models,
                species=row["species"],
                tissue=row.get("tissue") or None,
            )
        except RuntimeError as exc:
            print(f"stopped at {row['path']}: {exc}", file=sys.stderr)
            print(f"{len(results)} datasets are in {args.output}", file=sys.stderr)
            return 1
        except (ValueError, KeyError, OSError) as exc:
            # One unreadable dataset does not end a long comparison. A dead server does.
            logger.warning("skipped %s: %s", row["path"], exc)
            skipped.append({"path": row["path"], "error": str(exc)})
        else:
            results.append({"path": row["path"], **result})
        pooled = pool_counts(results)
        args.output.write_text(
            json.dumps({"pooled": pooled, "datasets": results, "skipped": skipped}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if not results:
        print("no dataset was compared", file=sys.stderr)
        return 2
    print(format_counts(pool_counts(results)))
    failed = sum(result["failed"] for result in results)
    if failed or skipped:
        print(f"{failed} model calls failed, {len(skipped)} datasets skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
