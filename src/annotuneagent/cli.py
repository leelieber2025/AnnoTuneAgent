# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Read an h5ad, score clusters, write JSON."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import scanpy as sc

from ._version import __version__
from .decide import DEFAULT_ABSTAIN_THRESHOLD
from .evaluate import evaluate
from .hypotheses import Hypothesis
from .local_lora import packaged_tokenizer
from .markers import (
    hypotheses_from_names,
    marker_names,
    normalize_tissue,
    parents_for,
    suggest_tissues,
    tissue_pages,
)
from .prepare import install_hint, prepare, write_h5ad
from .workflow import ModelChain, TaskEndpoint, dictionary_hypotheses, run
from .workflow.models import ABSTAIN_POLICIES


def _parse_abstain_threshold(raw: str) -> float | None:
    if raw.strip().lower() in {"none", "off", "disable", "disabled"}:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a float or 'none', got {raw!r}") from exc


def _endpoint(
    url: str | None,
    adapter: str | None,
    base: str,
    maxlen: int,
    tokenizer: str | None,
    server: str | None,
    abstain_threshold: float | None = DEFAULT_ABSTAIN_THRESHOLD,
    abstain_policy: str = "blank",
    absent_policy: str = "ignore",
    evidence: str = "high_neg",
) -> TaskEndpoint:
    return TaskEndpoint(
        url=url,
        adapter=adapter,
        base=base,
        maxlen=maxlen,
        tokenizer=tokenizer,
        server=server,
        abstain_threshold=abstain_threshold,
        abstain_policy=abstain_policy,
        absent_policy=absent_policy,
        evidence=evidence,
    )


def _models(args, parser) -> ModelChain | None:
    specified = [
        args.name_url,
        args.name_adapter,
    ]
    if not any(specified) and not args.base:
        return None
    escalate_url = getattr(args, "escalate_url", None)
    escalate_model = getattr(args, "escalate_model", None) or ""
    evidence = getattr(args, "evidence", "high_neg")
    escalate = TaskEndpoint(url=escalate_url, model=escalate_model) if escalate_url else None
    if args.base and not any(specified):
        return ModelChain(
            name=_endpoint(
                None,
                None,
                args.base,
                3072,
                packaged_tokenizer(),
                args.server,
                args.abstain_threshold,
                args.abstain_policy,
                args.absent_policy,
                evidence,
            ),
            escalate=escalate,
        )
    if args.name_adapter:
        if args.name_url:
            parser.error("local adapters cannot be combined with --name-url")
        if args.base is None:
            parser.error("local adapters require --base GGUF")
    return ModelChain(
        name=_endpoint(
            args.name_url,
            args.name_adapter,
            args.base or "",
            3072,
            packaged_tokenizer(),
            args.server,
            args.abstain_threshold,
            args.abstain_policy,
            args.absent_policy,
            evidence,
        ),
        escalate=escalate,
    )


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.expanduser().resolve() == right.expanduser().resolve()
    except OSError:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _reject_same_path(parser: argparse.ArgumentParser, args) -> None:
    """Refuse to replace an input, or to use one path for two outputs."""
    outputs = [path for path in (args.output, args.output_h5ad) if path is not None]
    if args.output is not None:
        outputs.append(args.output.with_name(args.output.stem + ".markers.pdf"))
    inputs = [
        path
        for path in (args.input, args.hypotheses, args.catalog, args.raw, args.solo_expected_rates)
        if isinstance(path, Path)
    ]
    for dest in outputs:
        for source in inputs:
            if _same_file(dest, source):
                parser.error(f"{dest} is the same file as {source}")
    seen: list[Path] = []
    for dest in outputs:
        if any(_same_file(dest, earlier) for earlier in seen):
            parser.error(f"{dest} is used for more than one output")
        seen.append(dest)


def _gene_field(item: dict, key: str, index: int) -> tuple[str, ...]:
    value = item.get(key) or []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(gene, str) for gene in value):
        raise ValueError(f"hypothesis {index}: {key!r} must be a list of gene symbols")
    return tuple(value)


def _hypotheses_from_file(path: Path) -> list[Hypothesis]:
    # utf-8-sig: UTF-8 with or without the byte-order mark Windows editors add.
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError("hypotheses file must be a JSON list")
    hypotheses: list[Hypothesis] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError(f"hypothesis {index}: needs a name")
        hypotheses.append(
            Hypothesis(
                str(item["name"]),
                positive=_gene_field(item, "positive", index),
                negative=_gene_field(item, "negative", index),
                support=_gene_field(item, "support", index),
                requires_any=_gene_field(item, "requires_any", index),
            )
        )
    return hypotheses


# Bad input, a missing file, or a missing package. The message says what to change.
_USER_ERRORS = (ValueError, KeyError, OSError, ImportError, RuntimeError)
EXIT_USAGE = 2
EXIT_MODEL_FAILED = 3


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Exit 2 for an input error, 3 when every model call failed."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except _USER_ERRORS as exc:
        if args.debug:
            raise
        # str(KeyError) is the repr of its message.
        text = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"annotuneagent: error: {text or type(exc).__name__}", file=sys.stderr)
        print("Pass --debug for the full traceback.", file=sys.stderr)
        return EXIT_USAGE


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotuneagent")
    parser.add_argument("--version", action="version", version=f"annotuneagent {__version__}")
    parser.add_argument("--debug", action="store_true", help="show the full traceback of an error")
    parser.add_argument("--input", type=Path, help="count or clustered .h5ad")
    parser.add_argument(
        "--cluster-key", help="obs column of clusters; default leiden after --prepare"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON report; a .markers.pdf is written beside it when markers pass validation",
    )
    parser.add_argument(
        "--prepare", action="store_true", help="filter, select genes, and cluster before annotation"
    )
    parser.add_argument(
        "--batch-key", help="obs column for per-sample QC, HVG, and ambient subtraction"
    )
    parser.add_argument(
        "--batch-correction",
        choices=["none", "harmony", "combat", "scanorama", "scvi", "scvi+harmony"],
        default="none",
        help=(
            "neighbor representation for Leiden and UMAP; "
            "scvi and scvi+harmony use raw counts and can use GPU"
        ),
    )
    parser.add_argument("--doublet-method", choices=["none", "scrublet", "solo"], default="none")
    parser.add_argument(
        "--doublet-chip",
        choices=["10k", "20k"],
        default="10k",
        help=(
            "multiplet rate for Scrublet and SOLO from recovered cells: "
            "10k is 0.8%% per 1,000, 20k is 0.4%% per 1,000"
        ),
    )
    parser.add_argument(
        "--solo-expected-rates",
        type=Path,
        help="JSON map of sample to expected doublet fraction; requires --doublet-method solo",
    )
    parser.add_argument(
        "--scvi-model-dir", type=Path, help="save the trained scVI integration model"
    )
    parser.add_argument(
        "--denoise", action="store_true", help="subtract ambient RNA with AmbiDose; requires --raw"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        help=(
            "unfiltered counts for AmbiDose: one matrix, or a parent folder "
            "with one sample subfolder each (raw_feature_bc_matrix.h5)"
        ),
    )
    parser.add_argument("--resolution", type=float, help="Leiden resolution; default 0.4")
    parser.add_argument(
        "--n-pcs",
        type=int,
        help="PCA count, or the scVI latent size; default is the variance elbow, or 30 for scvi and scvi+harmony",
    )
    parser.add_argument("--n-top-genes", type=int, help="highly variable genes; default 2000")
    parser.add_argument(
        "--norm",
        choices=["log1p", "shifted"],
        default="log1p",
        help="log1p scales to 10000 counts; shifted scales to the median library size",
    )
    parser.add_argument(
        "--scfair", action="store_true", help="use scFair for variable genes and the resolution"
    )
    parser.add_argument(
        "--max-pct-mt",
        type=float,
        help="mitochondrial percent cap from 0 to 100; 10 means 10%%",
    )
    parser.add_argument("--output-h5ad", type=Path, help="write workflow labels to this .h5ad")
    parser.add_argument(
        "--types",
        action="append",
        help="built-in dictionary name; repeat for each candidate",
    )
    parser.add_argument(
        "--targeted-panel",
        action="store_true",
        help="normalize marker scores by measured markers for targeted gene panels",
    )
    parser.add_argument("--hypotheses", type=Path, help="JSON list of {name, positive, negative}")
    parser.add_argument(
        "--catalog",
        type=Path,
        help="extra dictionary types scored when a cluster is unresolved; with --species, the species dictionary",
    )
    parser.add_argument(
        "--species",
        choices=["human", "mouse"],
        help="human or mouse; required for --prepare, --tissue, and --types",
    )
    parser.add_argument(
        "--tissue",
        action="append",
        help="tissue page added to the core dictionary; repeat or separate pages with commas",
    )
    parser.add_argument(
        "--list-tissues",
        action="store_true",
        help="print tissue pages and exit; with --author-tissue, print the matching pages",
    )
    parser.add_argument(
        "--author-tissue",
        help="author tissue phrase, such as DRG; pass the printed pages with --tissue",
    )
    parser.add_argument("--label-key", help="author labels in obs, used only for evaluation")
    parser.add_argument("--min-margin", type=float, default=None)
    parser.add_argument(
        "--server",
        help="server root, default http://127.0.0.1:8080; reuse requires matching GGUF and adapters",
    )
    parser.add_argument("--name-url", help="name adapter server root")
    parser.add_argument(
        "--abstain-threshold",
        type=_parse_abstain_threshold,
        default=DEFAULT_ABSTAIN_THRESHOLD,
        help="override retest to escalate when action logit margin is below this threshold, or 'none' to disable (default: 0.5)",
    )
    parser.add_argument(
        "--absent-policy",
        choices=("ignore", "block"),
        default="ignore",
        help=(
            "block lets the check rule drop a name when at least half of its measured positive "
            "markers are absent here and expressed in other cells"
        ),
    )
    parser.add_argument(
        "--abstain-policy",
        choices=ABSTAIN_POLICIES,
        default="blank",
        help=(
            "when the model abstains: blank leaves no title, agree writes a low-margin name that "
            "the markers and the check rule support, marker also writes a specific marker label, "
            "parent backs off to the common dictionary parent when low-margin name and markers differ"
        ),
    )
    parser.add_argument(
        "--evidence",
        choices=("high_neg", "high_only", "full"),
        default="high_neg",
        help=(
            "evidence classes passed to the name model and rules: high_neg (default; enriched "
            "positive, unmeasured, and negative markers), high_only (without negative markers), "
            "or full (all evidence classes including low_pos and absent_pos)"
        ),
    )
    parser.add_argument(
        "--escalate-url",
        help=(
            "optional OpenAI-compatible chat completions URL called only when the local name model "
            "abstains (reads ANNOTUNE_ESCALATE_API_KEY only)"
        ),
    )
    parser.add_argument(
        "--escalate-model",
        help="model name sent to --escalate-url",
    )
    parser.add_argument("--name-adapter", help="name LoRA GGUF loaded on the base")
    parser.add_argument(
        "--base",
        help="merged name GGUF, or the base used with --name-adapter",
    )
    return parser


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.list_tissues:
        pages = (
            suggest_tissues(args.author_tissue, args.species)
            if args.author_tissue
            else tissue_pages(args.species)
        )
        sys.stdout.write("\n".join(pages) + ("\n" if pages else ""))
        return 0
    if args.input is None or args.output is None:
        parser.error("--input and --output are required")
    if args.tissue is not None:
        if args.species is None:
            parser.error("--tissue requires --species")
        try:
            args.tissue = normalize_tissue(args.tissue, args.species)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.prepare:
        prepare_options = [
            name
            for name, used in (
                ("--batch-key", args.batch_key is not None),
                ("--batch-correction", args.batch_correction != "none"),
                ("--doublet-method", args.doublet_method != "none"),
                ("--doublet-chip", args.doublet_chip != "10k"),
                ("--solo-expected-rates", args.solo_expected_rates is not None),
                ("--scvi-model-dir", args.scvi_model_dir is not None),
                ("--denoise", args.denoise),
                ("--raw", args.raw is not None),
                ("--resolution", args.resolution is not None),
                ("--n-pcs", args.n_pcs is not None),
                ("--n-top-genes", args.n_top_genes is not None),
                ("--norm", args.norm != "log1p"),
                ("--scfair", args.scfair),
                ("--max-pct-mt", args.max_pct_mt is not None),
            )
            if used
        ]
        if prepare_options:
            parser.error(f"{', '.join(prepare_options)} require --prepare")
    if args.raw is not None and not args.denoise:
        parser.error("--raw requires --denoise")
    if args.author_tissue and args.tissue is None:
        pages = suggest_tissues(args.author_tissue, args.species)
        parser.error("choose tissue pages with --tissue: " + ", ".join(pages))
    if args.author_tissue and args.tissue is not None:
        pages = suggest_tissues(args.author_tissue, args.species)
        full = tissue_pages(args.species)
        chosen = [args.tissue] if isinstance(args.tissue, str) else list(args.tissue)
        outside = [page for page in chosen if page not in pages]
        if pages != full and outside:
            print(
                f"author source {args.author_tissue!r} matches {', '.join(pages)}; "
                f"this run uses --tissue {', '.join(chosen)}",
                file=sys.stderr,
            )

    if args.types is not None and args.hypotheses is not None:
        parser.error("cannot combine --types and --hypotheses")
    if args.types is None and args.hypotheses is None and args.species is None:
        parser.error("pass --species, --types, or --hypotheses")
    if args.prepare:
        if args.species is None:
            parser.error("--prepare requires --species")
        if args.denoise and args.raw is None:
            parser.error("No unfiltered droplet matrix. Pass --raw, or omit --denoise.")
        cluster_key = args.cluster_key or "leiden"
    elif args.cluster_key is None:
        parser.error("--cluster-key is required")
    else:
        cluster_key = args.cluster_key
    models = _models(args, parser)
    if models is not None and args.output_h5ad is None:
        parser.error("model endpoints require --output-h5ad")
    # Fail now. Prepare and the models can run for a long time before anything is written.
    _reject_same_path(parser, args)
    for path in (args.output, args.output_h5ad):
        if path is None:
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(f"cannot create {path.parent}: {exc}")
        if not os.access(path.parent, os.W_OK):
            parser.error(f"cannot write to {path.parent}")

    for flag, path in (
        ("--input", args.input),
        ("--hypotheses", args.hypotheses),
        ("--catalog", args.catalog),
        ("--solo-expected-rates", args.solo_expected_rates),
        ("--raw", args.raw),
    ):
        if path is not None and not path.exists():
            parser.error(f"{flag} {path} does not exist")
    if args.types is not None:
        if args.species is None:
            parser.error("--species is required with --types")
        names = [part.strip() for part in args.types if part.strip()]
        hypotheses = hypotheses_from_names(names, args.species, args.tissue)
        parents = parents_for(names, species=args.species, tissue=args.tissue)
    elif args.hypotheses is not None:
        hypotheses = _hypotheses_from_file(args.hypotheses)
        parents = {}
    else:
        hypotheses = dictionary_hypotheses(args.species, args.tissue)
        parents = parents_for(
            marker_names(args.species, args.tissue), species=args.species, tissue=args.tissue
        )
    if args.catalog is not None:
        catalog = _hypotheses_from_file(args.catalog)
    elif args.species is not None:
        catalog = dictionary_hypotheses(args.species, args.tissue)
    else:
        catalog = None

    rates = None
    if args.prepare:
        if install_hint(
            batch_correction=args.batch_correction,
            doublet_method=args.doublet_method,
            scfair=args.scfair,
            denoise=args.denoise,
        ):
            return 2
        if args.solo_expected_rates is not None:
            rates = json.loads(args.solo_expected_rates.read_text(encoding="utf-8-sig"))
            if not isinstance(rates, dict):
                parser.error("--solo-expected-rates must contain a JSON object")

    adata = sc.read_h5ad(args.input)
    if args.prepare:
        adata = prepare(
            adata,
            species=args.species,
            batch_key=args.batch_key,
            batch_correction=args.batch_correction,
            doublet_method=args.doublet_method,
            doublet_chip=args.doublet_chip,
            solo_expected_rates=rates,
            scvi_model_dir=args.scvi_model_dir,
            denoise=args.denoise,
            raw=args.raw,
            resolution=args.resolution,
            n_pcs=args.n_pcs,
            n_top_genes=args.n_top_genes,
            norm=args.norm,
            scfair=args.scfair,
            max_pct_mt=args.max_pct_mt,
            cluster_key=cluster_key,
        )
    kwargs = {}
    if args.min_margin is not None:
        kwargs["min_margin"] = args.min_margin
    payload = run(
        adata,
        cluster_key,
        species=args.species,
        tissue=args.tissue,
        hypotheses=hypotheses,
        targeted_panel=args.targeted_panel,
        catalog=catalog,
        models=models,
        source=args.input.name,
        dotplot_path=args.output.with_name(args.output.stem + ".markers.pdf"),
        **kwargs,
    )
    if args.label_key is not None:
        payload["evaluation"] = evaluate(
            payload["records"],
            adata,
            cluster_key,
            args.label_key,
            parents=parents,
            prediction_key="annotune_label",
        )
    # The report goes first so a failed h5ad write does not lose the run.
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_h5ad is not None:
        write_h5ad(adata, args.output_h5ad)
    summary = payload.get("model_summary")
    if summary and summary["asked"] and summary["failed"] == summary["asked"]:
        return EXIT_MODEL_FAILED
    return 0
