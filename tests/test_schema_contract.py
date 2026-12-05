# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""Contract tests locking training (scripts/v10_schema.py) and runtime (decide.py) byte-for-byte."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from anndata import AnnData

from annotuneagent.decide import (
    SCHEMA_VERSION,
    SYSTEM_NAME,
    Decision,
    action_logit_margin,
    apply_abstain_threshold,
    cluster_payload,
    name_grammar,
    user_text,
)
from annotuneagent.hypotheses import Hypothesis

ROOT = Path(__file__).resolve().parents[1]


def _load_v10_schema():
    path = ROOT / "scripts" / "v10_schema.py"
    if not path.is_file():
        pytest.skip("training schema is not in this checkout")
    spec = importlib.util.spec_from_file_location("v10_schema", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["v10_schema"] = module
    spec.loader.exec_module(module)
    return module


def test_v10_schema_constants_match_decide():
    schema = _load_v10_schema()
    assert schema.SCHEMA_VERSION == SCHEMA_VERSION
    assert schema.SYSTEM_NAME_V10 == SYSTEM_NAME


def test_train_and_runtime_payloads_are_byte_identical():
    schema = _load_v10_schema()
    genes = ["JCHAIN", "MZB1", "XBP1", "CD79A", "MS4A1", "CD19", "CD3E", "CD3D", "NKG7"]
    x = np.zeros((30, len(genes)), dtype=np.float32)
    # Cluster 0: plasma cell (high JCHAIN/MZB1/XBP1/CD79A, absent MS4A1/CD19/CD3E)
    x[:10, [0, 1, 2, 3]] = 4.0
    # Cluster 1: B cell (high MS4A1/CD19/CD79A)
    x[10:20, [3, 4, 5]] = 4.0
    # Cluster 2: T cell (high CD3E/CD3D)
    x[20:30, [6, 7]] = 4.0
    adata = AnnData(
        X=x,
        obs={
            "leiden": ["0"] * 10 + ["1"] * 10 + ["2"] * 10,
            "suspension_type": ["cell"] * 30,
        },
    )
    adata.var_names = genes
    adata.uns["log1p"] = {"base": None}

    hyps = [
        Hypothesis("B cell", positive=("MS4A1", "CD79A", "CD19"), negative=("CD3E",)),
        Hypothesis(
            "plasma cell",
            positive=("JCHAIN", "MZB1", "XBP1"),
            negative=("MS4A1", "CD3E"),
            support=("CD79A",),
        ),
        Hypothesis("T cell", positive=("CD3E", "CD3D"), negative=("MS4A1",)),
    ]

    enriched_map, stats_map = schema.extract_cluster_stats(adata, "leiden")
    for cluster in ("0", "1", "2"):
        train_payload = schema.build_v10_payload(
            enriched_map[cluster],
            stats_map[cluster],
            hyps,
            species="human",
            tissue="lung",
            suspension_type="cell",
            n_cells=10,
            donor="D1",
            cluster=cluster,
        )
        runtime_payload = cluster_payload(
            adata,
            "leiden",
            cluster,
            hyps,
            species="human",
            tissue="lung",
            donor="D1",
        )
        assert user_text("name", train_payload) == user_text("name", runtime_payload)


def test_name_grammar_restricts_to_allowed_names():
    empty_g = name_grammar([])
    assert "escalate" in empty_g
    assert "retest" not in empty_g

    g = name_grammar(["B cell", "CD4-positive, alpha-beta T cell"])
    assert "escalate" in g
    assert "retest" in g
    assert "B cell" in g
    assert "CD4-positive, alpha-beta T cell" in g


def test_action_logit_margin_and_abstain_threshold():
    probs = [
        {"token": '{"', "top_logprobs": [{"token": '{"', "logprob": -0.001}]},
        {"token": "action", "top_logprobs": [{"token": "action", "logprob": -0.001}]},
        {"token": '":"', "top_logprobs": [{"token": '":"', "logprob": -0.001}]},
        {
            "token": "re",
            "top_logprobs": [
                {"token": "re", "logprob": -0.0028},
                {"token": "escal", "logprob": -5.8770},
                {"token": "esc", "logprob": -12.8878},
            ],
        },
        {"token": "test", "top_logprobs": [{"token": "test", "logprob": -1e-6}]},
    ]
    margin = action_logit_margin(probs)
    assert margin is not None
    assert 5.8 < margin < 5.9

    dec = Decision("retest", ("B cell",))
    assert apply_abstain_threshold(dec, margin, None) == dec
    assert apply_abstain_threshold(dec, margin, 2.0) == dec
    assert apply_abstain_threshold(dec, margin, 6.0) == Decision("escalate")
