"""Tests for pan-epithelial dictionary coverage, advisory-negative handling,
pure-cluster abstention recovery, and two-round dataset-level anchor context."""

from __future__ import annotations

import json
import urllib.request

from annotuneagent.decide import Decision, check_proposal, ranked_payload
from annotuneagent.hypotheses import Hypothesis
from annotuneagent.markers import hypotheses_from_names, marker_names
from annotuneagent.workflow.models import (
    TaskEndpoint,
    _anchor_neighbor_disambiguate,
    _fetch_escalate,
)


def test_pan_epithelial_cell_in_markers_and_ontology():
    for species in ("human", "mouse"):
        assert "epithelial cell" in marker_names(species)
        hyp = hypotheses_from_names(["epithelial cell"], species)[0]
        assert hyp.name == "epithelial cell"
        assert len(hyp.positive) >= 4
        assert len(hyp.negative) >= 3


def test_advisory_negative_does_not_block_pericyte_or_enter_neg_high():
    pericyte = hypotheses_from_names(["pericyte"], "human")[0]
    measurements = {
        "RGS5": {"logfc": 2.4, "pct_in": 0.72, "pct_out": 0.05},
        "PDGFRB": {"logfc": 1.8, "pct_in": 0.65, "pct_out": 0.08},
        "KCNJ8": {"logfc": 2.1, "pct_in": 0.55, "pct_out": 0.03},
        "DCN": {"logfc": 1.6, "pct_in": 0.50, "pct_out": 0.15},
    }
    checked = check_proposal("pericyte", [pericyte], measurements)
    assert checked["reason"] == "conflict"
    assert checked["severe_negative"] is False

    # Verify DCN is demoted from neg_high to neg_low in ranked_payload so it does not trigger model abstention
    order = [(g, m["logfc"]) for g, m in measurements.items()]
    pct = {g: m["pct_in"] for g, m in measurements.items()}
    pct_out = {g: m["pct_out"] for g, m in measurements.items()}
    all_logfc = {g: m["logfc"] for g, m in measurements.items()}
    payload = ranked_payload(
        order,
        pct,
        [pericyte],
        pct_out=pct_out,
        all_logfc=all_logfc,
        species="human",
    )
    hit = next(h for h in payload["dictionary_hits"] if h["name"] == "pericyte")
    assert "DCN" not in hit["neg_high"]
    assert "DCN" in hit["neg_low"]


def test_anchor_neighbor_disambiguate_resolves_pericyte_when_smc_is_anchored():
    pericyte = Hypothesis(
        name="pericyte",
        positive=("RGS5", "PDGFRB", "KCNJ8"),
        negative=("PECAM1", "PTPRC"),
    )
    smc = Hypothesis(
        name="smooth muscle cell",
        positive=("ACTA2", "MYH11", "CNN1"),
        negative=("PECAM1", "PTPRC"),
    )
    measurements = {
        "RGS5": {"logfc": 2.1, "pct_in": 0.70, "pct_out": 0.05},
        "PDGFRB": {"logfc": 1.6, "pct_in": 0.60, "pct_out": 0.08},
        "KCNJ8": {"logfc": 1.5, "pct_in": 0.50, "pct_out": 0.04},
        "ACTA2": {"logfc": 0.8, "pct_in": 0.40, "pct_out": 0.25},
        "MYH11": {"logfc": -0.2, "pct_in": 0.05, "pct_out": 0.20},
        "CNN1": {"logfc": -0.1, "pct_in": 0.04, "pct_out": 0.18},
    }
    ranking = [
        {"name": "pericyte", "score": 1.7, "eligible": True},
        {"name": "smooth muscle cell", "score": 0.8, "eligible": True},
    ]
    hit = _anchor_neighbor_disambiguate(
        anchor_labels={"smooth muscle cell", "endothelial cell"},
        decision=Decision("escalate", dropped="pericyte"),
        ranking=ranking,
        hypotheses=[pericyte, smc],
        measurements=measurements,
    )
    assert hit == ("pericyte", "smooth muscle cell")

    # No anchor peer -> does not force disambiguation
    assert (
        _anchor_neighbor_disambiguate(
            anchor_labels={"endothelial cell"},
            decision=Decision("escalate", dropped="pericyte"),
            ranking=ranking,
            hypotheses=[pericyte, smc],
            measurements=measurements,
        )
        is None
    )


def test_fetch_escalate_includes_dataset_context_when_provided(monkeypatch):
    captured: list[dict] = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": '{"action": "retest", "name": "pericyte"}'}}]}
            ).encode()

    def fake_urlopen(req, timeout=180.0):
        captured.append(json.loads(req.data.decode("utf-8")))
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ep = TaskEndpoint(url="http://127.0.0.1:9999/v1", model="gpt-5.2")
    ctx = {"anchored_clusters": [{"cluster": "0", "label": "smooth muscle cell", "n_cells": 420}]}
    dec = _fetch_escalate(
        ep, {"top_genes": []}, ["pericyte", "smooth muscle cell"], dataset_context=ctx
    )
    assert dec == Decision("retest", ("pericyte",))
    user_payload = json.loads(captured[0]["messages"][1]["content"])
    assert user_payload["dataset_context"] == ctx
    assert "dataset_context" in captured[0]["messages"][0]["content"]
