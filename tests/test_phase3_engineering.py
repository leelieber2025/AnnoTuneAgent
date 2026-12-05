"""Tests for Phase 3 engineering upgrades & bugfixes: targeted panel, gene aliases, evaluate, auto-tissue, check_proposal support, thread-safe last_call, CLI abstain_threshold."""

from __future__ import annotations

import argparse
import threading
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from annotuneagent import local_lora
from annotuneagent.annotate import annotate
from annotuneagent.arbitrate import score_hypothesis
from annotuneagent.cli import _models
from annotuneagent.decide import check_proposal, ranked_payload
from annotuneagent.evaluate import evaluate
from annotuneagent.evidence import GeneEvidence, resolve_gene_aliases
from annotuneagent.hypotheses import Hypothesis
from annotuneagent.workflow import suggest_tissues
from annotuneagent.workflow.subcluster import _in_matrix


def test_targeted_panel_scoring_uses_measured_not_expressed() -> None:
    hyp = Hypothesis("T cell", ("CD3D", "CD3E", "CD3G", "TRAC"), ())
    # 2 measured positive + 2 unmeasured (measured=False)
    unmeasured_pos = [
        GeneEvidence("CD3D", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True, measured=True),
        GeneEvidence("CD3E", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True, measured=True),
        GeneEvidence("CD3G", "positive", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False, measured=False),
        GeneEvidence("TRAC", "positive", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False, measured=False),
    ]
    assert score_hypothesis(hyp, unmeasured_pos, [], targeted_panel=False).score == 1.0
    assert score_hypothesis(hyp, unmeasured_pos, [], targeted_panel=True).score == 2.0

    # 4 measured genes (2 positive logfc=2.0, 2 negative logfc=-2.0): must NOT inflate score
    all_measured = [
        GeneEvidence("CD3D", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True, measured=True),
        GeneEvidence("CD3E", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True, measured=True),
        GeneEvidence("CD3G", "positive", 0.05, 0.5, 0.1, 2.0, -2.0, 0.001, False, measured=True),
        GeneEvidence("TRAC", "positive", 0.05, 0.5, 0.1, 2.0, -2.0, 0.001, False, measured=True),
    ]
    assert score_hypothesis(hyp, all_measured, [], targeted_panel=False).score == 1.0
    assert score_hypothesis(hyp, all_measured, [], targeted_panel=True).score == 1.0


def test_check_proposal_counts_support_genes_consistently_with_payload() -> None:
    hyp = Hypothesis("cellA", ("A",), ("N",), support=("B",))
    measurements = {
        "A": {"logfc": 2.0, "pct_in": 0.7, "pct_out": 0.05},
        "B": {"logfc": 2.0, "pct_in": 0.7, "pct_out": 0.05},
        "N": {"logfc": 1.5, "pct_in": 0.3, "pct_out": 0.05},
    }
    payload = ranked_payload(
        [("A", 2.0), ("B", 2.0), ("N", 1.5)],
        {"A": 0.7, "B": 0.7, "N": 0.3},
        [hyp],
        pct_out={"A": 0.05, "B": 0.05, "N": 0.05},
        all_logfc={"A": 2.0, "B": 2.0, "N": 1.5},
    )
    assert payload["dictionary_hits"][0]["pos_hit"] == ["A", "B"]  # type: ignore[index]
    check = check_proposal("cellA", [hyp], measurements)
    assert check["proposal_support"] == 2
    assert check["reason"] == "conflict"
    assert check["severe_negative"] is False


def test_gene_alias_fallback_end_to_end_across_workflow_and_decide() -> None:
    present = {"IGJ", "MZB1", "CD3D"}
    assert resolve_gene_aliases(["JCHAIN", "MZB1", "MISSING"], present) == {
        "JCHAIN": "IGJ",
        "MZB1": "MZB1",
    }
    assert resolve_gene_aliases(["JCHAIN"], {"JCHAIN", "IGJ"}) == {"JCHAIN": "JCHAIN"}

    # _in_matrix keeps hypothesis whose only positive marker is present via alias
    hyp_plasma = Hypothesis("plasma cell", ("JCHAIN",), ("CD3D",))
    kept, dropped = _in_matrix([hyp_plasma], {"IGJ", "CD3D"})
    assert len(kept) == 1
    assert dropped == []

    # ranked_payload & check_proposal resolve alias in measurements
    measurements = {
        "IGJ": {"logfc": 2.5, "pct_in": 0.8, "pct_out": 0.05},
        "MZB1": {"logfc": 2.2, "pct_in": 0.75, "pct_out": 0.05},
        "CD3D": {"logfc": -1.0, "pct_in": 0.02, "pct_out": 0.5},
    }
    hyp_two = Hypothesis("plasma cell", ("JCHAIN", "MZB1"), ("CD3D",))
    payload = ranked_payload(
        [("IGJ", 2.5), ("MZB1", 2.2)],
        {"IGJ": 0.8, "MZB1": 0.75, "CD3D": 0.02},
        [hyp_two],
        pct_out={"IGJ": 0.05, "MZB1": 0.05, "CD3D": 0.5},
        all_logfc={"IGJ": 2.5, "MZB1": 2.2, "CD3D": -1.0},
    )
    assert payload["dictionary_hits"][0]["pos_hit"] == ["JCHAIN", "MZB1"]  # type: ignore[index]
    check = check_proposal("plasma cell", [hyp_two], measurements)
    assert check["proposal_support"] == 2
    assert check["reason"] == "agree"

    # End-to-end in annotate()
    rng = np.random.default_rng(0)
    x = np.zeros((40, 3), dtype=np.float32)
    x[:20, 0] = 3.0  # IGJ (legacy alias of JCHAIN)
    x[:20, 1] = 3.0  # MZB1
    x[20:, 2] = 3.0  # CD3D
    x += rng.uniform(0, 0.01, size=x.shape).astype(np.float32)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"leiden": ["0"] * 20 + ["1"] * 20}),
        var=pd.DataFrame(index=["IGJ", "MZB1", "CD3D"]),
    )
    adata.uns["log1p"] = {"base": None}
    hyps = [
        Hypothesis("plasma cell", ("JCHAIN", "MZB1"), ("CD3D",)),
        Hypothesis("T cell", ("CD3D",), ("JCHAIN",)),
    ]
    records = annotate(adata, "leiden", hyps)
    by_cluster = {str(r["cluster"]): r for r in records}
    assert by_cluster["0"]["cell_type"] == "plasma cell"


def test_evaluate_cell_weighted_and_multihop_ancestors() -> None:
    adata = ad.AnnData(
        X=np.zeros((100, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "leiden": ["0"] * 90 + ["1"] * 10,
                "author": ["CD8 TEM"] * 90 + ["B cell"] * 10,
            }
        ),
    )
    records = [
        {"cluster": "0", "status": "label", "cell_type": "T cell"},
        {"cluster": "1", "status": "label", "cell_type": "B cell"},
    ]
    parents = {"CD8 TEM": "CD8 T cell", "CD8 T cell": "T cell"}
    res = evaluate(records, adata, "leiden", "author", parents=parents)
    assert res["n_exact"] == 1
    assert res["n_coarse"] == 2
    assert res["n_cells"] == 100
    assert res["n_cells_exact"] == 10
    assert res["n_cells_coarse"] == 100
    assert abs(float(res["cell_weighted_exact"]) - 0.1) < 1e-6
    assert abs(float(res["cell_weighted_coarse"]) - 1.0) < 1e-6


def test_suggest_tissues_detects_organ_markers() -> None:
    x = np.zeros((50, 4), dtype=np.float32)
    x[:10, 0] = 2.5  # SFTPC
    x[:10, 1] = 2.0  # AGER
    adata = ad.AnnData(
        X=x,
        var=pd.DataFrame(index=["SFTPC", "AGER", "CD3D", "MS4A1"]),
    )
    assert "lung" in suggest_tissues(adata, "human")
    assert suggest_tissues(adata, None) == []


def test_last_call_is_thread_local() -> None:
    results: dict[str, int] = {}
    barrier = threading.Barrier(2)

    def worker(name: str, val: int) -> None:
        local_lora._LAST.value = {"tokens": val}
        barrier.wait()
        results[name] = local_lora.last_call()["tokens"]

    t1 = threading.Thread(target=worker, args=("a", 111))
    t2 = threading.Thread(target=worker, args=("b", 222))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert results == {"a": 111, "b": 222}


def test_cli_abstain_threshold_wired_to_endpoint() -> None:
    parser = argparse.ArgumentParser()
    args = SimpleNamespace(
        name_url="http://127.0.0.1:8080",
        name_adapter=None,
        base=None,
        server=None,
        abstain_threshold=0.35,
    )
    chain = _models(args, parser)
    assert chain is not None
    assert chain.name.abstain_threshold == 0.35


def test_url_workflow_can_disable_abstain_threshold(monkeypatch) -> None:
    from annotuneagent.decide import SYSTEM_NAME, fetch_name
    from annotuneagent.workflow.models import TaskEndpoint, _invoke, _parse_name

    payload = {"dictionary_hits": [{"name": "T cell"}]}
    probs = [
        {"token": '{"action":"'},
        {
            "token": "re",
            "top_logprobs": [
                {"token": "re", "logprob": -0.6},
                {"token": "esc", "logprob": -0.8},
            ],
        },
    ]
    monkeypatch.setattr(
        local_lora, "complete_url", lambda *a, **kw: '{"action":"retest","names":["T cell"]}'
    )
    monkeypatch.setattr(local_lora, "last_call", lambda: {"completion_probabilities": probs})
    for threshold, expected in [(None, "retest"), (0.5, "escalate")]:
        decision, error = _invoke(
            TaskEndpoint(url="http://unused", abstain_threshold=threshold),
            payload,
            fetch_name,
            _parse_name,
            SYSTEM_NAME,
            "name",
        )
        assert error is None
        assert decision.action == expected


def test_cli_targeted_panel_changes_scores(tmp_path) -> None:
    import json

    from annotuneagent.cli import main

    data = ad.AnnData(
        X=np.array([[3.0, 3.0, 0.0, 0.0]] * 30 + [[0.0, 0.0, 3.0, 3.0]] * 30),
        obs={"leiden": ["0"] * 30 + ["1"] * 30},
    )
    data.var_names = ["A", "B", "C", "D"]
    data.uns["log1p"] = {"base": None}
    source = tmp_path / "input.h5ad"
    with ad.settings.override(allow_write_nullable_strings=True):
        data.write_h5ad(source)
    hypotheses = tmp_path / "hypotheses.json"
    hypotheses.write_text(
        json.dumps(
            [
                {"name": "first", "positive": ["A", "B", "missing1", "missing2"]},
                {"name": "second", "positive": ["C", "D"]},
            ]
        )
    )
    scores = []
    for targeted in (False, True):
        output = tmp_path / f"report_{targeted}.json"
        args = [
            "--input",
            str(source),
            "--output",
            str(output),
            "--cluster-key",
            "leiden",
            "--hypotheses",
            str(hypotheses),
        ]
        if targeted:
            args.append("--targeted-panel")
        assert main(args) == 0
        record = next(r for r in json.loads(output.read_text())["records"] if r["cluster"] == "0")
        scores.append(next(r["score"] for r in record["ranking"] if r["name"] == "first"))
    assert scores[0] > 0
    assert scores[1] == 2 * scores[0]


def test_targeted_panel_scores_split_children() -> None:
    from annotuneagent.workflow.subcluster import SUBCLUSTER_KEY, _annotate_split_children

    data = ad.AnnData(
        X=np.array([[3.0, 3.0, 0.0]] * 10 + [[0.0, 0.0, 3.0]] * 10 + [[0.0, 0.0, 2.0]] * 20),
        obs={"leiden": ["0"] * 20 + ["1"] * 20},
    )
    data.var_names = ["A", "B", "C"]
    data.uns["log1p"] = {"base": None}
    part = data[:20].copy()
    part.obs[SUBCLUSTER_KEY] = ["0"] * 10 + ["1"] * 10
    hypotheses = [Hypothesis("first", ("A", "B", "missing1", "missing2"))]
    scores = []
    for targeted in (False, True):
        records = _annotate_split_children(
            data, "leiden", part, hypotheses, 0.15, targeted_panel=targeted
        )
        scores.append(records[0]["ranking"][0]["score"])
    assert scores[0] > 0
    assert scores[1] == 2 * scores[0]


def test_workflow_alias_marker_validation_and_plot(tmp_path) -> None:
    from annotuneagent.workflow import run

    data = ad.AnnData(
        X=np.array([[3.0, 3.0, 0.0, 0.0]] * 30 + [[0.0, 0.0, 3.0, 3.0]] * 30),
        obs={"leiden": ["0"] * 30 + ["1"] * 30},
    )
    data.var_names = ["IGJ", "MZB1", "CD3D", "CD3E"]
    data.uns["log1p"] = {"base": None}
    path = tmp_path / "markers.pdf"
    report = run(
        data,
        "leiden",
        species="human",
        subcluster=False,
        dotplot_path=path,
        hypotheses=[
            Hypothesis("plasma cell", ("JCHAIN", "MZB1")),
            Hypothesis("T cell", ("CD3D", "CD3E")),
        ],
    )
    assert path.is_file()
    assert set(data.obs.loc[data.obs["leiden"] == "0", "annotune_label"]) == {"plasma cell"}
    from annotuneagent.marker_plot import select_marker_panels

    panels, checks, status = select_marker_panels(data, "annotune_label", "human", None)
    row = next(r for r in checks["plasma cell"] if r["gene"] == "JCHAIN")
    assert row["measured_gene"] == "IGJ"
    assert row["selected"] is True
    assert "IGJ" in panels["plasma cell"]
    assert status["plasma cell"] == "selected"
    assert report["records"][0]["final_reason"] != "no_marker_passed"
