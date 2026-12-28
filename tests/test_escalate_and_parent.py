"""Tests for abstain_policy='parent' and optional ModelChain(escalate=...) LLM adjudication."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

from test_abstain import _data, _top_hit

import annotuneagent as ata
from annotuneagent.cli import _models, _parser
from annotuneagent.decide import Decision
from annotuneagent.workflow.models import (
    _abstain_fallback,
    _common_parent,
    _escalate_chat_url,
    _fetch_escalate,
)


def _row(logfc: float, pct_in: float, pct_out: float) -> dict[str, float]:
    return {"logfc": logfc, "pct_in": pct_in, "pct_out": pct_out}


def test_common_parent_finds_lowest_common_ancestor():
    parents = {
        "naive CD4 T cell": "CD4-positive, alpha-beta T cell",
        "memory CD4 T cell": "CD4-positive, alpha-beta T cell",
        "CD4-positive, alpha-beta T cell": "T cell",
        "CD8-positive, alpha-beta T cell": "T cell",
        "B cell": "lymphocyte",
    }
    assert _common_parent("naive CD4 T cell", "memory CD4 T cell", parents) == (
        "CD4-positive, alpha-beta T cell"
    )
    assert (
        _common_parent("naive CD4 T cell", "CD8-positive, alpha-beta T cell", parents) == "T cell"
    )
    assert _common_parent("naive CD4 T cell", "B cell", parents) is None


def test_abstain_fallback_parent_backs_off_to_validated_lca():
    parents = {
        "naive CD4 T cell": "CD4-positive, alpha-beta T cell",
        "memory CD4 T cell": "CD4-positive, alpha-beta T cell",
        "CD4-positive, alpha-beta T cell": "T cell",
    }
    hyps = [
        ata.Hypothesis("naive CD4 T cell", ("CCR7", "LEF1")),
        ata.Hypothesis("memory CD4 T cell", ("IL7R", "S100A4")),
        ata.Hypothesis("CD4-positive, alpha-beta T cell", ("CD3D", "CD4")),
    ]
    meas = {
        "CD3D": _row(2.5, 0.85, 0.05),
        "CD4": _row(2.0, 0.70, 0.05),
        "CCR7": _row(0.5, 0.30, 0.20),
        "LEF1": _row(0.4, 0.25, 0.15),
        "IL7R": _row(0.6, 0.40, 0.20),
        "S100A4": _row(0.5, 0.35, 0.20),
    }
    dropped = Decision("escalate", (), margin=0.2, dropped="naive CD4 T cell")
    # agree rejects differing dropped vs marker; parent backs off to validated LCA.
    assert _abstain_fallback("agree", dropped, "memory CD4 T cell", [], hyps, meas) is None
    assert (
        _abstain_fallback("parent", dropped, "memory CD4 T cell", [], hyps, meas, parents=parents)
        == "CD4-positive, alpha-beta T cell"
    )
    # Without parent support in measurements, parent policy refuses to write it.
    weak = {**meas, "CD4": _row(-0.5, 0.02, 0.20)}
    assert (
        _abstain_fallback("parent", dropped, "memory CD4 T cell", [], hyps, weak, parents=parents)
        is None
    )


def test_escalate_endpoint_runs_only_on_abstained_clusters_and_is_checked():
    adata = _data()
    esc_calls: list[dict] = []

    def primary(payload):
        top = _top_hit(payload)
        if top == "B cell":
            return Decision("escalate", ())
        return Decision("retest", (top,), margin=5.0)

    def stronger(payload):
        esc_calls.append(payload)
        return Decision("retest", (_top_hit(payload),))

    models = ata.ModelChain(
        name=ata.TaskEndpoint(ask=primary),
        escalate=ata.TaskEndpoint(ask=stronger),
    )
    report = ata.run(adata.copy(), "leiden", species="human", subcluster=False, models=models)
    by_cl = {r["cluster"]: r for r in report["clusters"]}
    assert len(esc_calls) == 1
    assert by_cl["B cell"]["label"] == "B cell"
    assert by_cl["NK cell"]["label"] == "NK cell"
    assert by_cl["fibroblast"]["label"] == "fibroblast"
    b_rec = next(r for r in report["records"] if r["cluster"] == "B cell")
    assert any(
        rd.get("step") == "escalate" and rd.get("names") == ["B cell"] for rd in b_rec["rounds"]
    )


def test_escalate_rejects_off_dictionary_name_and_survives_errors():
    adata = _data()

    def primary(_payload):
        return Decision("escalate", ())

    # Off-dictionary hallucination must be ignored.
    bad_models = ata.ModelChain(
        name=ata.TaskEndpoint(ask=primary),
        escalate=ata.TaskEndpoint(ask=lambda _p: Decision("retest", ("Mitochondrial cancer",))),
    )
    rep = ata.run(adata.copy(), "leiden", species="human", subcluster=False, models=bad_models)
    by_cl = {r["cluster"]: r for r in rep["clusters"]}
    assert by_cl["fibroblast"]["label"] is None
    assert "Mitochondrial cancer" not in {r["label"] for r in rep["clusters"]}
    assert all(
        rd.get("names") == []
        for rec in rep["records"]
        for rd in rec["rounds"]
        if rd.get("step") == "escalate"
    )

    # Runtime error in escalate must not crash the workflow.
    def boom(_payload):
        raise RuntimeError("api down")

    err_models = ata.ModelChain(
        name=ata.TaskEndpoint(ask=primary),
        escalate=ata.TaskEndpoint(ask=boom),
    )
    rep_err = ata.run(adata.copy(), "leiden", species="human", subcluster=False, models=err_models)
    assert {r["cluster"]: r["label"] for r in rep_err["clusters"]}["fibroblast"] is None
    assert any(
        rd.get("step") == "escalate" and rd.get("status") == "failed"
        for rec in rep_err["records"]
        for rd in rec["rounds"]
    )


def test_fetch_escalate_openai_compatible_and_cli_wiring(monkeypatch):
    assert (
        _escalate_chat_url("https://api.example.com")
        == "https://api.example.com/v1/chat/completions"
    )
    assert (
        _escalate_chat_url("https://api.example.com/v1/")
        == "https://api.example.com/v1/chat/completions"
    )
    assert (
        _escalate_chat_url("https://api.example.com/v1/chat/completions")
        == "https://api.example.com/v1/chat/completions"
    )

    seen_req = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def fake_urlopen(req, timeout=60.0):
        seen_req["url"] = req.full_url
        seen_req["auth"] = req.get_header("Authorization")
        seen_req["body"] = json.loads(req.data.decode("utf-8"))
        reply = {
            "choices": [
                {"message": {"content": '```json\n{"action": "retest", "name": "B cell"}\n```'}}
            ]
        }
        return _Resp(json.dumps(reply).encode("utf-8"))

    monkeypatch.setenv("ANNOTUNE_ESCALATE_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ep = ata.TaskEndpoint(url="https://api.example.com", model="gpt-4o-mini")
    dec = _fetch_escalate(ep, {"top_genes": []}, ["B cell", "T cell"])
    assert dec == Decision("retest", ("B cell",))
    assert seen_req["url"] == "https://api.example.com/v1/chat/completions"
    assert seen_req["auth"] == "Bearer test-key"
    assert seen_req["body"]["model"] == "gpt-4o-mini"
    assert seen_req["body"]["max_tokens"] == 1024

    ep_custom = ata.TaskEndpoint(url="https://api.example.com", model="grok-reasoning", maxlen=2048)
    _fetch_escalate(ep_custom, {"top_genes": []}, ["B cell", "T cell"])
    assert seen_req["body"]["max_tokens"] == 2048

    ep_gpt5 = ata.TaskEndpoint(url="https://api.openai.com/v1", model="gpt-5.2", maxlen=512)
    _fetch_escalate(ep_gpt5, {"top_genes": []}, ["B cell", "T cell"])
    assert seen_req["body"]["max_completion_tokens"] == 512
    assert "max_tokens" not in seen_req["body"]
    assert seen_req["body"]["temperature"] == 0.0

    ep_o3 = ata.TaskEndpoint(
        url="https://generativelanguage.googleapis.com/v1beta/openai", model="o3-mini", maxlen=512
    )
    _fetch_escalate(ep_o3, {"top_genes": []}, ["B cell", "T cell"])
    assert (
        seen_req["url"]
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert seen_req["body"]["max_completion_tokens"] == 512
    assert "temperature" not in seen_req["body"]

    parser = _parser()
    args = SimpleNamespace(
        name_url="http://127.0.0.1:8080",
        name_adapter=None,
        base=None,
        server=None,
        abstain_threshold=0.5,
        abstain_policy="parent",
        absent_policy="ignore",
        evidence="high_only",
        escalate_url="https://api.example.com/v1",
        escalate_model="qwen-32b",
    )
    chain = _models(args, parser)
    assert chain is not None
    assert chain.name.abstain_policy == "parent"
    assert chain.name.evidence == "high_only"
    assert chain.escalate is not None
    assert chain.escalate.url == "https://api.example.com/v1"
    assert chain.escalate.model == "qwen-32b"


def test_fetch_escalate_never_forwards_openai_api_key(monkeypatch):
    seen_headers: dict[str, str | None] = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def fake_urlopen(req, timeout=60.0):
        seen_headers["auth"] = req.get_header("Authorization")
        reply = {"choices": [{"message": {"content": '{"action": "escalate"}'}}]}
        return _Resp(json.dumps(reply).encode("utf-8"))

    monkeypatch.delenv("ANNOTUNE_ESCALATE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ep = ata.TaskEndpoint(url="https://untrusted.example.com")
    assert _fetch_escalate(ep, {"top_genes": []}, ["B cell"]) == Decision("escalate", ())
    assert seen_headers["auth"] is None


def test_pericyte_dcn_is_advisory_not_severe():
    from annotuneagent.decide import check_proposal

    peri = ata.Hypothesis("pericyte", ("RGS5", "PDGFRB"), negative=("PECAM1", "PTPRC", "DCN"))
    meas = {
        "RGS5": _row(3.0, 0.85, 0.05),
        "PDGFRB": _row(2.5, 0.80, 0.05),
        "PECAM1": _row(-1.0, 0.02, 0.30),
        "PTPRC": _row(-1.0, 0.01, 0.40),
        "DCN": _row(5.0, 0.83, 0.02),
    }
    checked = check_proposal("pericyte", [peri], meas)
    assert checked["reason"] == "conflict"
    assert checked["negative_genes"] == ["DCN"]
    assert checked["severe_negative"] is False


def test_parent_model_title_refines_to_clean_marker_descendant():
    from annotuneagent.workflow.rules import _refine_parent_to_clean_marker

    spoken = {"marker": "CD14-positive monocyte", "name": "monocyte"}
    check = {"action": "agree", "name": "monocyte", "also_clean": ["CD14-positive monocyte"]}
    # Clear margin + check-clean descendant -> refines to child
    assert (
        _refine_parent_to_clean_marker(
            "monocyte",
            "CD14-positive monocyte",
            check,
            False,
            spoken,
            None,
            1.2,
            0.35,
            "human",
            None,
            None,
        )
        == "CD14-positive monocyte"
    )
    # Close margin -> keeps parent
    assert (
        _refine_parent_to_clean_marker(
            "monocyte",
            "CD14-positive monocyte",
            check,
            True,
            spoken,
            None,
            0.1,
            0.35,
            "human",
            None,
            None,
        )
        is None
    )
    # Not in also_clean -> keeps parent
    assert (
        _refine_parent_to_clean_marker(
            "monocyte",
            "CD14-positive monocyte",
            {"action": "agree", "name": "monocyte", "also_clean": []},
            False,
            spoken,
            None,
            1.2,
            0.35,
            "human",
            None,
            None,
        )
        is None
    )


def test_evidence_high_only_matches_ablate_high_only():
    from annotuneagent import ablate

    def answer(payload):
        for hit in payload["dictionary_hits"]:
            assert hit["low_pos"] == []
            assert hit["absent_pos"] == []
            assert hit["neg_high"] == []
            assert hit["neg_low"] == []
        return Decision("retest", (_top_hit(payload),), margin=5.0)

    models_hi = ata.ModelChain(name=ata.TaskEndpoint(ask=answer, evidence="high_only"))
    report = ata.run(_data(), "leiden", species="human", models=models_hi, subcluster=False)
    models_plain = ata.ModelChain(name=ata.TaskEndpoint(ask=answer))
    abl = ablate.compare_evidence(
        _data(),
        "leiden",
        "author",
        models=models_plain,
        species="human",
        arms=["high_only"],
        subcluster=False,
    )
    assert {r["cluster"]: r["label"] for r in report["clusters"]} == {
        r["cluster"]: r["high_only"] for r in abl["clusters"]
    }
