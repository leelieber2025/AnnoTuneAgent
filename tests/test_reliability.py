"""Model-server failures, blank-title hints, and input messages."""

from __future__ import annotations

import http.client
import json
import logging
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData

import annotuneagent as ata
from annotuneagent import decide, local_lora
from annotuneagent.cli import main
from annotuneagent.decide import Decision
from annotuneagent.local_lora import ServerError
from annotuneagent.workflow import explain, models, settle_cluster

PANELS = {
    "B cell": ("MS4A1", "CD79A", "CD79B", "CD19", "BANK1"),
    "NK cell": ("NKG7", "GNLY", "KLRD1", "KLRF1"),
    "fibroblast": ("DCN", "LUM", "COL1A1", "COL1A2", "PDGFRA"),
}


def _data(cells: int = 60, panels=PANELS) -> AnnData:
    rng = np.random.default_rng(0)
    genes = [gene for panel in panels.values() for gene in panel] + [f"BG{i}" for i in range(80)]
    blocks, labels = [], []
    for name, panel in panels.items():
        rate = np.full(len(genes), 0.05)
        rate[-80:] = 2.0
        rate[[genes.index(gene) for gene in panel]] = 6.0
        blocks.append(rng.poisson(rate, (cells, len(genes))))
        labels += [name] * cells
    adata = AnnData(
        np.vstack(blocks).astype(np.float32),
        obs=pd.DataFrame({"leiden": labels}, index=[f"c{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=genes),
    )
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def _run(adata, fetch=None, monkeypatch=None, **kwargs):
    chain = None
    if fetch is not None:
        monkeypatch.setattr("annotuneagent.workflow.fetch_name", fetch)
        chain = ata.ModelChain(name=ata.TaskEndpoint(url="http://127.0.0.1:1"))
    return ata.run(adata, "leiden", species="human", subcluster=False, models=chain, **kwargs)


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(models, "_RETRY_SECONDS", 0.0)


# --- model failures ---------------------------------------------------------


def test_a_dead_server_is_reported_and_the_rest_is_not_asked(monkeypatch, caplog):
    calls = []

    def fetch(url, payload, **_extra):
        calls.append(1)
        raise ConnectionRefusedError(111, "Connection refused")

    panels = {**PANELS, "platelet": ("PPBP", "PF4", "GP9", "TUBB1")}
    with caplog.at_level(logging.WARNING):
        report = _run(_data(panels=panels), fetch, monkeypatch)
    # Three clusters, three attempts each. The fourth cluster is not sent.
    assert len(calls) == models.MAX_FAILURES_IN_A_ROW * (models.MODEL_RETRIES + 1)
    summary = report["model_summary"]
    assert (summary["asked"], summary["failed"], summary["named"]) == (4, 4, 0)
    assert "not asked after 3 failures" in summary["errors"][-1]["error"]
    assert "failed for 4 of 4 clusters" in caplog.text
    assert all(row["model_error"] for row in report["clusters"])


@pytest.mark.parametrize(
    "error",
    [ServerError("loading", 503), http.client.RemoteDisconnected("closed"), ConnectionResetError()],
)
def test_one_transient_failure_is_tried_again(monkeypatch, error):
    calls = []

    def fetch(url, payload, **_extra):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return Decision("escalate")

    report = _run(_data(), fetch, monkeypatch)
    assert len(calls) == 4
    assert report["model_summary"]["failed"] == 0


@pytest.mark.parametrize("error", [TimeoutError("timed out"), ServerError("bad", 400)])
def test_a_timeout_or_a_refused_request_is_not_repeated(monkeypatch, error):
    calls = []

    def fetch(url, payload, **_extra):
        calls.append(1)
        raise error

    _run(_data(), fetch, monkeypatch)
    assert len(calls) == 3


def test_bad_replies_do_not_stop_the_run(monkeypatch):
    calls = []

    def fetch(url, payload, **_extra):
        calls.append(1)
        raise ValueError("decision is not JSON")

    panels = {**PANELS, "platelet": ("PPBP", "PF4", "GP9", "TUBB1")}
    report = _run(_data(panels=panels), fetch, monkeypatch)
    assert len(calls) == 4
    assert report["model_summary"]["errors"][0]["error"] == "decision is not JSON"


def test_loopback_requests_skip_the_proxy(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    try:
        assert local_lora._health_ok(f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()


def test_a_remote_request_still_uses_urlopen(monkeypatch):
    seen = []
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setattr(
        local_lora.urllib.request, "urlopen", lambda request, timeout: seen.append(request)
    )
    local_lora._urlopen(urllib.request.Request("http://example.org/x"), timeout=1)
    assert len(seen) == 1


# --- checks before scoring --------------------------------------------------


@pytest.fixture
def _no_server(monkeypatch):
    monkeypatch.setattr(local_lora, "_probe", lambda _url: None)
    monkeypatch.setattr("annotuneagent.workflow._require_model_imports", lambda _models: None)
    monkeypatch.setattr(
        "annotuneagent.workflow._annotate",
        lambda *_a, **_k: pytest.fail("scoring started before the file check"),
    )


def test_a_missing_gguf_stops_before_scoring(_no_server, tmp_path):
    chain = ata.ModelChain(name=ata.TaskEndpoint(base=str(tmp_path / "no.gguf")))
    with pytest.raises(RuntimeError, match="model file is missing"):
        ata.run(_data(), "leiden", species="human", models=chain)


def test_a_broken_download_stops_before_scoring(_no_server, tmp_path):
    path = tmp_path / "page.gguf"
    path.write_text("<html>")
    chain = ata.ModelChain(name=ata.TaskEndpoint(base=str(path)))
    with pytest.raises(RuntimeError, match="not a GGUF file"):
        ata.run(_data(), "leiden", species="human", models=chain)


def test_a_wrong_llama_server_path_is_named(_no_server, tmp_path, monkeypatch):
    path = tmp_path / "ok.gguf"
    path.write_bytes(b"GGUF....")
    monkeypatch.setenv("LLAMA_SERVER", "/nope/llama-server")
    chain = ata.ModelChain(name=ata.TaskEndpoint(base=str(path)))
    with pytest.raises(RuntimeError, match="'/nope/llama-server', which is not a file"):
        ata.run(_data(), "leiden", species="human", models=chain)


def test_unknown_model_clusters_are_listed():
    chain = ata.ModelChain(name=ata.TaskEndpoint(ask=lambda _payload: Decision("escalate")))
    with pytest.raises(ValueError, match=r"model_clusters \['99'\].*B cell"):
        ata.run(_data(), "leiden", species="human", models=chain, model_clusters=["99"])


# --- hints ------------------------------------------------------------------


def _by_id(report):
    return {row["cluster"]: row for row in report["clusters"]}


def test_a_blank_title_keeps_the_proposal_the_threshold_dropped(monkeypatch):
    def fetch(url, payload, *, abstain_threshold, **_extra):
        names = [hit["name"] for hit in payload["dictionary_hits"]]
        name = "fibroblast" if "fibroblast" in names else names[0]
        return decide.apply_abstain_threshold(Decision("retest", (name,)), 0.3, abstain_threshold)

    report = _run(_data(), fetch, monkeypatch)
    row = _by_id(report)["fibroblast"]
    assert row["label"] is None
    assert (
        f"model proposed fibroblast, margin 0.30 below {decide.DEFAULT_ABSTAIN_THRESHOLD:g}"
        in row["hint"]
    )
    assert "marker score: fibroblast 3.00" in row["hint"]
    assert report["model_summary"]["below_threshold"] == 3


def test_a_blank_title_says_the_model_abstained(monkeypatch):
    report = _run(_data(), lambda *_a, **_k: Decision("escalate"), monkeypatch)
    hint = _by_id(report)["fibroblast"]["hint"]
    assert hint.startswith("model abstained; marker score: fibroblast")


def test_a_vetoed_name_lists_the_negative_genes():
    record = {
        "cluster": "0",
        "written_label": None,
        "final_reason": "check_rule",
        "ranking": [],
        "rounds": [
            {"step": "name", "action": "retest", "names": ["NK cell"]},
            {"step": "check", "action": "escalate", "negative_genes": ["CD3D"]},
        ],
    }
    explain.explain_records([record], {"0": 100}, [], set(), species="human", min_margin=0.15)
    assert record["hint"].startswith("model proposed NK cell, blocked by CD3D")


def test_unmeasured_markers_are_named_instead_of_blaming_the_dictionary():
    adata = _data()
    keep = ~adata.var_names.isin(["NKG7", "GNLY", "KLRD1"])
    row = _by_id(_run(adata[:, keep].copy()))["NK cell"]
    assert "3 of 4 NK cell markers are not in the matrix" in row["hint"]


def test_a_mixture_is_named_and_one_lineage_is_not():
    def row(name, genes, presence):
        return {"name": name, "score": 2.0, "lead_genes": genes, "presence": presence}

    b_nk = {"ranking": [row("B cell", ["A", "B"], 0.5), row("NK cell", ["C", "D"], 0.45)]}
    assert "possible mixture: B cell genes in 50%" in explain._mixture_note(b_nk, "human")
    pure = {"ranking": [row("B cell", ["A", "B"], 0.9), row("NK cell", ["C", "D"], 0.45)]}
    assert explain._mixture_note(pure, "human") is None
    child = {
        "ranking": [row("fibroblast", ["A", "B"], 0.5), row("alveolar fibroblast", ["C", "D"], 0.5)]
    }
    assert explain._mixture_note(child, "human") is None


def test_a_tiny_titled_cluster_is_flagged_without_a_model():
    adata = _data()
    labels = adata.obs["leiden"].to_numpy(dtype=object).copy()
    labels[:5] = "tiny"
    adata.obs["leiden"] = labels
    report = _run(adata)
    row = _by_id(report)["tiny"]
    assert (row["label"], row["hint"]) == ("B cell", "fewer than 20 cells")
    assert "tiny" in {item["cluster"] for item in report["review"]}


def test_settling_is_unchanged_by_the_new_hints():
    settled = settle_cluster(marker="fibroblast", name=None, added=[], check={"action": "escalate"})
    assert (settled["written_label"], settled["hint"]) == (None, None)


# --- input messages ---------------------------------------------------------


def test_ensembl_ids_and_the_other_species_are_recognized():
    adata = _data()
    symbols = adata.var_names.astype(str)
    adata.var["feature_name"] = symbols
    adata.var_names = [f"ENSG{i:011d}" for i in range(adata.n_vars)]
    with pytest.raises(ValueError, match="Ensembl ids.*adata.var\\['feature_name'\\]"):
        _run(adata)
    adata.var_names = [name.capitalize() for name in symbols]
    with pytest.raises(ValueError, match="look like mouse genes"):
        _run(adata)


def test_low_coverage_warns_and_a_targeted_panel_does_not(caplog):
    adata = _data()
    with caplog.at_level(logging.WARNING):
        _run(adata, targeted_panel=True)
    assert "positive markers are in var_names" not in caplog.text
    with caplog.at_level(logging.WARNING):
        _run(adata)
    assert "positive markers are in var_names" in caplog.text


def test_a_failed_dotplot_keeps_the_report(monkeypatch, tmp_path, caplog):
    def locked(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("annotuneagent.workflow.plot_marker_panels", locked)
    report = _run(_data(), dotplot_path=tmp_path / "x.pdf")
    assert report["all_labeled"] and report["dotplot"] is None
    assert report["dotplot_error"].startswith("PermissionError")
    assert "the dotplot was not written" in caplog.text


def test_prepare_says_why_a_second_call_fails():
    adata = AnnData(np.full((4, 3), 0.5), layers={"counts": np.ones((4, 3))})
    adata.uns["annotune_prep"] = {}
    with pytest.raises(ValueError, match="already prepared"):
        ata.prepare(adata, species="human")


def test_prepare_rejects_cells_with_no_sample():
    adata = AnnData(np.ones((4, 3)), obs={"sample": ["a", "a", None, "b"]})
    with pytest.raises(ValueError, match="1 cells with no sample"):
        ata.prepare(adata, species="human")


# --- command line -----------------------------------------------------------


def test_cli_prints_one_line_and_exits_2(tmp_path, capsys):
    path = tmp_path / "in.h5ad"
    with ad.settings.override(allow_write_nullable_strings=True):
        _data().write_h5ad(path)
    argv = ["--input", str(path), "--species", "human", "--output", str(tmp_path / "o.json")]
    assert main([*argv, "--cluster-key", "leidn"]) == 2
    err = capsys.readouterr().err
    assert "error: obs has no column 'leidn'; it has leiden" in err
    assert "Traceback" not in err
    with pytest.raises(KeyError):
        main([*argv, "--cluster-key", "leidn", "--debug"])


def test_cli_exits_3_when_every_model_call_failed(tmp_path, monkeypatch):
    path, out = tmp_path / "in.h5ad", tmp_path / "o.json"
    with ad.settings.override(allow_write_nullable_strings=True):
        _data().write_h5ad(path)

    def fetch(*_args, **_kwargs):
        raise ServerError("boom", 500)

    monkeypatch.setattr("annotuneagent.workflow.fetch_name", fetch)
    argv = ["--input", str(path), "--cluster-key", "leiden", "--species", "human"]
    argv += ["--output", str(out), "--output-h5ad", str(tmp_path / "o.h5ad")]
    assert main([*argv, "--name-url", "http://127.0.0.1:1"]) == 3
    # The marker titles are still written.
    assert json.loads(out.read_text(encoding="utf-8"))["model_summary"]["failed"] == 3
