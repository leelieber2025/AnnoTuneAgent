"""Abstain policies, their comparison, and the provenance record."""

from __future__ import annotations

import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData

import annotuneagent as ata
from annotuneagent import abstain
from annotuneagent.decide import Decision
from annotuneagent.workflow import provenance, settle_cluster

PANELS = {
    "B cell": ("MS4A1", "CD79A", "CD79B", "CD19", "BANK1"),
    "NK cell": ("NKG7", "GNLY", "KLRD1", "KLRF1"),
    "fibroblast": ("DCN", "LUM", "COL1A1", "COL1A2", "PDGFRA"),
}


def _data(cells: int = 60) -> AnnData:
    rng = np.random.default_rng(0)
    genes = [gene for panel in PANELS.values() for gene in panel] + [f"BG{i}" for i in range(80)]
    blocks, labels = [], []
    for name, panel in PANELS.items():
        rate = np.full(len(genes), 0.05)
        rate[-80:] = 2.0
        rate[[genes.index(gene) for gene in panel]] = 6.0
        blocks.append(rng.poisson(rate, (cells, len(genes))))
        labels += [name] * cells
    obs = pd.DataFrame({"leiden": labels, "author": labels})
    obs.index = [f"c{i}" for i in range(len(obs))]
    adata = AnnData(np.vstack(blocks).astype(np.float32), obs=obs, var=pd.DataFrame(index=genes))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def _top_hit(payload) -> str | None:
    """The hit with the most enriched positives, which is the true type here."""
    hits = payload["dictionary_hits"]
    return max(hits, key=lambda hit: len(hit["pos_hit"]))["name"] if hits else None


def _low_margin(payload):
    return Decision("retest", (_top_hit(payload),), margin=0.3)


def _fibroblast(reply, monkeypatch, policy: str, threshold: float | None = 0.5):
    def fetch(url, payload, *, abstain_threshold, **_extra):
        from annotuneagent.decide import apply_abstain_threshold

        decision = reply(payload)
        return apply_abstain_threshold(decision, decision.margin, abstain_threshold)

    monkeypatch.setattr("annotuneagent.workflow.fetch_name", fetch)
    endpoint = ata.TaskEndpoint(
        url="http://127.0.0.1:1", abstain_policy=policy, abstain_threshold=threshold
    )
    report = ata.run(
        _data(),
        "leiden",
        species="human",
        subcluster=False,
        models=ata.ModelChain(name=endpoint),
    )
    return next(row for row in report["clusters"] if row["cluster"] == "fibroblast"), report


@pytest.mark.parametrize(
    ("policy", "low_margin", "abstained"),
    [("blank", None, None), ("agree", "fibroblast", None), ("marker", "fibroblast", "fibroblast")],
)
def test_what_each_policy_writes(monkeypatch, policy, low_margin, abstained):
    row, _report = _fibroblast(_low_margin, monkeypatch, policy)
    assert row["label"] == low_margin
    row, report = _fibroblast(lambda _payload: Decision("escalate"), monkeypatch, policy)
    assert row["label"] == abstained
    if abstained:
        assert (row["status"], row["reason"]) == ("review", "abstain_fallback")
        assert row["hint"].startswith("model abstained, written from the marker score")
        priority = {item["cluster"]: item["priority"] for item in report["review"]}
        assert priority["fibroblast"] == 1


def test_a_different_low_margin_name_is_a_conflict(monkeypatch):
    def other(_payload):
        return Decision("retest", ("myofibroblast",), margin=0.3)

    for policy in ("agree", "marker"):
        assert _fibroblast(other, monkeypatch, policy)[0]["label"] is None


def test_a_fallback_never_replaces_a_mixture():
    ranking = [
        {"name": "T cell", "score": 3.0, "program_specific": True, "program_on": True},
        {"name": "NK cell", "score": 2.9, "program_specific": True, "program_on": True},
    ]
    settled = settle_cluster(
        marker="T cell",
        name=None,
        added=[],
        ranking=ranking,
        check={"action": "escalate"},
        fallback="T cell",
    )
    assert (settled["written_label"], settled["final_reason"]) == (None, "cytotoxic_mixture")


def test_an_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="abstain_policy must be one of blank, agree, marker"):
        ata.TaskEndpoint(abstain_policy="yes")


# --- comparison -------------------------------------------------------------


def _compare(reply, **kwargs):
    asked = []

    def ask(payload):
        asked.append(1)
        return reply(payload)

    adata = _data()
    before = adata.obs.copy()
    result = ata.compare_abstain(
        adata,
        "leiden",
        "author",
        models=ata.ModelChain(name=ata.TaskEndpoint(ask=ask)),
        species="human",
        subcluster=False,
        **kwargs,
    )
    pd.testing.assert_frame_equal(adata.obs, before)
    return result, len(asked)


def test_policies_share_one_set_of_replies():
    result, asked = _compare(_low_margin)
    assert asked == 3
    counts = result["policies"]
    assert counts["current"]["gained_right"] == 0
    assert counts["current"]["blank"] >= 1
    for policy in ("no_threshold", "agree", "marker"):
        assert counts[policy]["right"] == 3
        assert counts[policy]["gained_right"] == counts["current"]["blank"]
        assert counts[policy]["gained_wrong"] == 0


def test_agree_does_not_write_a_name_the_markers_do_not():
    def sibling(payload):
        name = _top_hit(payload)
        return Decision("retest", ("myofibroblast" if name == "fibroblast" else name,), margin=0.3)

    result = _compare(sibling)[0]
    row = next(item for item in result["clusters"] if item["cluster"] == "fibroblast")
    assert row["no_threshold"] == "myofibroblast"
    assert row["agree"] is row["marker"] is row["current"] is None


def test_gained_and_lost_names_are_counted_against_the_first_policy():
    def row(status, coarse, reference="B cell"):
        return {"status": status, "coarse": coarse, "exact": coarse, "reference": reference}

    before = [row("uncertain", False), row("uncertain", False), row("label", True)]
    before += [row("uncertain", False, None)]
    after = [row("label", True), row("label", False), row("uncertain", False)]
    after += [row("label", False, None)]
    found = abstain._count(after, before)
    assert (found["gained_right"], found["gained_wrong"]) == (1, 1)
    assert (found["lost_right"], found["lost_wrong"]) == (1, 0)
    assert (found["named"], found["right"], found["wrong"], found["no_reference"]) == (3, 1, 1, 1)


def test_counts_are_pooled_and_printed():
    result, _asked = _compare(_low_margin)
    total = abstain.pool_counts([result, result])
    assert total["agree"]["right"] == 6
    text = abstain.format_counts(total)
    assert text.splitlines()[1].startswith("current") and "100.0%" in text


def test_a_dead_server_stops_the_comparison(monkeypatch):
    from annotuneagent.local_lora import ServerError
    from annotuneagent.workflow import models

    monkeypatch.setattr(models, "_RETRY_SECONDS", 0.0)

    def fetch(*_args, **_kwargs):
        raise ServerError("boom", 500)

    monkeypatch.setattr("annotuneagent.workflow.fetch_name", fetch)
    chain = ata.ModelChain(name=ata.TaskEndpoint(url="http://127.0.0.1:1"))
    with pytest.raises(RuntimeError, match="needs every reply.*boom"):
        ata.compare_abstain(_data(), "leiden", "author", models=chain, species="human")


def test_the_manifest_runner_writes_after_each_dataset(tmp_path, monkeypatch, capsys):
    with ad.settings.override(allow_write_nullable_strings=True):
        _data().write_h5ad(tmp_path / "a.h5ad")
    manifest = tmp_path / "sets.tsv"
    manifest.write_text(
        "path\tcluster_key\tlabel_key\tspecies\ttissue\n"
        "a.h5ad\tleiden\tauthor\thuman\t\n"
        "gone.h5ad\tleiden\tauthor\thuman\t\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "annotuneagent.workflow.fetch_name", lambda _url, payload, **_extra: _low_margin(payload)
    )
    out = tmp_path / "o.json"
    argv = ["--manifest", str(manifest), "--output", str(out), "--name-url", "http://127.0.0.1:1"]
    assert abstain.main(argv) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [item["path"] for item in saved["datasets"]] == ["a.h5ad"]
    assert saved["skipped"][0]["path"] == "gone.h5ad"
    assert "gained right/wrong" in capsys.readouterr().out


# --- provenance -------------------------------------------------------------


def test_the_report_says_what_produced_it():
    report = ata.run(_data(), "leiden", species="human", min_margin=np.float32(0.25))
    found = json.loads(json.dumps(report["provenance"]))
    assert found["annotuneagent"] == ata.__version__
    assert found["settings"]["min_margin"] == 0.25
    assert found["model"] is None
    assert found["hypotheses"]["count"] >= 3
    assert len(found["dictionary_sha256"]) == 64
    assert found["ontology"]


def test_a_changed_dictionary_type_changes_the_record():
    user = [ata.Hypothesis("B cell", ("MS4A1",))]
    first = ata.run(_data(), "leiden", species="human")["provenance"]
    second = ata.run(_data(), "leiden", species="human", user_hypotheses=user)["provenance"]
    assert first["hypotheses"] != second["hypotheses"]
    assert first["dictionary_sha256"] == second["dictionary_sha256"]


def test_weights_are_identified_by_hash(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUFabc")
    found = provenance.file_identity(path)
    expected = hashlib.sha256(b"GGUFabc").hexdigest()
    assert found == {"file": "m.gguf", "bytes": 7, "sha256": expected}
    assert "error" in provenance.file_identity(tmp_path / "gone.gguf")


def test_a_password_in_the_server_url_is_not_recorded():
    assert provenance._public_url("https://me:secret@host:8443/x?key=1") == "https://host:8443/x"
