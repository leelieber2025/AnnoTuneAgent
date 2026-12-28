"""Evidence arms, prompt masking, and the absent-marker rule."""

from __future__ import annotations

import json

import anndata as ad
import pytest
from test_abstain import _data, _top_hit

import annotuneagent as ata
from annotuneagent import ablate
from annotuneagent.decide import Decision, check_proposal
from annotuneagent.workflow import settle_cluster


def _row(logfc, pct_in, pct_out):
    return {"logfc": logfc, "pct_in": pct_in, "pct_out": pct_out}


HIT, GONE, RARE = _row(3, 0.8, 0.1), _row(-1, 0.01, 0.6), _row(-0.1, 0.01, 0.02)


def _payload():
    hit = {"name": "A", "pos_hit": ["P"], "low_pos": ["L"], "n_pos": 4, "absent_pos": ["X"]}
    hit |= {"neg_high": ["N"], "neg_low": [], "unmeasured_pos": ["U"]}
    sparse = {"name": "B", "pos_hit": [], "low_pos": ["L", "M"], "n_pos": 2, "absent_pos": []}
    sparse |= {"neg_high": [], "neg_low": []}
    genes = [f"G{i}" for i in range(34)] + ["N"] + ["P", "L", "M", "X"]
    return {"top_genes": [{"g": g} for g in genes], "dictionary_hits": [hit, sparse]}


def test_masking_removes_the_class_its_genes_and_its_candidates():
    payload = _payload()
    before = json.dumps(payload)
    assert ablate.mask_payload(payload, ablate.ALL) == payload
    found = ablate.mask_payload(payload, {ablate.UNMEASURED})
    assert json.dumps(payload) == before
    assert [hit["name"] for hit in found["dictionary_hits"]] == ["A"]
    hit = found["dictionary_hits"][0]
    assert hit["low_pos"] == hit["absent_pos"] == hit["neg_high"] == []
    assert hit["unmeasured_pos"] == ["U"]
    # N ranks in the Wilcoxon head, so it stays. L, M, and X were appended.
    assert [row["g"] for row in found["top_genes"]][-2:] == ["N", "P"]
    with pytest.raises(ValueError, match="unknown evidence"):
        ablate.mask_payload(payload, {"lowly"})


def test_absent_markers_block_only_when_asked_and_only_at_half():
    name = ata.Hypothesis("A", ("P1", "P2", "P3", "P4"))
    rows = {"P1": HIT, "P2": HIT, "P3": GONE, "P4": GONE}
    assert check_proposal("A", [name], rows)["action"] == "agree"
    found = check_proposal("A", [name], rows, absent_policy="block")
    assert (found["action"], found["reason"]) == ("escalate", "absent")
    assert found["absent_genes"] == ["P3", "P4"]
    # One of four is not enough, and a gene that is rare everywhere is not absent.
    for other in ({**rows, "P4": HIT}, {**rows, "P3": RARE, "P4": RARE}):
        assert check_proposal("A", [name], other, absent_policy="block")["action"] == "agree"


def test_a_blocked_candidate_is_not_a_replacement():
    names = [ata.Hypothesis("A", ("Q",)), ata.Hypothesis("B", ("P1", "P2", "P3", "P4"))]
    rows = {"Q": RARE, "P1": HIT, "P2": HIT, "P3": GONE, "P4": GONE}
    assert check_proposal("A", names, rows)["name"] == "B"
    assert check_proposal("A", names, rows, absent_policy="block")["name"] is None


def test_an_absent_block_is_not_written_and_names_its_genes():
    check = {"action": "escalate", "name": None, "reason": "absent", "proposal_support": 2}
    check |= {"severe_negative": False, "negative_genes": [], "absent_genes": ["P3"]}
    settled = settle_cluster(marker=None, name="B cell", added=[], ranking=[], check=check)
    assert settled["written_label"] is None


def test_low_detection_support_can_be_turned_off():
    name = ata.Hypothesis("A", ("P1", "P2"))
    rows = {"P1": _row(0.2, 0.15, 0.01), "P2": _row(0.2, 0.15, 0.01)}
    assert check_proposal("A", [name], rows)["proposal_support"] == 2
    assert check_proposal("A", [name], rows, use_low_pos=False)["proposal_support"] == 0


def test_an_unknown_absent_policy_is_rejected():
    with pytest.raises(ValueError, match="absent_policy must be one of ignore, block"):
        ata.TaskEndpoint(absent_policy="yes")


def test_the_block_reaches_the_report():
    """End to end: two fibroblast markers are moved to the B cells."""
    adata = _data()
    cells = (adata.obs["leiden"] == "fibroblast").to_numpy()
    donors = (adata.obs["leiden"] == "B cell").to_numpy()
    hyps = [
        ata.Hypothesis("fibroblast", ("DCN", "LUM", "COL1A1", "COL1A2")),
        ata.Hypothesis("B cell", ("MS4A1", "CD79A")),
        ata.Hypothesis("NK cell", ("NKG7", "GNLY")),
    ]
    for gene in ("COL1A1", "COL1A2"):
        column = adata.var_names.get_loc(gene)
        adata.X[donors, column] = adata.X[cells, column]
        adata.X[cells, column] = 0
    rows = {}
    for policy in ("ignore", "block"):
        endpoint = ata.TaskEndpoint(
            ask=lambda payload: Decision("retest", (_top_hit(payload),)), absent_policy=policy
        )
        report = ata.run(
            adata.copy(),
            "leiden",
            species="human",
            hypotheses=hyps,
            subcluster=False,
            models=ata.ModelChain(name=endpoint),
        )
        rows[policy] = next(r for r in report["clusters"] if r["cluster"] == "fibroblast")
    assert rows["ignore"]["label"] == "fibroblast"
    assert rows["block"]["label"] is None
    assert "absent markers COL1A1, COL1A2" in rows["block"]["hint"]


def _answer(payload):
    return Decision("retest", (_top_hit(payload),), margin=5.0)


def test_every_arm_runs_and_the_input_is_unchanged():
    adata = _data()
    before = adata.obs.copy()
    seen = []

    def ask(payload):
        seen.append(payload)
        return _answer(payload)

    models = ata.ModelChain(name=ata.TaskEndpoint(ask=ask))
    result = ablate.compare_evidence(
        adata, "leiden", "author", models=models, species="human", subcluster=False
    )
    assert adata.obs.equals(before)
    assert list(result["policies"]) == list(ablate.ARMS)
    assert result["policies"]["full"]["right"] == 3
    assert result["policies"]["full"]["prompts_changed"] == 0
    assert result["policies"]["absent_rule"]["prompts_changed"] == 0
    assert result["clusters"][0]["margin"]["full"] == 5.0
    assert result["clusters"][0]["margin"]["marker_only"] is None
    assert result["asked"] == len(seen) == len({json.dumps(p, sort_keys=True) for p in seen})
    with pytest.raises(ValueError, match="arms must be some of"):
        ablate.compare_evidence(
            adata, "leiden", "author", models=models, species="human", arms=["x"]
        )


def test_the_full_arm_matches_an_ordinary_run():
    models = ata.ModelChain(name=ata.TaskEndpoint(ask=_answer))
    report = ata.run(_data(), "leiden", species="human", models=models, subcluster=False)
    result = ablate.compare_evidence(
        _data(),
        "leiden",
        "author",
        models=models,
        species="human",
        arms=["high_neg", "full"],
        subcluster=False,
    )
    plain = {row["cluster"]: row["label"] for row in report["clusters"]}
    assert {row["cluster"]: row["high_neg"] for row in result["clusters"]} == plain
    full_models = ata.ModelChain(name=ata.TaskEndpoint(ask=_answer, evidence="full"))
    full_report = ata.run(_data(), "leiden", species="human", models=full_models, subcluster=False)
    assert {row["cluster"]: row["label"] for row in full_report["clusters"]} == {
        row["cluster"]: row["full"] for row in result["clusters"]
    }


def test_the_difference_is_paired_and_resampled_by_dataset():
    def dataset(arm):
        rows = [{"reference": "T", "right": {"full": True, "x": hit}} for hit in arm]
        return {"clusters": [*rows, {"reference": None, "right": {"full": True, "x": False}}]}

    few = ablate.paired_difference([dataset([True, False])], "x", "full")
    assert few == {"difference": -0.5}
    many = ablate.paired_difference([dataset([True, False])] * 6, "x", "full")
    assert many == {"difference": -0.5, "low": -0.5, "high": -0.5}


def test_the_command_line_writes_results(tmp_path, monkeypatch, capsys):
    with ad.settings.override(allow_write_nullable_strings=True):
        _data().write_h5ad(tmp_path / "a.h5ad")
    manifest = tmp_path / "sets.tsv"
    manifest.write_text(
        "path\tcluster_key\tlabel_key\tspecies\na.h5ad\tleiden\tauthor\thuman\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "annotuneagent.workflow.fetch_name", lambda _url, payload, **_extra: _answer(payload)
    )
    out = tmp_path / "o.json"
    argv = ["--manifest", str(manifest), "--output", str(out), "--name-url", "http://127.0.0.1:1"]
    assert ablate.main([*argv, "--arms", "full,high_only"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["arms"] == ["full", "high_only"]
    assert "vs full" in capsys.readouterr().out


def test_removing_negatives_counts_as_a_changed_prompt():
    adata = _data()
    fibro = (adata.obs["leiden"] == "fibroblast").to_numpy()
    donor = (adata.obs["leiden"] == "B cell").to_numpy()
    column = adata.var_names.get_loc("MS4A1")
    adata.X[fibro, column] = adata.X[donor, column] * 2
    hyps = [
        ata.Hypothesis("fibroblast", ("DCN", "LUM"), negative=("MS4A1",)),
        ata.Hypothesis("B cell", ("CD79A", "CD19")),
        ata.Hypothesis("NK cell", ("NKG7", "GNLY")),
    ]
    result = ablate.compare_evidence(
        adata,
        "leiden",
        "author",
        models=ata.ModelChain(name=ata.TaskEndpoint(ask=_answer)),
        species="human",
        hypotheses=hyps,
        arms=["full", "no_negative"],
        subcluster=False,
    )
    assert result["policies"]["no_negative"]["prompts_changed"] >= 1


def test_rescore_separates_exact_from_coarser_names(tmp_path, capsys):
    def row(reference, full, high, right=(True, True)):
        flags = dict(zip(("full", "high_only"), right, strict=True))
        return {"reference": reference, "full": full, "high_only": high, "right": flags}

    fine = "CD8-positive, alpha-beta T cell"
    rows = [
        row(fine, fine, "T cell"),
        row("T cell", None, fine, (False, True)),
        row("B cell", "T cell", "B cell", (False, True)),
        row(None, "B cell", "B cell", (False, False)),
    ]
    saved = {"arms": ["full", "high_only"], "datasets": [{"path": "a.h5ad", "clusters": rows}]}
    manifest = tmp_path / "sets.tsv"
    manifest.write_text(
        "path\tcluster_key\tlabel_key\tspecies\na.h5ad\tleiden\tauthor\thuman\n", encoding="utf-8"
    )
    path = tmp_path / "o.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    _exact, total = ablate.rescore(saved, ablate._read_manifest(manifest))
    assert total["full"] == {"exact": 1, "coarser": 0, "finer": 0, "wrong": 1, "blank": 1}
    assert total["high_only"] == {"exact": 1, "coarser": 1, "finer": 1, "wrong": 0, "blank": 0}
    assert ablate.main(["--manifest", str(manifest), "--rescore", str(path)]) == 0
    assert "coarser" in capsys.readouterr().out


def test_negatives_can_stay_in_the_rules_only():
    """A strong negative blocks the name although the prompt does not show it."""
    adata = _data()
    fibro = (adata.obs["leiden"] == "fibroblast").to_numpy()
    donor = (adata.obs["leiden"] == "B cell").to_numpy()
    column = adata.var_names.get_loc("MS4A1")
    adata.X[fibro, column] = adata.X[donor, column] * 2
    hyps = [
        ata.Hypothesis("fibroblast", ("DCN", "LUM"), negative=("MS4A1",)),
        ata.Hypothesis("B cell", ("CD79A", "CD19")),
        ata.Hypothesis("NK cell", ("NKG7", "GNLY")),
    ]
    seen = []

    def ask(payload):
        seen.append(payload)
        return _answer(payload)

    def compare(arms):
        seen.clear()
        result = ablate.compare_evidence(
            adata,
            "leiden",
            "author",
            models=ata.ModelChain(name=ata.TaskEndpoint(ask=ask)),
            species="human",
            hypotheses=hyps,
            arms=arms,
            subcluster=False,
        )
        shown = any(hit["neg_high"] for payload in seen for hit in payload["dictionary_hits"])
        row = next(item for item in result["clusters"] if item["cluster"] == "fibroblast")
        return row[arms[0]], shown

    assert compare(["high_only"]) == ("fibroblast", False)
    assert compare(["high_neg_rule"]) == (None, False)
    assert compare(["high_neg"]) == (None, True)


def test_a_reference_from_a_few_labeled_cells_can_be_left_out(tmp_path, capsys):
    adata = _data()
    fibro = adata.obs_names[adata.obs["leiden"] == "fibroblast"]
    nk = adata.obs_names[adata.obs["leiden"] == "NK cell"]
    adata.obs["author"] = adata.obs["author"].astype(object)
    # 4 of 60 fibroblast cells keep a label. A third of the NK cells have another one.
    adata.obs.loc[fibro[4:], "author"] = None
    adata.obs.loc[nk[:20], "author"] = "T cell"
    quality = ablate.reference_quality(adata.obs, "leiden", "author")
    assert quality["fibroblast"] == (pytest.approx(4 / 60), 1.0)
    assert quality["NK cell"] == (1.0, pytest.approx(2 / 3))
    adata.obs["author"] = adata.obs["author"].astype("category")
    with ad.settings.override(allow_write_nullable_strings=True):
        adata.write_h5ad(tmp_path / "a.h5ad")
    manifest = tmp_path / "sets.tsv"
    manifest.write_text(
        "path\tcluster_key\tlabel_key\tspecies\na.h5ad\tleiden\tauthor\thuman\n", encoding="utf-8"
    )
    names = ("B cell", "NK cell", "fibroblast")
    rows = [
        {"cluster": n, "reference": n, "full": n, "x": None, "right": {"full": True, "x": False}}
        for n in names
    ]
    saved = {"arms": ["full", "x"], "datasets": [{"path": "a.h5ad", "clusters": rows}]}
    read = ablate._read_manifest(manifest)
    counts = [
        ablate.rescore(saved, read, min_labeled=a, min_purity=b)[1]["full"]["exact"]
        for a, b in ((0, 0), (0.5, 0), (0.5, 0.7))
    ]
    assert counts == [3, 2, 1]
    path = tmp_path / "o.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    argv = ["--manifest", str(manifest), "--rescore", str(path), "--min-labeled", "0.5"]
    assert ablate.main(argv) == 0
    assert "2 of 3 clusters" in capsys.readouterr().out
