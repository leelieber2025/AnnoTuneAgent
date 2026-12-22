"""Regressions for the 0.2.4 review."""

import gzip

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import annotuneagent as ata
from annotuneagent import geo
from annotuneagent.decide import wilcoxon_order
from annotuneagent.evidence import validate_expression


def _module():
    import sys

    return sys.modules["annotuneagent.prepare"]


def test_scrublet_calls_follow_cells_when_barcodes_repeat(monkeypatch):
    def fake(sub, **_kwargs):
        sub.obs["predicted_doublet"] = [True, False, False]
        sub.obs["doublet_score"] = [0.9, 0.1, 0.1]

    module = _module()
    monkeypatch.setattr(module.sc.pp, "scrublet", fake)
    adata = AnnData(
        sparse.csr_matrix(np.ones((6, 4), dtype=np.float32)),
        obs=pd.DataFrame({"sample": list("aaabbb"), "row": range(6)}, index=list("xyzxyz")),
    )
    report = module._drop_doublets(adata, "sample", "10k")
    assert report["n_removed"] == 2
    assert adata.obs["row"].tolist() == [1, 2, 4, 5]
    assert not adata.obs["doublet_score"].isna().any()


def test_an_empty_cell_does_not_turn_off_the_mitochondrial_rule():
    rng = np.random.default_rng(0)
    counts = rng.poisson(5, size=(80, 60)).astype(np.float32)
    counts[:5, 0] += 400
    counts[10] = 0
    names = ["MT-CO1", *[f"G{i}" for i in range(59)]]
    adata = AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(80)]),
        var=pd.DataFrame(index=names),
    )
    report = _module()._filter_qc(adata, "human", None, 5.0, None)
    mito = report["batches"][0]["rules"][-1]
    assert mito["metric"] == "log1p_pct_counts_mt"
    assert np.isfinite(mito["median"]) and mito["n_removed"] == 5
    assert not {f"c{i}" for i in range(5)} & set(adata.obs_names)
    assert "c10" not in adata.obs_names


def test_a_log1p_flag_does_not_admit_raw_counts():
    adata = AnnData(np.array([[0.0, 20.0], [3.0, 1.0]]))
    adata.uns["log1p"] = {"base": None}
    with pytest.raises(ValueError, match="raw counts"):
        validate_expression(adata)


def test_wilcoxon_cache_follows_gene_names():
    rng = np.random.default_rng(0)
    values = rng.random((20, 3))
    values[:10, 0] += 3
    adata = AnnData(
        values,
        obs=pd.DataFrame({"c": ["a"] * 10 + ["b"] * 10}, index=[str(i) for i in range(20)]),
        var=pd.DataFrame(index=["A", "B", "C"]),
    )
    adata.uns["log1p"] = {"base": None}
    assert wilcoxon_order(adata, "c")["a"][0][0] == "A"
    adata.var_names = ["X", "Y", "Z"]
    assert wilcoxon_order(adata, "c")["a"][0][0] == "X"


def test_run_refuses_repeated_cell_names():
    adata = AnnData(np.ones((4, 2)), obs=pd.DataFrame({"c": list("aabb")}, index=list("xyxy")))
    adata.var_names = ["CD3D", "CD3E"]
    with pytest.raises(ValueError, match="obs_names are not unique"):
        ata.run(adata, "c", species="human")


def _pack(path, text):
    path.write_bytes(gzip.compress(text.encode()))


def test_geo_reads_a_compressed_two_column_gene_table(tmp_path):
    _pack(
        tmp_path / "matrix.mtx.gz",
        "%%MatrixMarket matrix coordinate integer general\n2 3 2\n1 1 4\n2 3 5\n",
    )
    _pack(tmp_path / "features.tsv.gz", "ENSG1\tCD3D\nENSG2\tMS4A1\n")
    _pack(tmp_path / "barcodes.tsv.gz", "a-1\nb-1\nc-1\n")
    adata = geo._read_folder(tmp_path)
    assert adata.shape == (3, 2)
    assert list(adata.var_names) == ["CD3D", "MS4A1"]
    assert adata.X[0, 0] == 4 and adata.X[2, 1] == 5


def test_geo_refuses_two_mtx_matrices_in_one_sample(tmp_path):
    sample = geo._Sample("GSM1")
    sample.files = [f"https://x/GSM1_{kind}_matrix.mtx.gz" for kind in ("ADT", "RNA")]
    with pytest.raises(ValueError, match="more than one mtx matrix"):
        geo._materialize(sample, tmp_path)


def test_check_measurements_use_pseudocount_one_not_scanpy_1e9():
    from annotuneagent.workflow.models import _check_measurements

    # Low-expression gene: 0.3 in cluster, 0.0 outside.
    # Scanpy's 1e-9 pseudocount yields log2FC > 10; pseudocount=1 gives ~0.38.
    x = np.zeros((40, 2), dtype=np.float32)
    x[:20, 0] = np.log1p(0.3)
    x[20:, 1] = np.log1p(5.0)
    adata = AnnData(
        x,
        obs=pd.DataFrame({"c": ["0"] * 20 + ["1"] * 20}, index=[f"c{i}" for i in range(40)]),
        var=pd.DataFrame(index=["LOWG", "OTHER"]),
    )
    adata.uns["log1p"] = {"base": None}
    mask = (adata.obs["c"] == "0").to_numpy()
    measured = _check_measurements(adata, [mask], ["LOWG"])[0]
    assert 0.3 < measured["LOWG"]["logfc"] < 0.5


def test_dictionary_parent_links_myofibroblast_and_cltmr():
    from annotuneagent.workflow.rules import _is_descendant, _lineage_resources, _same_lineage

    dag, label_map, _known = _lineage_resources("human")
    assert _same_lineage("myofibroblast", "fibroblast", "human", dag, label_map)
    assert _is_descendant("myofibroblast", "fibroblast", "human", dag, label_map)
    assert _is_descendant("C-LTMR", "sensory neuron", "mouse", dag, label_map)


def test_human_naive_cd4_and_cd8_include_lineage_markers():
    from annotuneagent.markers import load_entries

    by_name = {e.cell_type: e for e in load_entries() if e.species == "human"}
    assert "CD4" in by_name["naive CD4 T cell"].positive
    assert "CD8A" in by_name["naive CD8 T cell"].positive
    assert "CD8B" in by_name["naive CD8 T cell"].positive


def test_ribosomal_cluster_is_flagged_not_dropped_by_default(monkeypatch):
    from annotuneagent.workflow import _drop_ribosomal_clusters

    monkeypatch.setattr("annotuneagent.workflow.wilcoxon_order", lambda adata, cluster_key: {})
    monkeypatch.setattr(
        "annotuneagent.workflow.neighbors._ribosomal_signature", lambda _a, _c: True
    )
    adata = AnnData(
        np.ones((20, 2), dtype=np.float32),
        obs=pd.DataFrame({"leiden": ["0"] * 10 + ["1"] * 10}, index=[f"c{i}" for i in range(20)]),
    )
    record = {
        "cluster": "0",
        "written_label": None,
        "final_status": "review",
        "final_reason": "unresolved_evidence",
    }
    _drop_ribosomal_clusters(adata, "leiden", [record], {})
    assert adata.n_obs == 20
    assert record["final_reason"] == "low_quality"
    assert record["final_status"] == "review"
    assert record["hint"] == "ribosomal genes only"


def test_qc_patterns_do_not_misclassify_hbegf_or_rps6ka1():
    import re

    from annotuneagent.workflow.neighbors import _ribosomal_gene

    module = _module()
    hb_re = re.compile(module._HB["human"])
    ribo_re = re.compile(module._RIBO["human"])
    assert hb_re.search("HBA1") and hb_re.search("HBB")
    assert not hb_re.search("HBEGF")
    assert ribo_re.search("RPS6") and ribo_re.search("RPLP0") and ribo_re.search("RPSA")
    assert not ribo_re.search("RPS6KA1")
    assert not _ribosomal_gene("RPS6KA1")
    assert _ribosomal_gene("RPS6")


def test_incomplete_read_is_treated_as_runtime_failure():
    import http.client

    from annotuneagent.workflow.models import _is_runtime_failure

    assert _is_runtime_failure(http.client.IncompleteRead(b"partial"))


def test_sparse_specific_markers_still_support_a_name_in_the_check():
    from annotuneagent.decide import check_proposal
    from annotuneagent.workflow.models import _check_measurements

    # Two of 5,000 UMIs per cell: 18% detection inside, 1% outside.
    x = np.zeros((400, 3), dtype=np.float32)
    x[:18, 0] = x[18:36, 1] = np.log1p(2.0)
    x[100:103, 0] = x[103:106, 1] = np.log1p(2.0)
    x[:, 2] = 1.0
    adata = AnnData(
        x,
        obs=pd.DataFrame({"c": ["0"] * 100 + ["1"] * 300}, index=[f"c{i}" for i in range(400)]),
        var=pd.DataFrame(index=["FOXP3", "IL2RA", "OTHER"]),
    )
    adata.uns["log1p"] = {"base": None}
    mask = (adata.obs["c"] == "0").to_numpy()
    measured = _check_measurements(adata, [mask], ["FOXP3", "IL2RA"])[0]
    assert measured["FOXP3"]["logfc"] < 0.5
    names = [ata.Hypothesis("regulatory T cell", ("FOXP3", "IL2RA"))]
    assert check_proposal("regulatory T cell", names, measured)["proposal_support"] == 2


def test_a_flagged_ribosomal_cluster_is_listed_for_review_and_a_removed_one_is_not():
    from annotuneagent.workflow import _review_rows

    row = {
        "cluster": "0",
        "label": None,
        "reason": "low_quality",
        "hint": "ribosomal genes only",
        "ontology": None,
    }
    assert [item["cluster"] for item in _review_rows([{**row, "status": "review"}])] == ["0"]
    assert _review_rows([{**row, "status": "removed"}]) == []
