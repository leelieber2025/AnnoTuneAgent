from itertools import pairwise

import numpy as np
import pytest
from anndata import AnnData

from annotuneagent.evidence import _cpus, _group_linear_sums, _nnz_edges, marker_statistics


def test_marker_statistics_names_the_missing_gene():
    adata = AnnData(X=np.ones((6, 2)))
    adata.var_names = ["A", "B"]
    mask = np.array([True] * 3 + [False] * 3)
    with pytest.raises(KeyError, match="'C'"):
        marker_statistics(adata, [mask], ["A", "C"])


def test_marker_statistics_rejects_duplicate_var_names():
    adata = AnnData(X=np.ones((6, 2)))
    adata.var_names = ["A", "A"]
    mask = np.array([True] * 3 + [False] * 3)
    with pytest.raises(ValueError, match="not unique"):
        marker_statistics(adata, [mask], ["A"])


def test_shifted_norm_matches_cp10k_logfc():
    import scanpy as sc

    counts = np.array(
        [
            [20.0, 0.0, 2480.0],
            [25.0, 0.0, 2475.0],
            [15.0, 0.0, 2485.0],
            [0.0, 20.0, 2480.0],
            [0.0, 25.0, 2475.0],
            [0.0, 15.0, 2485.0],
        ],
        dtype=np.float64,
    )
    a_cp10k = AnnData(X=counts.copy())
    a_cp10k.var_names = ["A", "B", "HK"]
    sc.pp.normalize_total(a_cp10k, target_sum=1e4)
    sc.pp.log1p(a_cp10k)
    a_cp10k.uns["annotune_norm_target"] = 1e4

    a_shifted = AnnData(X=counts.copy())
    a_shifted.var_names = ["A", "B", "HK"]
    sc.pp.normalize_total(a_shifted, target_sum=None)
    sc.pp.log1p(a_shifted)
    a_shifted.uns["annotune_norm_target"] = 2500.0

    mask = np.array([True, True, True, False, False, False])
    row_cp10k = marker_statistics(a_cp10k, [mask], ["A", "B"])[0]
    row_shifted = marker_statistics(a_shifted, [mask], ["A", "B"])[0]
    assert np.isclose(row_cp10k["A"][4], row_shifted["A"][4], atol=1e-6)
    assert np.isclose(row_cp10k["B"][4], row_shifted["B"][4], atol=1e-6)


def test_nnz_edges_balance_stored_counts():
    # Ten fat columns, then ninety columns with one stored value each.
    lengths = np.array([100] * 10 + [1] * 90, dtype=np.int64)
    indptr = np.zeros(lengths.size + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(lengths)
    edges = _nnz_edges(indptr, workers=4)
    counts = [int(indptr[stop] - indptr[start]) for start, stop in pairwise(edges)]
    equal = [int(indptr[(index + 1) * 25] - indptr[index * 25]) for index in range(4)]
    assert edges[0] == 0 and edges[-1] == 100
    assert sum(counts) == int(indptr[-1])
    assert max(counts) < max(equal)


def test_sparse_cluster_sums_match_one_thread(monkeypatch):
    from scipy import sparse

    rng = np.random.default_rng(0)
    dense = rng.random((40, 12))
    dense[dense < 0.8] = 0.0
    matrix = sparse.csr_matrix(dense)
    codes = np.array([i % 3 for i in range(40)], dtype=np.int32)
    monkeypatch.setattr("annotuneagent.evidence._cpus", lambda: 1)
    one, _totals = _group_linear_sums(matrix, codes, 3)
    monkeypatch.setattr("annotuneagent.evidence._cpus", lambda: 8)
    many, _totals = _group_linear_sums(matrix, codes, 3)
    assert one.shape == (3, 12)
    assert np.array_equal(one, many)


def test_thread_limit_caps_workers(monkeypatch):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    monkeypatch.setattr("annotuneagent.evidence.os.cpu_count", lambda: 16)
    assert _cpus() == 1
