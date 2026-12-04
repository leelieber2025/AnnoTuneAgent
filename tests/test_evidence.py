import numpy as np
import pytest
from anndata import AnnData

from annotuneagent.evidence import marker_statistics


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
