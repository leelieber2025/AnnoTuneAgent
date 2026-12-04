"""Tests for Phase 3 engineering upgrades: targeted panel, gene aliases, evaluate, auto-tissue, concurrent HTTP."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from annotuneagent.annotate import annotate
from annotuneagent.arbitrate import score_hypothesis
from annotuneagent.evaluate import evaluate
from annotuneagent.evidence import GeneEvidence, resolve_gene_aliases
from annotuneagent.hypotheses import Hypothesis
from annotuneagent.workflow import suggest_tissues


def test_targeted_panel_scoring_normalizes_by_measured_positives() -> None:
    hyp = Hypothesis("T cell", ("CD3D", "CD3E", "CD3G", "TRAC"), ())
    pos = [
        GeneEvidence("CD3D", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True),
        GeneEvidence("CD3E", "positive", 0.8, 0.05, 3.0, 0.1, 2.0, 0.001, True),
        GeneEvidence("CD3G", "positive", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False),
        GeneEvidence("TRAC", "positive", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False),
    ]
    full = score_hypothesis(hyp, pos, [], targeted_panel=False)
    targeted = score_hypothesis(hyp, pos, [], targeted_panel=True)
    assert full.score == 1.0
    assert targeted.score == 2.0


def test_gene_alias_fallback_resolves_legacy_symbols() -> None:
    present = {"IGJ", "MZB1", "CD3D"}
    resolved = resolve_gene_aliases(["JCHAIN", "MZB1", "MISSING"], present)
    assert resolved == {"JCHAIN": "IGJ", "MZB1": "MZB1"}

    # Canonical symbol takes precedence when both are present
    assert resolve_gene_aliases(["JCHAIN"], {"JCHAIN", "IGJ"}) == {"JCHAIN": "JCHAIN"}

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
