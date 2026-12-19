import json

from annotuneagent.decide import (
    SYSTEM_NAME,
    check_proposal,
    cluster_payload,
    parse_decision,
    propose_hypotheses,
    trial_support,
)
from annotuneagent.hypotheses import Hypothesis


def _measured(gene, logfc, pct_in, pct_out=0.1):
    return {"gene": gene, "logfc": logfc, "pct_in": pct_in, "pct_out": pct_out}


def test_check_keeps_a_supported_name_and_ignores_an_ambient_negative():
    proposal = Hypothesis("T cell", positive=("CD3E", "CD3D"), negative=("MS4A1",))
    other = Hypothesis("B cell", positive=("MS4A1", "CD79A"), negative=("CD3E",))
    measurements = {
        "CD3E": _measured("CD3E", 2.0, 0.8),
        "CD3D": _measured("CD3D", 1.5, 0.7),
        "MS4A1": _measured("MS4A1", -1.0, 0.9),
        "CD79A": _measured("CD79A", 0.1, 0.1),
    }
    result = check_proposal("T cell", [proposal, other], measurements)
    assert result["action"] == "agree"
    assert result["name"] == "T cell"
    assert result["also_clean"] == []


def test_check_distinguishes_moderate_and_severe_negatives():
    proposal = Hypothesis("T cell", positive=("CD3E", "CD3D"), negative=("MS4A1",))
    moderate = {
        "CD3E": _measured("CD3E", 2.0, 0.8),
        "CD3D": _measured("CD3D", 1.5, 0.7),
        "MS4A1": _measured("MS4A1", 1.2, 0.35),
    }
    res_mod = check_proposal("T cell", [proposal], moderate)
    assert res_mod["reason"] == "conflict"
    assert res_mod["severe_negative"] is False
    assert res_mod["negative_genes"] == ["MS4A1"]
    assert res_mod["proposal_support"] == 2

    severe = {
        "CD3E": _measured("CD3E", 2.0, 0.8),
        "CD3D": _measured("CD3D", 1.5, 0.7),
        "MS4A1": _measured("MS4A1", 2.5, 0.55),
    }
    res_sev = check_proposal("T cell", [proposal], severe)
    assert res_sev["reason"] == "conflict"
    assert res_sev["severe_negative"] is True
    assert res_sev["negative_genes"] == ["MS4A1"]


def test_check_drops_a_name_when_a_negative_marker_is_enriched():
    proposal = Hypothesis("T cell", positive=("CD3E", "CD3D"), negative=("MS4A1",))
    measurements = {
        "CD3E": _measured("CD3E", 2.0, 0.8),
        "CD3D": _measured("CD3D", 1.5, 0.7),
        "MS4A1": _measured("MS4A1", 1.2, 0.4),
    }
    result = check_proposal("T cell", [proposal], measurements)
    assert result["action"] == "escalate"
    assert result["name"] is None


def test_check_replaces_an_unsupported_name_with_the_one_clean_candidate():
    wrong = Hypothesis("fibroblast", positive=("COL1A1", "DCN"), negative=())
    right = Hypothesis("parietal cell", positive=("ATP4A", "ATP4B"), negative=("MUC5AC",))
    measurements = {
        "COL1A1": _measured("COL1A1", 0.1, 0.1),
        "DCN": _measured("DCN", 0.2, 0.2),
        "ATP4A": _measured("ATP4A", 3.0, 0.9),
        "ATP4B": _measured("ATP4B", 2.4, 0.8),
        "MUC5AC": _measured("MUC5AC", -2.0, 0.05),
    }
    result = check_proposal("fibroblast", [wrong, right], measurements)
    assert result["action"] == "replace"
    assert result["name"] == "parietal cell"


def test_check_escalates_when_two_alternatives_are_clean():
    one = Hypothesis("T cell", positive=("CD3E", "CD3D"), negative=())
    two = Hypothesis("NK cell", positive=("NKG7", "GNLY"), negative=())
    measurements = {
        "CD3E": _measured("CD3E", 2.0, 0.8),
        "CD3D": _measured("CD3D", 1.5, 0.7),
        "NKG7": _measured("NKG7", 2.2, 0.8),
        "GNLY": _measured("GNLY", 1.8, 0.6),
    }
    result = check_proposal("fibroblast", [one, two], measurements)
    assert result["action"] == "escalate"


def test_hit_order_ignores_the_file_name():
    from annotuneagent.decide import ranked_payload

    order = [("A", 4.0), ("B", 3.0), ("C", 2.0), ("D", 1.0)]
    pct = {gene: 0.9 for gene in "ABCD"}
    hypotheses = [Hypothesis(gene, positive=(gene,)) for gene in "ABCD"]
    renamed = ranked_payload(order, pct, hypotheses, source="run1.h5ad", donor="d", cluster="0")
    copied = ranked_payload(
        order, pct, hypotheses, source="copy_of_run1.h5ad", donor="d", cluster="0"
    )
    api = ranked_payload(order, pct, hypotheses, donor="d", cluster="0")
    names = [item["name"] for item in renamed["dictionary_hits"]]
    assert names == [item["name"] for item in copied["dictionary_hits"]]
    assert names == [item["name"] for item in api["dictionary_hits"]]
    assert names != ["A", "B", "C", "D"]


def test_enriched_support_gene_is_listed_and_a_low_one_is_not():
    from annotuneagent.decide import ranked_payload

    payload = ranked_payload(
        [("Cd3e", 3.0), ("Cd4", 2.0), ("Cd40lg", 1.2)],
        {"Cd3e": 0.8, "Cd4": 0.7, "Cd40lg": 0.4, "Foxp3": 0.9},
        [
            Hypothesis(
                "CD4 T",
                positive=("Cd3e", "Cd4"),
                support=("Cd40lg", "Foxp3"),
            )
        ],
    )
    genes = payload["dictionary_hits"][0]["pos_hit"]
    assert genes == ["Cd3e", "Cd4", "Cd40lg"]
    assert "Foxp3" not in {item["g"] for item in payload["top_genes"]}


def test_undetected_gene_is_not_a_dictionary_hit():
    from annotuneagent.decide import ranked_payload

    payload = ranked_payload(
        [("Nkg7", 2.5), ("Prph", 1.5), ("Uchl1", 2.6)],
        {"Nkg7": 0.003, "Prph": 0.42, "Uchl1": 0.94},
        [
            Hypothesis("NK cell", positive=("Nkg7",)),
            Hypothesis("sensory neuron", positive=("Prph",)),
        ],
        species="mouse",
        tissue="drg",
    )
    assert [item["name"] for item in payload["dictionary_hits"]] == ["sensory neuron"]
    assert "Nkg7" not in payload["dictionary_hits"][0]["pos_hit"]


def test_t_subtype_without_a_receptor_is_not_a_hit():
    from annotuneagent.decide import ranked_payload

    payload = ranked_payload(
        [("S100a4", 2.0), ("Cd44", 1.5), ("Lyz2", 3.0)],
        {"S100a4": 0.8, "Cd44": 0.7, "Lyz2": 0.9, "Cd3e": 0.02},
        [
            Hypothesis(
                "memory CD4 T cell",
                positive=("S100a4", "Cd44"),
                requires_any=("Cd3e", "Cd3d"),
            ),
            Hypothesis("monocyte", positive=("Lyz2",)),
        ],
    )
    assert [item["name"] for item in payload["dictionary_hits"]] == ["monocyte"]


def test_one_positive_gene_does_not_crowd_out_two():
    from annotuneagent.decide import ranked_payload

    hypotheses = [Hypothesis(f"type {i}", positive=(f"A{i}", f"B{i}")) for i in range(12)]
    hypotheses.append(Hypothesis("erythroblast", positive=("HBB",)))
    order = [("HBB", 30.0)]
    pct = {"HBB": 0.95}
    for i in range(12):
        order.extend([(f"A{i}", 2.0), (f"B{i}", 1.5)])
        pct[f"A{i}"] = 0.8
        pct[f"B{i}"] = 0.7
    payload = ranked_payload(order, pct, hypotheses, species="human", tissue="retina")
    names = [item["name"] for item in payload["dictionary_hits"]]
    assert "erythroblast" not in names
    assert len(names) == 12


def test_tissue_page_keeps_a_one_gene_retina_type():
    from annotuneagent.decide import ranked_payload

    payload = ranked_payload(
        [("ONECUT1", 4.0), ("GYPA", 8.0), ("RBPMS", 3.0), ("SNCG", 2.5)],
        {"ONECUT1": 0.7, "GYPA": 0.9, "RBPMS": 0.8, "SNCG": 0.75},
        [
            Hypothesis("retina horizontal cell", positive=("ONECUT1",)),
            Hypothesis("erythroblast", positive=("GYPA",)),
            Hypothesis("retinal ganglion cell", positive=("RBPMS", "SNCG")),
        ],
        species="human",
        tissue="retina",
    )
    names = [item["name"] for item in payload["dictionary_hits"]]
    assert names[0] == "retinal ganglion cell"
    assert "retina horizontal cell" in names
    assert "erythroblast" not in names


def test_one_positive_type_remains_when_it_is_the_only_candidate():
    from annotuneagent.decide import ranked_payload

    payload = ranked_payload(
        [("HBB", 5.0)],
        {"HBB": 0.9},
        [Hypothesis("erythroblast", positive=("HBB",))],
        species="human",
    )
    assert [item["name"] for item in payload["dictionary_hits"]] == ["erythroblast"]


def test_name_outside_the_hit_list_abstains():
    text = '{"action": "retest", "names": ["NK cell"]}'
    assert parse_decision(text, {"sensory neuron"}).action == "escalate"


def test_parse_decision_keeps_only_allowed_names_and_strips_fences():
    text = json.dumps(
        {
            "action": "retest",
            "names": ["NK cell", "made up"],
        }
    )
    decision = parse_decision(text, {"NK cell"})
    assert decision.names == ("NK cell",)
    fenced = f"```json\n{text}\n```"
    assert parse_decision(fenced, {"NK cell"}) == decision
    escalated = parse_decision('{"action": "escalate", "names": ["NK cell"]}', {"NK cell"})
    assert escalated.action == "escalate"
    assert escalated.names == ()


def test_propose_uses_enriched_genes():
    catalog = [
        Hypothesis("B cell", positive=("MS4A1",)),
        Hypothesis("T cell", positive=("CD3E",)),
    ]
    proposed = propose_hypotheses(catalog, ["MS4A1"], {"T cell"})
    assert [item.name for item in proposed] == ["B cell"]


def test_trial_support_requires_detection():
    try:
        parse_decision('{"names":["hepatocyte"]}')
    except ValueError as exc:
        assert "unknown action" in str(exc)
    else:
        raise AssertionError("name parser accepted a reply without action")
    positive = [{"gene": "ALB", "logfc": 25.0, "pct_in": 0.01, "pct_out": 0.0}]
    trial = trial_support(positive, ["PTPRC"], {})
    assert trial["n_positive_supported_detected"] == 0


def test_cluster_payload_lists_genes_and_dictionary_hits():
    import numpy as np
    from anndata import AnnData

    from annotuneagent.hypotheses import Hypothesis

    x = np.zeros((40, 3), dtype=float)
    x[:20, 0] = 5
    x[:20, 1] = 4
    x[20:, 2] = 5
    adata = AnnData(X=x, obs={"leiden": ["0"] * 20 + ["1"] * 20})
    adata.var_names = ["CD3E", "CD4", "CD8A"]
    adata.uns["log1p"] = {"base": None}
    payload = cluster_payload(
        adata,
        "leiden",
        "0",
        [Hypothesis("CD4 T", positive=("CD3E", "CD4"), negative=("CD8A",))],
        species="human",
        tissue="blood",
    )
    assert set(payload) == {
        "schema",
        "species",
        "tissue",
        "suspension",
        "n_cells",
        "top_genes",
        "dictionary_hits",
    }
    assert payload["schema"] == "v10.1"
    assert payload["n_cells"] == 20
    listed = {item["g"] for item in payload["top_genes"]}
    assert payload["dictionary_hits"][0]["name"] == "CD4 T"
    assert set(payload["dictionary_hits"][0]["pos_hit"]) <= listed
    assert payload["dictionary_hits"][0]["absent_pos"] == []
    assert "CD4 T" in {item["name"] for item in payload["dictionary_hits"]}
    assert "dictionary_hits" in SYSTEM_NAME


def test_v10_absent_pos_stratified_negatives_and_compact_json():
    from annotuneagent.decide import ranked_payload, user_text

    payload = ranked_payload(
        [("CD79A", 2.4), ("JCHAIN", 5.0), ("MILDNEG", 0.5), ("HIGHNEG", 1.5)],
        {
            "CD79A": 0.76,
            "JCHAIN": 0.92,
            "CD4": 0.14,
            "MS4A1": 0.02,
            "MILDNEG": 0.15,
            "HIGHNEG": 0.40,
        },
        [
            Hypothesis(
                "B cell",
                positive=("CD79A", "CD4", "MS4A1", "UNMEASURED_G"),
                negative=("MILDNEG", "HIGHNEG"),
            )
        ],
        pct_out={
            "CD79A": 0.10,
            "JCHAIN": 0.02,
            "CD4": 0.01,
            "MS4A1": 0.25,
            "MILDNEG": 0.02,
            "HIGHNEG": 0.05,
        },
        all_logfc={
            "CD79A": 2.4,
            "JCHAIN": 5.0,
            "CD4": 1.8,
            "MS4A1": -3.1,
            "MILDNEG": 0.5,
            "HIGHNEG": 1.5,
        },
        species="human",
        tissue="lung",
        n_cells=120,
    )
    hit = payload["dictionary_hits"][0]
    assert hit["pos_hit"] == ["CD79A"]
    assert hit["low_pos"] == ["CD4"]
    assert hit["absent_pos"] == ["MS4A1"]
    assert hit["unmeasured_pos"] == ["UNMEASURED_G"]
    assert hit["neg_high"] == ["HIGHNEG"]
    assert hit["neg_low"] == ["MILDNEG"]
    serialized = user_text("name", payload)
    assert '": ' not in serialized
    top_names = {item["g"] for item in payload["top_genes"]}
    assert "MS4A1" in top_names and "CD4" in top_names


def test_check_proposal_accepts_low_pos_and_ignores_ambient_negative():
    treg = Hypothesis("regulatory T cell", positive=("CD3E", "FOXP3"), negative=("MS4A1",))
    measurements = {
        "CD3E": _measured("CD3E", 2.1, 0.80, 0.12),
        # FOXP3 is low_pos: 14% in cluster, 1% outside, logfc 1.8
        "FOXP3": _measured("FOXP3", 1.8, 0.14, 0.01),
        # MS4A1 is ambient: pct_in=0.40, pct_out=0.39 (diff 0.01 < 0.05) -> not a true block
        "MS4A1": _measured("MS4A1", 1.2, 0.40, 0.39),
    }
    res = check_proposal("regulatory T cell", [treg], measurements)
    assert res["action"] == "escalate"
    assert res["reason"] == "escalate"
    assert res["proposal_support"] == 2


def test_parse_decision_rejects_invalid_names_or_empty_retest():
    import pytest

    from annotuneagent.decide import parse_decision

    with pytest.raises(ValueError, match="needs a dictionary name"):
        parse_decision(json.dumps({"action": "retest", "names": []}))
    with pytest.raises(ValueError, match="must be a list"):
        parse_decision(json.dumps({"action": "retest", "names": "CD3E"}))
    with pytest.raises(ValueError, match="unknown action"):
        parse_decision('{"action": "refuse"}')


def test_no_hits_means_no_name_is_allowed():
    from annotuneagent.decide import parse_decision

    named = json.dumps({"action": "retest", "names": ["invented cell"]})
    assert parse_decision(named, set()).action == "escalate"


def test_chat_reply_without_choices_is_a_runtime_error(monkeypatch):
    import io

    import pytest

    from annotuneagent import decide

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(
        decide.urllib.request,
        "urlopen",
        lambda *_a, **_k: Reply(b'{"error": {"message": "slot busy"}}'),
    )
    with pytest.raises(RuntimeError, match="no message content"):
        decide.post_chat("http://x", "system", {"a": 1})


def test_fetch_name_reads_a_completion(monkeypatch):
    from annotuneagent import decide

    seen = {}

    def stub(url, task, system, payload, *, maxlen, timeout, tokenizer, grammar=None, n_probs=0):
        seen["grammar"] = grammar
        seen["n_probs"] = n_probs
        return json.dumps({"action": "retest", "names": ["T cell"]})

    monkeypatch.setattr("annotuneagent.local_lora.complete_url", stub)
    decision = decide.fetch_name("http://127.0.0.1:8080", {"dictionary_hits": [{"name": "T cell"}]})
    assert decision.action == "retest"
    assert decision.names == ("T cell",)
    assert seen["grammar"] is not None and "T cell" in seen["grammar"]
    assert seen["n_probs"] == 5


def test_rank_measurements_reads_detection_for_ranked_genes():
    import numpy as np
    import pandas as pd
    from anndata import AnnData

    from annotuneagent.decide import rank_measurements

    names = {"0": ["G1", "G2", "G3"]}
    adata = AnnData(X=np.zeros((2, 3)))
    adata.uns["rank_genes_groups"] = {
        "names": names,
        "logfoldchanges": {"0": [2.0, -1.0, 0.5]},
        "pts": pd.DataFrame({"0": [0.9, 0.5, 0.1]}, index=["G1", "G2", "G3"]),
        "pts_rest": pd.DataFrame({"0": [0.2, 0.4, 0.0]}, index=["G3", "G2", "G1"]),
    }
    positive, measured = rank_measurements(adata, "0")
    assert [row["gene"] for row in positive] == ["G1", "G3"]
    assert measured["G1"] == {"gene": "G1", "logfc": 2.0, "pct_in": 0.9, "pct_out": 0.0}
    assert measured["G3"]["pct_out"] == 0.2
