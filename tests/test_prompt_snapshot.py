"""The prompt the GGUF receives, byte for byte.

The other tests replace ``render_prompt``. This one renders with the packaged
tokenizer. A digest that changes means the prompt is no longer the one the
weights were trained on: change it together with new weights, not to make the
test pass.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from annotuneagent.decide import SYSTEM_NAME, ranked_payload, user_text
from annotuneagent.hypotheses import Hypothesis

pytest.importorskip("transformers")
pytest.importorskip("jinja2")

USER = (
    '{"schema":"v10.1","species":"human","tissue":"","suspension":"cell","n_cells":120,'
    '"top_genes":[{"g":"CD3D","fc":2.5,"in":0.9,"out":0.1},{"g":"CD3E","fc":2.0,"in":0.8,'
    '"out":0.1},{"g":"NKG7","fc":1.5,"in":0.4,"out":0.2}],"dictionary_hits":[{"name":"T cell",'
    '"pos_hit":["CD3D","CD3E"],"low_pos":[],"n_pos":2,"absent_pos":[],"neg_high":["NKG7"],'
    '"neg_low":[]}]}'
)
PROMPT_SHA256 = "e752d42e7ca1d5fea32f6577e5dfb13f9155ced4c43a7eba858f372e4f66d4b7"
TOKEN_SHA256 = "1196a82bc408b61bf1b6130774752032479be5895d152f155a1d1a96f53e226c"
N_TOKENS = 390


def _payload() -> dict:
    return ranked_payload(
        [("CD3D", 2.5), ("CD3E", 2.0), ("NKG7", 1.5)],
        {"CD3D": 0.9, "CD3E": 0.8, "NKG7": 0.4},
        [Hypothesis("T cell", ("CD3D", "CD3E"), negative=("NKG7",))],
        pct_out={"CD3D": 0.1, "CD3E": 0.1, "NKG7": 0.2},
        species="human",
        suspension="cell",
        n_cells=120,
        cluster="0",
    )


def test_user_message_is_fixed():
    assert user_text("name", _payload()) == USER


def test_rendered_prompt_and_tokens_are_fixed():
    from annotuneagent.local_lora import load_tokenizer, prompt_tokens, render_prompt

    prompt = render_prompt(SYSTEM_NAME, USER)
    assert prompt.startswith("<|im_start|>system\n" + SYSTEM_NAME)
    # Thinking is off: the reply starts after an empty think block.
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = list(load_tokenizer()(prompt, add_special_tokens=False).input_ids)
    assert prompt_tokens(prompt) == len(ids) == N_TOKENS
    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == PROMPT_SHA256
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == TOKEN_SHA256


def test_every_dictionary_name_fits_in_the_reply_budget():
    from annotuneagent.local_lora import prompt_tokens
    from annotuneagent.markers import load_entries

    longest = max(
        prompt_tokens(json.dumps({"action": "retest", "names": [entry.cell_type]}))
        for entry in load_entries()
    )
    # ``_completion`` asks for 64 tokens and ``complete`` reserves 32 of the context.
    assert longest < 32
