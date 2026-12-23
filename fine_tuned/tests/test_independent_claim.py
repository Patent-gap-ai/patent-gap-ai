"""Every patent gets at least one independent claim (src/analysis/llm_tasks.choose_claim_types). Offline."""
import json

import pytest

from src.analysis.llm_tasks import choose_claim_types

CLAIMS = [(1, "A method of exercising a cat."), (2, "The method of claim 1 wherein x."),
          (3, "The method of claim 1 wherein y."), (4, "A device for exercising a cat.")]


class LLM:
    key = "fake"

    def __init__(self, *types):
        self.reply = json.dumps({f"claim_{n}": f"{t}_claim" for n, t in enumerate(types, 1)})

    def chat(self, *a, **k):
        return self.reply


@pytest.mark.parametrize("answer, expected", [
    (("core", "asserted", "pivotal", "asserted"), ("independent", "asserted", "pivotal", "asserted")),  # none: claim 1
    (("core", "asserted", "pivotal", "independent"), ("core", "asserted", "pivotal", "independent")),   # kept as is
    (("core", "core", "core", "core"), ("independent", "core", "core", "core")),                        # all the same
])
def test_there_is_always_an_independent_claim(answer, expected):
    types = choose_claim_types(LLM(*answer), CLAIMS)
    assert tuple(types[n] for n in range(1, 5)) == tuple(f"{t}_claim" for t in expected)
