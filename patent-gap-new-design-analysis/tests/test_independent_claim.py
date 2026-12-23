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


def test_dependent_claims_are_not_offered_independent():
    from src.analysis.schemas import claim_type_schema
    props = claim_type_schema([1, 2], {2}).model_json_schema()["properties"]
    assert "independent_claim" in props["claim_1"]["enum"]
    assert "independent_claim" not in props["claim_2"]["enum"]


def test_a_model_that_keeps_saying_independent_never_fails_the_fetch():
    """US6080436A with llama3.2-3b: claim 3 was called independent three times and the fetch failed."""
    claims = [(1, "A method of refreshing bread products."), (2, "The method of claim 1 including radiation."),
              (3, "The method of claim 1 including selecting rolls.")]

    class Stubborn(LLM):
        def __init__(self):
            self.calls = 0
            self.reply = json.dumps({"claim_1": "independent_claim", "claim_2": "core_claim",
                                     "claim_3": "independent_claim"})

        def chat(self, messages, format=None, **k):
            self.calls += 1
            assert "independent_claim" not in format["properties"]["claim_3"]["enum"]   # not offered...
            return self.reply                                                         # ...but answered anyway
    llm = Stubborn()
    types = choose_claim_types(llm, claims)
    assert types == {1: "independent_claim", 2: "core_claim", 3: "asserted_claim"} and llm.calls == 3