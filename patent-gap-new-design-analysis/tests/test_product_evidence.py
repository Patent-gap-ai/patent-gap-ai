import json

from src.analysis.product_evidence import assess, availability, rank_hits, status_of

DOC = ("This hub bearing unit has a bearing inner ring and a bearing outer ring. "
       "The seal has a first metal plate element with a cylindrical portion. Price 45 EUR. Add to cart.")
ELEMENTS = ["a bearing inner ring", "a first metal-plate element having a cylindrical portion",
            "a spring in the channel pressing the seal"]


class SaysYes:
    def chat(self, messages, format=None, options=None):
        return json.dumps({"says_it": True})


class SaysNo:
    def chat(self, messages, format=None, options=None):
        return json.dumps({"says_it": False})


class BrokenModel:
    def chat(self, *a, **k):
        raise RuntimeError("model down")


def test_element_without_a_matching_sentence_is_not_supported():
    ev = assess(SaysYes(), "Hub X", "http://x/p1", ELEMENTS, DOC)
    assert (ev["supported"], ev["total"]) == (2, 3)        # the spring element has no sentence in the document
    assert ev["status"] == "needs_review" and ev["availability"] == "verified"
    assert ev["rows"][0]["evidence"] in DOC                # the quote is always a real sentence


def test_model_saying_no_removes_the_quote():
    ev = assess(SaysNo(), "Hub X", "http://x/p1", ELEMENTS, DOC)
    assert ev["supported"] == 0 and ev["status"] == "rejected"


def test_broken_model_never_raises_and_rejects():
    assert assess(BrokenModel(), "n", "u", ELEMENTS, DOC)["status"] == "rejected"


def test_status_and_availability():
    assert availability("This part is discontinued.") == "discontinued"
    assert status_of(0.9, "verified") == "credible"
    assert status_of(0.9, "discontinued") == "rejected"
    assert status_of(0.1, "verified") == "rejected"


def test_rank_hits_puts_matching_link_first():
    hits = [{"url": "http://a.com/category/shirts"}, {"url": "http://b.com/wheel-seal-spring"}]
    assert rank_hits(hits, ["wheel seal with spring"])[0]["url"].endswith("wheel-seal-spring")
