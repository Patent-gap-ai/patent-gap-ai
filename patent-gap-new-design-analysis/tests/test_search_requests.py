"""The patent sites must get as few requests as possible. Offline."""
import json

import pytest
import requests

from tests.test_false_completed import _response, real

KEYWORDS = [f"word{n}" for n in range(10)]          # 10 keywords = 4 searches per site
GOOD = json.dumps({"results": {"cluster": [{"result": [
    {"patent": {"publication_number": f"US{7000000 + n}B2", "title": f"{chr(97 + n) * 12}"}} for n in range(9)]}]}})


@pytest.fixture
def web(monkeypatch):
    """Counts the requests per site. web.google / web.fpo = the list of status codes to answer with."""
    class Web:
        google, fpo, sent = [200], [403], []

        def answer(self, _session, _method, url, **_):
            site = "google" if "patents.google.com" in url else "fpo"
            self.sent.append(site)
            codes = getattr(self, site)
            code = codes.pop(0) if len(codes) > 1 else codes[0]
            return _response(code, GOOD if code == 200 and site == "google" else "")
    web = Web()
    web.sent = []
    real.reset_search_state()
    monkeypatch.setattr(real, "BUSY_WAIT_S", 0)
    monkeypatch.setattr(requests.Session, "request", lambda s, m, u, **k: web.answer(s, m, u, **k))
    monkeypatch.setattr(real, "fetch_patent_claims",
                        lambda pid: {"title": "t", "abstract": "", "claims": ["A thing."], "url": ""})
    return web


def test_buckets_reuse_the_same_search(web):
    first, stats = real.search_candidates(KEYWORDS, "US", [], [], 3)
    assert (web.sent.count("google"), web.sent.count("fpo")) == (4, 1)     # a refused site is asked only once
    assert any("403" in e for e in stats["source_errors"])
    second, _ = real.search_candidates(KEYWORDS, "US", [c["_id"] for c in first], [], 3)
    assert len(web.sent) == 5                                              # the next bucket: no new request
    assert len(second) == 3 and not {c["_id"] for c in first} & {c["_id"] for c in second}


def test_busy_google_gets_one_second_chance(web):
    web.google = [503, 200]
    assert len(real.search_candidates(KEYWORDS, "US", [], [], 3)[0]) == 3


def test_google_that_stays_busy_is_not_asked_again(web):
    web.google = [503]
    for _ in range(2):
        with pytest.raises(real.PatentSearchFailed, match="refusing searches"):
            real.search_candidates(KEYWORDS, "US", [], [], 3)
    assert (web.sent.count("google"), web.sent.count("fpo")) == (2, 1)


def test_unreadable_pages_stop_the_search(web, monkeypatch):
    asked = []
    monkeypatch.setattr(real, "fetch_patent_claims", lambda pid: asked.append(pid))
    with pytest.raises(real.PatentSearchFailed, match="could be read"):
        real.search_candidates(KEYWORDS, "US", [], [], 3)
    assert len(asked) == real.MAX_FAILED_PAGES_IN_A_ROW
