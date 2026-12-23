"""Small checks for the product page filters (no network: requests.get is faked)."""
from types import SimpleNamespace

import product_search as ps

PRODUCT_HTML = """<html><body><nav><a href="/manuals">Manuals</a></nav><main><h1>Pump X200</h1>
<p>Model No: X200-4. Technical data: 230 V, 50 Hz, 1200 rpm, 15 kg, 400 mm. Price 499 EUR. Add to cart.</p>
<p>The impeller and flow sensor feed a pressure valve controller.</p>
<a href="/docs/x200.pdf">Datasheet</a></main></body></html>""" + "<p>details</p>" * 60


def fake_get(html, final_url, status=200):
    return lambda url, **_: SimpleNamespace(status_code=status, text=html, url=final_url or url,
                                            headers={"Content-Type": "text/html"})


def test_blocked_reason():
    assert ps.blocked_reason("https://www.acme.com/", []) == "generic homepage"
    assert ps.blocked_reason("https://acme.com/en-us/", []) == "generic homepage"
    assert ps.blocked_reason("https://acme.com/news/launch", []).startswith("news")
    assert ps.blocked_reason("https://en.wikipedia.org/wiki/Pump", []).startswith("marketplace")
    assert ps.blocked_reason("https://acme.com/products/x200", ["Acme AB"]).startswith("site of the patent owner")
    assert ps.blocked_reason("https://maker.com/products/x200", ["Acme AB"]) is None
    assert ps.blocked_reason("https://serax.com/products/bottle-opener", []) is None
    assert ps.blocked_reason("https://x.com/somebody", []).startswith("marketplace")
    assert ps.blocked_reason("https://smile.amazon.de/dp/B0123", []).startswith("marketplace")
    assert ps.blocked_reason("https://www.doing-goods.com/shop/scarlett-shell-bottle-opener-126279", []) is None
    assert ps.blocked_reason("https://maker.com/shop/", []) == "search or category page"


def test_good_product_page_is_kept_and_qualifies(monkeypatch):
    monkeypatch.setattr(ps.requests, "get", fake_get(PRODUCT_HTML, None))
    ev = ps.fetch_page_evidence("https://maker.com/products/x200", ["impeller", "flow sensor", "valve", "pressure"])
    assert ev["rejected_reason"] is None and ev["text"]
    assert [d["type"] for d in ev["documents"]] == ["datasheet"]   # nav link ignored
    assert ev["commercial"]["available"]
    assert ps.qualification_status(ev, 90)["status"] == "qualified"
    assert "claim match 70% < 85%" in ps.qualification_status(ev, 70)["blocking_issues"]


def test_weak_page_and_redirect_are_rejected(monkeypatch):
    monkeypatch.setattr(ps.requests, "get", fake_get("<p>We build great solutions.</p>" * 20, None))
    assert ps.fetch_page_text("https://maker.com/solutions/water") is None
    monkeypatch.setattr(ps.requests, "get", fake_get(PRODUCT_HTML, "https://maker.com/"))
    ev = ps.fetch_page_evidence("https://maker.com/products/old-model")
    assert ev["rejected_reason"] == "redirected to generic homepage"
