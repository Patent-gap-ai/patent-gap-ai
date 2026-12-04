"""Prompts for the LLM steps inside the analysis tools.

PRODUCT_INFRINGEMENT_ANALYZER is ported from Backend llm_brain/static_prompts.py (same placeholders),
with one change: the score is the model's judgement of overlap, not a "cosine similarity"
(an LLM cannot compute cosine similarity; the real embedding score is added later by scorer.py).
"""

REFERENCE_CLAIM_LABELLER = """
You are labelling the claims of one patent so they can be used to search for similar patents and products.

Patent id: <patent_id_replacement>
Title (may be empty): <title_replacement>
Abstract: <abstract_replacement>

Numbered claims (dependent claims say which claim they depend on):
<claims_replacement>

Return JSON with:
- "title": the patent title (use the given title if it is not empty)
- "keywords": 5 to 10 short technical search keywords (1-3 words each) that describe the invention.
  Use words a patent examiner would search for. No legal words like "claim", "method", "wherein".
- "claims": one entry for EVERY claim number above, with
    "index": the claim number,
    "claim_type": one of
        "asserted_claim"    - the single broadest independent claim (usually claim 1). Exactly one.
        "independent_claim" - any other claim that does not depend on another claim
        "core_claim"        - at most 3 dependent claims that add the most important technical feature
        "pivotal_claim"     - at most 3 dependent claims a competitor's product is most likely to use
        "other"             - every remaining claim
    "market_language_claim": the claim rewritten as one or two plain sentences describing a product
        that would use it (no "wherein", no "said", no claim references). Empty string for "other".
Return only the JSON object.
""".strip()

PRODUCT_INFRINGEMENT_ANALYZER = """
I am providing you with 2 sets of claims :
Reference Claims: numbered patent claims (see indices below). Language flag for this set: <ref_claim_flag_replacement>
Infringing Claims: <candidate_kind_replacement>
Analyze the claims and determine if the infringing claims are similar to the reference claims.
Return the analysis in the following format:
{
  "items": [
    {
      "claim": "<string: The infringing claim text that is similar, copied exactly>",
      "similarity_score": "<number: Similarity score between 0 and 1>",
      "source": "<string: Source of the infringing claims>",
      "url_to_claim": "<string: URL to the claim>",
      "justification": "<string: Which elements of the reference claim are present or missing>",
      "ref_claim_index": "<integer: Exact index of the matched reference claim from the tagged list below>",
      "ref_claim_flag": "<string: Must be exactly '<ref_claim_flag_replacement>'>"
    }
  ]
}
Rules:
- similarity_score is your judgement between 0 and 1 of how many elements of the reference claim the
  infringing claim also contains (1 = every element present, 0 = unrelated).
- Only include pairs with similarity_score of at least 0.3. Return {"items": []} if nothing is similar.
- ref_claim_index MUST be one of the integer indices shown on the reference claims (e.g. if a line is tagged [index=3], use 3).
- ref_claim_flag MUST be exactly "<ref_claim_flag_replacement>" for every item.
- claim is the infringing claim text (not the reference claim).
- source must be exactly "<source_replacement>" and url_to_claim exactly "<url_replacement>".
- Do not include any other text or comments.

Reference Claims (flag=<ref_claim_flag_replacement>):
<reference_claims_replacement>

Infringing Claims :
<infringing_claims_replacement>
""".strip()

PRODUCT_FEATURE_EXTRACTOR = """
Below is the text of a web page found while searching for products similar to a patent.

Patent title: <title_replacement>
Page URL: <url_replacement>

Return JSON with:
- "product_name": the name of the product sold on this page
- "is_single_product_page": true only if the page describes ONE specific product that can be bought.
  false for search results, category or listing pages, error or login pages, news or blog posts.
- "features": up to 15 technical features of the product, each one short sentence taken from the page
  (what the product has or does). Do not invent features that are not on the page.
Return only the JSON object.

Page text:
<page_text_replacement>
""".strip()

GROUNDED_PRODUCT_SEARCH = """
Search the web for commercial products that are sold today and may use the technology below.
Find product pages of specific products (not category pages, not marketplaces like Amazon or eBay,
not news articles), from manufacturers or official stores.
<owners_replacement>
Technology (from patent "<title_replacement>"):
<features_replacement>

Search keywords: <keywords_replacement>

Return at most <max_replacement> products as JSON, and nothing else:
{"products": [{"product_name": "...", "product_url": "https://...", "seller": "..."}]}
""".strip()
