"""Prompts for the LLM steps (claim isolation at fetch, comparison, products).

PRODUCT_INFRINGEMENT_ANALYZER is ported from Backend llm_brain/static_prompts.py (same placeholders),
with one change: the score is the model's judgement of overlap, not a "cosine similarity"
(an LLM cannot compute cosine similarity; the real embedding score is added later by scorer.py).
"""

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
- "is_single_product_page": true only if the text describes ONE specific product that can be bought.
  A passage of a catalogue or datasheet that describes one product (a model or part number) counts as true;
  if the passage lists several products, describe the one that best fits the patent.
  false for search results, category or listing pages, error or login pages, news or blog posts.
  
- "features": up to 15 technical features of THIS product, each one a short sentence copied from the page
  (its parts, materials, shape, dimensions, how it works). Only what the product itself has or does.
  Do NOT list problems, symptoms, warnings, advantages over other products, or marketing claims.
  Do not invent features that are not on the page.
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


# ---------------------------------------------------------------------------
# Claim isolation at fetch (Backend llm_brain/static_prompts.py CLAIM_ISOLATOR, isolate_claims)
# ---------------------------------------------------------------------------
# Backend sent the whole patent to Gemini and got every claim back with its type, market language and
# features. Here the claims are split by code first (claims.split_claims keeps the legal text exact), and the
# LLM receives them in small batches; everything the LLM decides follows Backend's prompt and definitions.
_CLAIM_TYPE_DEFINITIONS = """Allowed values for claim_type:
- "asserted_claim" : This specific claim is often selected for a lawsuit because a competitor's product actively infringes them.
- "independent_claim" : This claim is broad, standalone claim that doesn't rely on other claims, making it the primary target for litigation.
- "core_claim" : This claim captures the actual commercial value of the product.
- "pivotal_claim" : This claim best survives "prior art" challenges while still catching the infringer."""

# Step 1 of Backend's CLAIM_ISOLATOR: the claim types, decided over the whole patent in one call (like Backend,
# where the model sees every claim at once). Only numbers and types come back, so the answer stays short.
CLAIM_TYPE_SELECTOR = """
I am providing all the claims of a patent below. Choose the claim_type of EVERY claim.
Compare the claims with each other before choosing: the type says which role the claim plays in this patent.

Patent title: <title_replacement>
Abstract: <abstract_replacement>

Claims (each with its claim number; a claim that refers to another claim is marked "depends on claim N"):
<claims_replacement>

Return JSON in this shape: one key per claim ("claim_" + its number), each with one of the allowed values below:
<shape_replacement>

Rules:
- Do not include any other text or comments.
- Every claim exactly once, with exactly one claim_type.
- A claim marked "depends on claim N" relies on another claim, so it is never "independent_claim".
- Whether a claim depends on another claim is only context: a claim that stands alone can be "asserted_claim", "independent_claim", "core_claim" or "pivotal_claim".
- Use the type that fits each claim best; a patent normally has claims of several types.

""".strip() + "\n\n" + _CLAIM_TYPE_DEFINITIONS

# Step 2 of Backend's CLAIM_ISOLATOR: market language and features, a few claims at a time. The claim types were
# chosen in step 1 and are shown next to each claim; the model copies them.
CLAIM_ISOLATOR = """
I am providing claims of a patent below. Translate each claim to market language using relevant wordings.
For each claim, also split the documented claim into its constituent technical/legal features (limitations / elements).

Patent title: <title_replacement>
Abstract: <abstract_replacement>

All claims of this patent (for context; the start of each claim):
<overview_replacement>

Claims to process now (each with its claim number, "depends on claim N" if it refers to another claim, and its claim type, already chosen):
<batch_replacement>

Return JSON in this shape: one key per claim to process now ("claim_" + its number), and no other keys:
<shape_replacement>

Rules:
- Do not include any other text or comments.
- All claims must be translated to english language. Original language refers to terminology used and not the language itself.
- Every claim must include a non-empty features list derived only from that claim's documented claim.
- Do not invent features that are not in the claim.
- One feature for every element (limitation) of the claim, in the claim's own wording.
- Do not merge unrelated elements into one feature.
- Keep each feature concise (typically under 200 characters).
- Do not copy or rewrite the documented claim text into any other field.
""".strip()

# Backend PATENT_METADATA_EXTRACTOR, field `keywords` (the rest of that prompt is read by rules here).
KEYWORD_EXTRACTOR = """
You are an expert patent data extractor.
From the patent below, extract `keywords`: a list of important technical keywords and phrases that describe the invention.

Patent title: <title_replacement>
Abstract: <abstract_replacement>

Independent claims:
<claims_replacement>

Return JSON in this shape:
{"keywords": ["<string: technical keyword or phrase>", "..."]}

Rules:
- 5 to 10 keywords or short phrases (1 to 4 words each), in english.
- Technical terms that describe the invention; no legal words (claim, wherein, comprising, said, plurality).
- Do not include any other text or comments.
""".strip()


# ---------------------------------------------------------------------------
# Product analysis: retail search classes (Backend GENERATE_RETAIL_SEARCH_PARAMS, before the product buckets)
# ---------------------------------------------------------------------------
RETAIL_SEARCH_PARAMS = """
You translate patent/product-claim language into retail product search classes.

Patent / product title:
<product_name_replacement>

User-specified keywords (may be legal/technical; rewrite into retail language when needed):
<keywords_replacement>

Reference claims (use these to understand what commercial products to look for):
<reference_claims_replacement>

Companies to focus on (prefer manufacturer/vendor sites for these when known):
<companies_replacement>

Return JSON in this shape:
{"params": [{"retail_title": "<string>", "retail_keywords": ["<string>", "..."], "sites_to_search": ["https://..."]}]}

Rules:
- Return between 1 and 5 distinct retail search classes in "params".
- Each class is one commercial product type that might read on the claims (not claim restatements).
- retail_title: short storefront-style product name (max ~8 words). No patent jargon, claim numbers, or legalese.
- retail_keywords: 2 to 8 short retail search phrases shoppers or catalogs would type (each phrase max 6 words). Prefer concrete product nouns over abstract claim language.
- sites_to_search: 1 to 8 absolute base URLs (https://...) of sites likely to sell that product.
  Prefer manufacturer, brand, and specialty-vendor company homepages (or product-section roots) for companies that sell this kind of product.
  Do not invent deep product paths, SKUs, or example.com URLs. Homepage or category-root URLs only.
- Prefer distinct classes when claims cover multiple product types; do not duplicate near-identical titles/keywords.
- Do not include books, posters, wall art, or unrelated accessories unless the claims are clearly about those.
- Do not include any other text or comments.
""".strip()
