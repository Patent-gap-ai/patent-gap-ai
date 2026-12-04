"""JSON shapes the LLMs must return (sent as a JSON schema to Ollama `format=` or Gemini).

ProductSimilarityClaim / ProductSimilarityClaimList are the Backend shapes
(structures/live_search_results.py), kept field-for-field so stored infringements look the same.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# -- reference patent labelling (prepare_case_for_analysis) -------------------
class ClaimLabel(BaseModel):
    index: int = Field(description="The claim number, exactly as numbered in the input")
    claim_type: Literal["asserted_claim", "independent_claim", "core_claim", "pivotal_claim", "other"]
    market_language_claim: str = Field(
        description="The claim rewritten in plain product language, as a seller would describe the product")


class ReferenceCaseLabels(BaseModel):
    title: str
    keywords: list[str] = Field(description="5 to 10 short technical search keywords")
    claims: list[ClaimLabel]


# -- claim comparison (patents and products) ----------------------------------
class ProductSimilarityClaim(BaseModel):
    claim: str
    similarity_score: float
    source: str
    url_to_claim: str
    justification: str
    ref_claim_index: int
    ref_claim_flag: str

    def validate_product_similarity_claim(self):
        if not str(self.claim or "").strip():
            return False, "Claim is required"
        if self.similarity_score is None or not 0 <= float(self.similarity_score) <= 1:
            return False, "Similarity score must be a number between 0 and 1"
        if not str(self.justification or "").strip():
            return False, "Justification is required"
        flag = str(self.ref_claim_flag or "").strip().lower()
        if flag not in ("market", "original"):
            return False, "Reference claim flag must be 'market' or 'original'"
        self.ref_claim_flag = flag
        return True, ""


class ProductSimilarityClaimList(BaseModel):
    """Wrapper so the model receives an object schema (required by Gemini), not an array."""
    items: list[ProductSimilarityClaim]

    def validate_product_similarity_claim_list(self):
        for index, item in enumerate(self.items or []):
            ok, error = item.validate_product_similarity_claim()
            if not ok:
                return False, f"For claim item {index + 1}: {error}"
        return True, ""


# -- products -----------------------------------------------------------------
class ProductFeatures(BaseModel):
    product_name: str
    is_single_product_page: bool = Field(
        description="false for search results, category/listing pages, error pages or blog posts")
    features: list[str] = Field(description="Technical features of the product stated on the page")


class ProductHit(BaseModel):
    product_name: str
    product_url: str
    seller: str


class ProductHitList(BaseModel):
    products: list[ProductHit]
