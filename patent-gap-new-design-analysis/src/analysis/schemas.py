"""JSON shapes the LLMs must return (sent as a JSON schema to Ollama `format=` or Gemini).

ProductSimilarityClaim / ProductSimilarityClaimList are the Backend shapes
(structures/live_search_results.py), kept field-for-field so stored infringements look the same.
"""
from __future__ import annotations

import difflib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator


# -- claim isolation at fetch (Backend structures/live_search_results.py SingleClaim, IsolatedClaims) --------
ALLOWED_CLAIM_TYPES = ("asserted_claim", "independent_claim", "core_claim", "pivotal_claim")
_CLAIM_TYPE_ALIASES = {"asserted": "asserted_claim", "independent": "independent_claim",
                       "core": "core_claim", "pivotal": "pivotal_claim"}


class IsolatedClaim(BaseModel):
    """One claim of a batch. The documented claim text is not asked for: the code keeps the exact patent text."""
    claim_number: int
    market_language_claim: str
    claim_type: str
    features: list[str] = Field(default_factory=list)

    @field_validator("claim_type", mode="before")
    @classmethod
    def normalize_claim_type(cls, value):          # Backend SingleClaim.normalize_claim_type
        if value is None:
            return value
        normalized = str(value).strip().lower().replace(" ", "_").replace("-", "_")
        return _CLAIM_TYPE_ALIASES.get(normalized, normalized)

    @field_validator("features", mode="before")
    @classmethod
    def normalize_features(cls, value):            # Backend SingleClaim.normalize_features
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        return [str(f).strip() for f in value if isinstance(f, str) and str(f).strip()]

    def verify_single_claim(self) -> tuple[bool, str]:
        """Backend SingleClaim.verify_single_claim (the documented claim is checked by the code instead)."""
        if not "".join(str(self.market_language_claim or "").split()):
            return False, "Market language claim is empty"
        if str(self.claim_type).strip().lower() not in ALLOWED_CLAIM_TYPES:
            return False, "Invalid claim type"
        if not isinstance(self.features, list):
            return False, "Features must be a list"
        if not self.features:
            return False, "At least one feature is required"
        return True, ""


class IsolatedClaimBatch(BaseModel):
    claims: list[IsolatedClaim]

    def verify_isolated_claims(self, expected_numbers: list[int]) -> tuple[bool, str]:
        """Backend IsolatedClaims.verify_isolated_claims, plus: exactly the claims of this batch, once each."""
        numbers = [c.claim_number for c in self.claims]
        missing = [n for n in expected_numbers if n not in numbers]
        extra = sorted({n for n in numbers if n not in expected_numbers})
        repeated = sorted({n for n in numbers if numbers.count(n) > 1})
        if missing or extra or repeated:
            parts = ([f"missing claims {missing}"] if missing else []) + \
                    ([f"claims not in this batch {extra}"] if extra else []) + \
                    ([f"claims returned more than once {repeated}"] if repeated else [])
            return False, f"Return exactly claims {expected_numbers}: " + "; ".join(parts)
        for claim in self.claims:
            ok, error = claim.verify_single_claim()
            if not ok:
                return False, f"For claim {claim.claim_number}: {error}"
        return True, ""


class ClaimText(BaseModel):
    """Market language and features of ONE claim (its type was chosen in step 1)."""
    model_config = ConfigDict(extra="forbid")
    market_language_claim: str = Field(min_length=1)
    features: list[str] = Field(min_length=1)

    @field_validator("features", mode="before")
    @classmethod
    def normalize_features(cls, value):
        return IsolatedClaim.normalize_features(value)


_STOPWORDS = frozenset("""a an the and or of to in on at by for with from into onto said wherein whereby which
that this these those is are be being been its it their thereof therein such as least one more plurality each
means comprising comprises including includes having has further adapted configured""".split())


def _tokens(text: str) -> list[str]:
    """Content words, lightly stemmed ("ribs" -> "rib"), for comparing a feature with its claim."""
    words = []
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if len(w) > 2 and w not in _STOPWORDS:
            words.append(w[:-1] if w.endswith("s") and len(w) > 3 else w)
    return words


def _words(text: str) -> set[str]:
    return set(_tokens(text))


def _claim_vocabulary(claim: str) -> set[str]:
    """The claim's words, plus every two neighbouring pieces joined: scanned patents split words
    ("ra ial position" for "radial position", "comprisin g"), and the joined form still matches."""
    pieces = [w for w in re.findall(r"[a-z]+", (claim or "").lower())]
    vocab = _words(claim)
    vocab.update(a + b for a, b in zip(pieces, pieces[1:]))
    return vocab


def _in_claim(word: str, vocab: set[str], cache: dict) -> bool:
    """Exact, or close enough for scanning errors ("radial" ~ "raial", "comprising" ~ "comprlsing")."""
    if word in vocab:
        return True
    if word not in cache:
        cache[word] = bool(difflib.get_close_matches(word, vocab, n=1, cutoff=0.8))
    return cache[word]


MIN_FEATURE_IN_CLAIM = 0.5     # share of a feature's words that must come from its claim ("do not invent")
MIN_CLAIM_COVERAGE = 0.3       # share of the claim's words its features must cover (every element listed)


class _ClaimBatchAnswer(BaseModel):
    """Base of a step-2 answer: {"claim_5": {...}, "claim_6": {...}, ...}."""
    model_config = ConfigDict(extra="forbid")

    def texts(self) -> dict[int, ClaimText]:
        return {int(name.split("_", 1)[1]): getattr(self, name) for name in type(self).model_fields}

    def verify(self, claim_texts: dict[int, str] | None = None, strict: bool = True) -> tuple[bool, str]:
        """Backend SingleClaim.verify_single_claim: market language and at least one feature per claim.
        With the claim texts and strict=True, Backend's feature rules are checked as well: features are
        derived only from the claim (no invented features) and together they list the claim's elements,
        not just a few words. strict=False keeps only the first two checks."""
        for number, claim in self.texts().items():
            if not "".join(claim.market_language_claim.split()):
                return False, f"For claim {number}: Market language claim is empty"
            if not claim.features:
                return False, f"For claim {number}: At least one feature is required"
            text = (claim_texts or {}).get(number, "") if strict else ""
            source = _words(text)
            if not source:
                continue
            vocab, cache = _claim_vocabulary(text), {}
            for feature in claim.features:
                words = _words(feature)
                found = [w for w in words if _in_claim(w, vocab, cache)]
                if words and len(found) / len(words) < MIN_FEATURE_IN_CLAIM:
                    return False, (f"For claim {number}: the feature {feature!r} is not taken from the claim; "
                                   "use the claim's own wording for every feature")
            feature_vocab = set().union(*(_claim_vocabulary(f) for f in claim.features))
            covered = {w for w in source if _in_claim(w, feature_vocab, cache={})}
            if len(covered) / len(source) < MIN_CLAIM_COVERAGE:
                return False, (f"For claim {number}: the features list only part of the claim; give one feature "
                               "for EVERY element of the claim, in the claim's own words")
        return True, ""


def claim_batch_schema(numbers: list[int]) -> type[BaseModel]:
    """Step 2 of the claim isolation: one required field per claim of the batch ("claim_5", "claim_6", ...)
    and no other fields. Sent to the model as its output format, so it can only answer for exactly these
    claims: a small model cannot split one claim into several or invent claims that do not exist."""
    fields = {f"claim_{n}": (ClaimText, ...) for n in numbers}
    return create_model("IsolatedClaimBatch", __base__=_ClaimBatchAnswer, **fields)


class _ClaimTypeAnswer(BaseModel):
    """Base of the claim-type answer: {"claim_1": "<type>", "claim_2": "<type>", ...}."""
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def normalize_types(cls, data):
        if isinstance(data, dict):
            return {k: IsolatedClaim.normalize_claim_type(v) if isinstance(v, str) else v for k, v in data.items()}
        return data

    def types(self) -> dict[int, str]:
        return {int(k.split("_", 1)[1]): v for k, v in self.model_dump().items()}


def claim_type_schema(numbers: list[int], dependent: "set[int] | frozenset[int]" = frozenset()) -> type[BaseModel]:
    """Step 1 of the claim isolation: the type of EVERY claim, chosen with the whole patent in view (Backend
    decides the types in one call over the whole patent too).

    One required field per claim ("claim_1", "claim_2", ...), each limited to the four allowed types. The
    JSON schema goes to the model as its output format, so Ollama (and Gemini) can only produce every claim
    exactly once with an allowed type: a small model cannot repeat or leave out a claim."""
    allowed = Literal["asserted_claim", "independent_claim", "core_claim", "pivotal_claim"]
    # A dependent claim cannot be independent: that option is not even offered, so the model cannot pick it
    # (Ollama and Gemini both follow the allowed values of the answer format).
    not_independent = Literal["asserted_claim", "core_claim", "pivotal_claim"]
    fields = {f"claim_{n}": (not_independent if n in dependent else allowed, ...) for n in numbers}
    return create_model("ClaimTypeSelection", __base__=_ClaimTypeAnswer, **fields)


def verify_claim_types(types: dict[int, str], dependent: set[int]) -> tuple[bool, str]:
    """Backend's own definition: an independent_claim "doesn't rely on other claims"."""
    wrong = sorted(n for n, t in types.items() if t == "independent_claim" and n in dependent)
    if wrong:
        return False, (f"Claims {wrong} depend on another claim, so they cannot be independent_claim; "
                       "choose asserted_claim, core_claim or pivotal_claim for them")
    return True, ""


class PatentKeywords(BaseModel):
    keywords: list[str]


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


# -- product analysis: retail search classes (Backend ProductRetailSearchParams) -------------------------
class RetailSearchParam(BaseModel):
    retail_title: str
    retail_keywords: list[str]
    sites_to_search: list[str] = Field(default_factory=list)


class RetailSearchParams(BaseModel):
    params: list[RetailSearchParam]

    def verify(self) -> tuple[bool, str]:
        """Backend's rules for the retail classes (1-5 classes, a title, 2-8 keywords, https base URLs)."""
        if not 1 <= len(self.params) <= 5:
            return False, "Return between 1 and 5 retail search classes in params"
        for n, param in enumerate(self.params, 1):
            param.retail_title = param.retail_title.strip()
            param.retail_keywords = [k.strip() for k in param.retail_keywords if isinstance(k, str) and k.strip()]
            param.sites_to_search = [u.strip() for u in param.sites_to_search
                                     if isinstance(u, str) and u.strip().startswith("https://")][:8]
            if not param.retail_title:
                return False, f"For class {n}: retail_title is required"
            if not 2 <= len(param.retail_keywords) <= 8:
                return False, f"For class {n}: give 2 to 8 retail_keywords"
        return True, ""