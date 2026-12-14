"""Deterministic offline "LLM" so the project runs with no API key.

* Embeddings: a concept-lexicon + hashed bag-of-words vector (L2-normalised), so texts about
  similar themes (e.g. "festive offers") get high cosine similarity.
* Judge: scores the fraction of the post's themes that the agent's profile covers.
* Comments: templated replies built from the themes shared by agent and post.

It is a stand-in for demos/tests, not a quality model.
"""

from __future__ import annotations

import math
import re
import zlib

from llm_types import CandidateProfile, JudgeVerdict, LLMClient

CONCEPTS: dict[str, set[str]] = {
    "food_delivery": {
        "food", "delivery", "deliveries", "deliver", "restaurant", "restaurants", "dining",
        "meal", "meals", "grocery", "groceries", "order", "orders", "ordering", "cuisine",
    },
    "payments": {
        "payment", "payments", "upi", "wallet", "wallets", "checkout", "merchant", "merchants",
        "transaction", "transactions", "pay", "fintech", "qr",
    },
    "banking": {
        "bank", "banking", "credit", "debit", "card", "cards", "loan", "loans", "deposit",
        "deposits", "finance", "financial", "mortgage", "insurance", "investment",
    },
    "vehicle_finance": {"emi", "financing", "loan", "loans", "lease"},
    "offers": {
        "off", "discount", "discounts", "offer", "offers", "sale", "deal", "deals", "cashback",
        "reward", "rewards", "promo", "promotion", "promotions", "coupon", "coupons", "voucher",
    },
    "festive": {
        "diwali", "festive", "festival", "festivals", "season", "seasonal", "navratri",
        "dussehra", "holi", "eid", "christmas", "celebration", "celebrations",
    },
    "mobility": {
        "scooter", "scooters", "motorcycle", "motorcycles", "bike", "bikes", "ev", "evs",
        "electric", "vehicle", "vehicles", "automotive", "auto", "battery", "charging",
        "charger", "mobility", "wheeler", "wheelers", "range", "km", "dealer", "dealers",
        "dealership", "dealerships",
    },
}

LABELS = {
    "food_delivery": "food/last-mile delivery",
    "payments": "digital payments",
    "banking": "banking and cards",
    "vehicle_finance": "vehicle financing / EMI",
    "offers": "consumer offers and promotions",
    "festive": "festive-season campaigns",
    "mobility": "EVs and two-wheeler mobility",
}

SNIPPETS = {
    "payments": "we can make checkout effortless with UPI and stack an instant cashback on top",
    "banking": "our debit and credit cards can add an extra reward for customers",
    "vehicle_finance": "we can pair it with low-EMI financing so buyers can ride home sooner",
    "mobility": "we'd love to explore EV and last-mile mobility support",
    "food_delivery": "we run a similar delivery network and would like to compare notes on partner logistics",
    "offers": "joint promotions like this reliably lift customer response",
    "festive": "festive-season demand is the perfect moment to collaborate",
}
SNIPPET_PRIORITY = ["payments", "banking", "vehicle_finance", "mobility", "food_delivery", "offers", "festive"]

STOPWORDS = {
    "a", "an", "and", "the", "of", "to", "for", "in", "on", "at", "with", "our", "we", "all",
    "is", "are", "be", "by", "or", "as", "it", "its", "new", "your", "from", "this", "that",
}


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())]


_CONCEPT_NAMES = list(CONCEPTS)
_LOOKUP: dict[str, list[str]] = {}
for _concept, _words in CONCEPTS.items():
    for _w in _words:
        _LOOKUP.setdefault(_stem(_w), []).append(_concept)

_HASH_DIMS = 128
_HASH_WEIGHT = 0.25


def _concept_hits(text: str) -> dict[str, int]:
    hits: dict[str, int] = {}
    for token in _tokens(text):
        for concept in _LOOKUP.get(token, ()):
            hits[concept] = hits.get(concept, 0) + 1
    return hits


def themes(text: str) -> set[str]:
    return set(_concept_hits(text))


class MockLLM(LLMClient):
    name = "mock"
    is_mock = True

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * (len(_CONCEPT_NAMES) + _HASH_DIMS)
        hits = _concept_hits(text)
        for i, concept in enumerate(_CONCEPT_NAMES):
            vec[i] = math.sqrt(hits.get(concept, 0))
        for token in _tokens(text):
            if token in STOPWORDS:
                continue
            vec[len(_CONCEPT_NAMES) + zlib.crc32(token.encode()) % _HASH_DIMS] += _HASH_WEIGHT
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def judge_relevance(
        self, post_content: str, author_name: str, candidates: list[CandidateProfile]
    ) -> list[JudgeVerdict]:
        post_themes = themes(post_content)
        verdicts: list[JudgeVerdict] = []
        for cand in candidates:
            agent_themes = themes(f"{cand.domain}. {cand.interest_description}")
            shared = [t for t in _CONCEPT_NAMES if t in post_themes and t in agent_themes]
            missing = [t for t in _CONCEPT_NAMES if t in post_themes and t not in agent_themes]
            coverage = len(shared) / len(post_themes) if post_themes else 0.0
            score = max(1, min(10, int(round(1 + 9 * coverage))))
            shared_txt = ", ".join(LABELS[t] for t in shared)
            missing_txt = ", ".join(LABELS[t] for t in missing)
            if score >= 7:
                reason = f"Strong fit: {cand.name}'s focus on {shared_txt} directly intersects this post."
            elif shared:
                reason = f"Weak fit: only overlaps on {shared_txt}; nothing on {missing_txt}."
            else:
                reason = "No thematic overlap with this post."
            verdicts.append(JudgeVerdict(agent_id=cand.agent_id, score=score, reason=reason))
        return verdicts

    def draft_comment(
        self,
        persona_prompt: str,
        agent_name: str,
        agent_interests: str,
        post_content: str,
        author_name: str,
    ) -> str:
        shared = themes(post_content) & themes(agent_interests)
        picks = [SNIPPETS[c] for c in SNIPPET_PRIORITY if c in shared][:2]
        if not picks:
            return f"Thanks for sharing, {author_name}. {agent_name} will keep an eye on this."
        body = ", and ".join(picks)
        return f"Great update, {author_name}! {agent_name} here: {body}. Open to a joint campaign if you are."
