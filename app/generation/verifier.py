"""Confidence-gated abstention and post-generation claim & citation verification."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

ABSTENTION_RESPONSE = "I don't know based on the provided context."

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "not",
        "of",
        "on",
        "or",
        "should",
        "such",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
    }
)

_ABSTENTION_PATTERNS = (
    re.compile(r"\bi\s+don['’]?t\s+know\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:contained|mentioned|stated|found|provided)\s+in\s+(?:the\s+)?(?:provided\s+)?context\b", re.IGNORECASE),
    re.compile(r"\binsufficient\s+(?:context|information|evidence)\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+(?:answer|determine|verify)\b.*\bcontext\b", re.IGNORECASE),
    re.compile(r"\bno\s+relevant\s+context\s+found\b", re.IGNORECASE),
)

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def content_tokens(text: str) -> set[str]:
    """Extract normalized alphanumeric content tokens excluding common stopwords."""
    return {
        tok.casefold()
        for tok in re.findall(r"[A-Za-z0-9]+", text or "")
        if len(tok) > 1 and tok.casefold() not in _STOPWORDS
    }


def is_abstention_text(text: str) -> bool:
    """Return True if an answer explicitly abstains due to insufficient context."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return any(pattern.search(cleaned) for pattern in _ABSTENTION_PATTERNS)


def extract_citations(text: str) -> list[int]:
    """Extract all inline numeric citation IDs like [1], [2], or [1, 3] in appearance order."""
    ids: list[int] = []
    for match in _CITATION_GROUP_RE.finditer(text or ""):
        for part in match.group(1).split(","):
            part = part.strip()
            if part.isdigit():
                ids.append(int(part))
    return ids


def strip_citations(text: str) -> str:
    """Remove inline [n] citation brackets from text for token comparison."""
    return re.sub(r"\s+", " ", _CITATION_GROUP_RE.sub("", text or "")).strip()


def split_claims(answer: str) -> list[str]:
    """Split an answer into atomic sentence/bullet claims."""
    cleaned = (answer or "").strip()
    if not cleaned:
        return []
    claims: list[str] = []
    for raw_line in cleaned.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", raw_line).strip()
        if not line:
            continue
        # Split on sentence boundaries while avoiding splits on decimal numbers or code dots like os.path.
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'\[])", line)
        for sentence in sentences:
            s = sentence.strip()
            if s and len(strip_citations(s)) >= 3:
                claims.append(s)
    return claims


@dataclass(frozen=True)
class AbstentionDecision:
    should_abstain: bool
    reason: str | None = None
    top_score: float = 0.0
    query_overlap: float = 0.0


@dataclass(frozen=True)
class ClaimVerification:
    text: str
    cited_ids: list[int]
    valid_cited_ids: list[int]
    invalid_cited_ids: list[int]
    supported: bool
    support_score: float
    reason: str


@dataclass
class VerificationResult:
    abstained: bool
    abstention_reason: str | None
    claims: list[ClaimVerification] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    faithfulness_score: float = 1.0
    citation_precision: float = 1.0
    citation_recall: float = 1.0
    verified_answer: str = ""
    judge_mode: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "faithfulness_score": round(self.faithfulness_score, 4),
            "citation_precision": round(self.citation_precision, 4),
            "citation_recall": round(self.citation_recall, 4),
            "invalid_citations": self.invalid_citations,
            "unsupported_claims": self.unsupported_claims,
            "claim_count": len(self.claims),
            "supported_claim_count": sum(1 for c in self.claims if c.supported),
            "claims": [asdict(c) for c in self.claims],
            "judge_mode": self.judge_mode,
        }


class AbstentionGate:
    """Confidence gate that abstains before generation when retrieved evidence is too weak."""

    def __init__(
        self,
        *,
        min_score: float = 0.15,
        min_lexical_overlap: float = 0.0,
    ) -> None:
        self.min_score = float(min_score)
        self.min_lexical_overlap = float(min_lexical_overlap)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[tuple[str, dict, float]],
    ) -> AbstentionDecision:
        if not retrieved_chunks:
            return AbstentionDecision(should_abstain=True, reason="no_retrieved_chunks", top_score=0.0, query_overlap=0.0)

        top_score = max(float(score) for _, _, score in retrieved_chunks)
        query_toks = content_tokens(query)
        combined_chunk_toks: set[str] = set()
        for content, _, _ in retrieved_chunks:
            combined_chunk_toks.update(content_tokens(content))

        overlap = len(query_toks & combined_chunk_toks) / len(query_toks) if query_toks else 1.0

        if top_score < self.min_score:
            return AbstentionDecision(
                should_abstain=True,
                reason=f"top_score_below_threshold ({top_score:.3f} < {self.min_score:.3f})",
                top_score=top_score,
                query_overlap=overlap,
            )

        if self.min_lexical_overlap > 0.0 and query_toks and overlap < self.min_lexical_overlap:
            return AbstentionDecision(
                should_abstain=True,
                reason=f"lexical_overlap_below_threshold ({overlap:.3f} < {self.min_lexical_overlap:.3f})",
                top_score=top_score,
                query_overlap=overlap,
            )

        return AbstentionDecision(should_abstain=False, reason=None, top_score=top_score, query_overlap=overlap)


class CitationVerifier:
    """Verifies inline [n] citations and claim-to-chunk grounding after generation."""

    def __init__(
        self,
        *,
        min_claim_support: float = 0.30,
        strip_unsupported: bool = False,
        llm_client: LLMClient | None = None,
        use_llm_judge: bool = False,
    ) -> None:
        self.min_claim_support = float(min_claim_support)
        self.strip_unsupported = bool(strip_unsupported)
        self.llm_client = llm_client
        self.use_llm_judge = bool(use_llm_judge and llm_client is not None)

    @staticmethod
    def _token_support(claim_text: str, source_texts: list[str]) -> float:
        claim_toks = content_tokens(strip_citations(claim_text))
        if not claim_toks:
            return 1.0
        evidence_toks: set[str] = set()
        for src in source_texts:
            evidence_toks.update(content_tokens(src))
        if not evidence_toks:
            return 0.0
        return len(claim_toks & evidence_toks) / len(claim_toks)

    def _llm_judge_claim(self, claim_text: str, source_texts: list[str]) -> tuple[bool, str] | None:
        if not self.use_llm_judge or self.llm_client is None or not source_texts:
            return None
        evidence = "\n\n".join(f"Passage {i}:\n{txt}" for i, txt in enumerate(source_texts, start=1))
        prompt = (
            "Determine whether the claim below is directly supported by the provided passage(s). "
            'Return ONLY valid JSON: {"supported": true/false, "reason": "short reason"}.\n\n'
            f"Passages:\n{evidence}\n\nClaim:\n{strip_citations(claim_text)}"
        )
        try:
            resp = self.llm_client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=128,
                seed=1729,
            )
            raw = resp.content.strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return None
            parsed = json.loads(match.group(0))
            return bool(parsed.get("supported")), str(parsed.get("reason", "llm_judge"))
        except Exception as exc:
            logger.warning("LLM claim verification failed, falling back to heuristic: %s", exc)
            return None

    def verify(
        self,
        answer: str,
        retrieved_chunks: list[tuple[str, dict, float]],
    ) -> VerificationResult:
        if is_abstention_text(answer):
            return VerificationResult(
                abstained=True,
                abstention_reason="model_abstained",
                claims=[],
                invalid_citations=[],
                unsupported_claims=[],
                faithfulness_score=1.0,
                citation_precision=1.0,
                citation_recall=1.0,
                verified_answer=answer.strip() or ABSTENTION_RESPONSE,
                judge_mode="llm" if self.use_llm_judge else "heuristic",
            )

        num_sources = len(retrieved_chunks)
        source_by_id = {i: content for i, (content, _, _) in enumerate(retrieved_chunks, start=1)}
        all_source_texts = [content for content, _, _ in retrieved_chunks]

        claims = split_claims(answer)
        if not claims:
            return VerificationResult(
                abstained=False,
                abstention_reason=None,
                verified_answer=answer,
                judge_mode="llm" if self.use_llm_judge else "heuristic",
            )

        claim_results: list[ClaimVerification] = []
        all_invalid_ids: set[int] = set()
        unsupported_claims: list[str] = []

        total_citations = 0
        grounded_citations = 0
        claims_with_grounded_citation = 0

        for claim in claims:
            cited_ids = extract_citations(claim)
            valid_ids = [cid for cid in cited_ids if 1 <= cid <= num_sources]
            invalid_ids = [cid for cid in cited_ids if cid < 1 or cid > num_sources]
            all_invalid_ids.update(invalid_ids)
            total_citations += len(cited_ids)

            if valid_ids:
                cited_texts = [source_by_id[cid] for cid in valid_ids]
                support_score = self._token_support(claim, cited_texts)
                llm_verdict = self._llm_judge_claim(claim, cited_texts)
                if llm_verdict is not None:
                    supported, reason = llm_verdict
                else:
                    supported = support_score >= self.min_claim_support
                    reason = "grounded_in_cited_source" if supported else "low_overlap_with_cited_source"

                # Count per-citation grounding precision
                any_valid_grounded = False
                for cid in valid_ids:
                    per_src_support = self._token_support(claim, [source_by_id[cid]])
                    if supported or per_src_support >= self.min_claim_support:
                        grounded_citations += 1
                        any_valid_grounded = True
                if any_valid_grounded:
                    claims_with_grounded_citation += 1
            else:
                # No valid citation on this claim; check whether it's supported by any retrieved chunk.
                support_score = self._token_support(claim, all_source_texts)
                llm_verdict = self._llm_judge_claim(claim, all_source_texts)
                if llm_verdict is not None:
                    supported, reason = llm_verdict
                    if supported:
                        reason = "supported_but_uncited"
                else:
                    supported = support_score >= self.min_claim_support
                    reason = "supported_but_uncited" if supported else "unsupported_and_uncited"

            if not supported:
                unsupported_claims.append(claim)

            claim_results.append(
                ClaimVerification(
                    text=claim,
                    cited_ids=cited_ids,
                    valid_cited_ids=valid_ids,
                    invalid_cited_ids=invalid_ids,
                    supported=supported,
                    support_score=round(support_score, 4),
                    reason=reason,
                )
            )

        faithfulness = sum(1 for c in claim_results if c.supported) / len(claim_results)
        citation_precision = (grounded_citations / total_citations) if total_citations > 0 else 0.0
        citation_recall = claims_with_grounded_citation / len(claim_results)

        verified_answer = answer
        abstained = False
        abstention_reason = None

        if self.strip_unsupported:
            kept_claims: list[str] = []
            for cr in claim_results:
                if not cr.supported:
                    continue
                cleaned_claim = cr.text
                for bad_id in cr.invalid_cited_ids:
                    cleaned_claim = re.sub(rf"\[{bad_id}\]", "", cleaned_claim)
                kept_claims.append(re.sub(r"\s+", " ", cleaned_claim).strip())
            if kept_claims:
                verified_answer = " ".join(kept_claims)
            else:
                verified_answer = ABSTENTION_RESPONSE
                abstained = True
                abstention_reason = "all_claims_unsupported"

        return VerificationResult(
            abstained=abstained,
            abstention_reason=abstention_reason,
            claims=claim_results,
            invalid_citations=sorted(all_invalid_ids),
            unsupported_claims=unsupported_claims,
            faithfulness_score=faithfulness,
            citation_precision=citation_precision,
            citation_recall=citation_recall,
            verified_answer=verified_answer,
            judge_mode="llm" if self.use_llm_judge else "heuristic",
        )
