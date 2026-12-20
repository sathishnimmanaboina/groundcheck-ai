"""Conservative, deterministic claim-level grounding checker (Python 3.10+)."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

MAX_CHARS = 50_000
MAX_PARTS = 200

# Preserve numbers, signs, units, negation and word order.
TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[$€£₹%<>≤≥=+\-/]", re.UNICODE)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
STOP = {"a", "an", "the", "is", "are", "was", "were", "be", "to", "of",
        "in", "on", "for", "with", "and", "or", "it", "this", "that", "by"}
# Only split conjunctions with a clearly independent subject and predicate.
CLAUSE_BREAK = re.compile(
    r",?\s+(?:and|but)\s+(?=(?:customers?|users?|members?|refunds?|"
    r"orders?|returns?|products?|agents?|support|delivery|shipping|"
    r"the\s+[\w-]+)\s+(?:can|may|must|will|is|are|do|does|"
    r"receive|receives|have|has|cost|costs|take|takes|include|includes)\b)",
    re.IGNORECASE,
)
BOUNDS = {"within", "before", "after", "up", "least", "most", "minimum",
          "maximum", "over", "under", "less", "more", "between", "from",
          "about", "approximately", "estimated", "around", "<", ">", "≤", "≥"}


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: str
    evidence: str | None
    reason: str
    evidence_index: int | None  # 1-based reference passage number
    match_score: float  # lexical relevance, NOT probability of correctness


def split_claims(text: str) -> list[str]:
    """Sentence, bullet, line and limited independent-clause splitting."""
    lines = re.split(r"(?<=[.!?])\s+|[;\n]+", text.strip())
    claims = []
    for line in lines:
        line = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", line).strip()
        # Keep conditions/alternatives together; semicolon and newline splitting
        # are still heuristic (see README).
        parts = ([line] if re.search(r"\b(?:if|unless|provided|except|or|when|only)\b", line, re.I)
                 else CLAUSE_BREAK.split(line))
        for part in parts:
            part = part.strip().rstrip(".!?").strip()
            if part and TOKEN_RE.search(part):
                claims.append(part)
    return claims


def split_reference(text: str) -> list[str]:
    """Retain whole reference sentences, including conditions and conjunctions."""
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
            if p.strip() and TOKEN_RE.search(p)]


def normalize(text: str) -> tuple[str, ...]:
    text = text.casefold().replace("’", "'")
    text = re.sub(r"\bcan't\b|\bcannot\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\b(\w+)n't\b", r"\1 not", text)
    # Treat only explicit permission constructions as equivalent.
    text = re.sub(r"\b(?:is|are)\s+(?:allowed|permitted)\s+to\b", "can", text)
    # Preserve commas within numeric thousands groups; don't merge lists.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return tuple(TOKEN_RE.findall(text))


def relatedness(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """A transparent ranking heuristic; never used alone to label support."""
    a_content = Counter(x for x in a if x not in STOP)
    b_content = Counter(x for x in b if x not in STOP)
    shared = sum((a_content & b_content).values())
    if not shared:
        return 0.0
    f1 = 2 * shared / (sum(a_content.values()) + sum(b_content.values()))
    order = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return 0.7 * f1 + 0.3 * order


def contradiction(a: tuple[str, ...], b: tuple[str, ...]) -> str | None:
    """Only exact contextual matches with a narrow conflict are flagged."""
    # A modal/verb negation is strong only when everything else is unchanged.
    for x, y in ((a, b), (b, a)):
        if x.count("not") == 1 and "not" not in y:
            i = x.index("not")
            if i and x[i - 1] in {"can", "must", "will", "is", "are", "do", "does"}:
                if x[:i] + x[i + 1:] == y:
                    return "Same statement with opposite explicit negation."
    nums_a = [i for i, t in enumerate(a) if NUMBER_RE.fullmatch(t)]
    nums_b = [i for i, t in enumerate(b) if NUMBER_RE.fullmatch(t)]
    # A single differing numeral, same surrounding words/units, no bounds.
    # A deadline or range mismatch is unsupported, not necessarily contradictory.
    if (len(nums_a) == len(nums_b) == 1 and len(a) == len(b)
            and nums_a == nums_b and not (set(a + b) & BOUNDS)):
        i = nums_a[0]
        if a[:i] == b[:i] and a[i + 1:] == b[i + 1:] and a[i] != b[i]:
            # Compare numeric values rather than strings (5 vs 5.0).
            from decimal import Decimal
            if Decimal(a[i]) != Decimal(b[i]):
                return "The same fact has a different explicit numeric value."
    return None


def evaluate_one(claim: str, passages: list[str]) -> ClaimResult:
    tokens = normalize(claim)
    candidates = []
    for i, p in enumerate(passages, 1):
        candidates.append((i, p, normalize(p)))
        # An independently stated clause can be enough, but do not extract
        # pieces from explicitly conditional or alternative statements.
        if not re.search(r"\b(?:if|unless|provided|except|or|when|only)\b", p, re.I):
            parts = CLAUSE_BREAK.split(p)
            if len(parts) > 1:
                candidates.extend((i, p, normalize(part)) for part in parts)
    # Do not allow overlap to override a contradictory source.
    exact = [(i, p) for i, p, t in candidates if tokens == t]
    conflicts = [(i, p, reason) for i, p, t in candidates
                 if (reason := contradiction(tokens, t))]
    if exact and conflicts:
        i, p, _ = conflicts[0]
        return ClaimResult(claim, "unsupported", p,
                           "Reference passages disagree; review manually.", i,
                           round(relatedness(tokens, normalize(p)), 3))
    if exact:
        i, p = exact[0]
        return ClaimResult(claim, "supported", p,
                           "Matches a reference passage after narrow normalization.", i, 1.0)
    if conflicts:
        i, p, reason = conflicts[0]
        return ClaimResult(claim, "contradicted", p, reason, i,
                           round(relatedness(tokens, normalize(p)), 3))
    ranked = sorted(((relatedness(tokens, t), i, p) for i, p, t in candidates),
                    key=lambda x: (-x[0], x[1]))
    if ranked and ranked[0][0] >= 0.20:
        score, i, p = ranked[0]
        return ClaimResult(claim, "unsupported", p,
                           "Related text found, but it does not establish the full claim.",
                           i, round(score, 3))
    return ClaimResult(claim, "unsupported", None,
                       "No sufficiently related reference passage was found.", None, 0.0)


def check_grounding(reference: str, answer: str,
                    required_facts: list[str] | None = None) -> dict:
    """Return a JSON-serializable report. Unsupported means not established."""
    if not reference.strip() or not answer.strip():
        raise ValueError("Both the reference and answer must contain text.")
    if len(reference) > MAX_CHARS or len(answer) > MAX_CHARS:
        raise ValueError(f"Each input must be at most {MAX_CHARS:,} characters.")
    passages, claims = split_reference(reference), split_claims(answer)
    if not passages or not claims:
        raise ValueError("No evaluable statements found in the reference or answer.")
    if len(passages) > MAX_PARTS or len(claims) > MAX_PARTS:
        raise ValueError(f"Use at most {MAX_PARTS} passages and claims.")
    # Cap individual statements because SequenceMatcher can be expensive.
    if any(len(p) > 2_000 for p in passages + claims):
        raise ValueError("A statement exceeds 2,000 characters; use shorter sentences.")
    if required_facts and (len(required_facts) > 50 or
                           any(len(f) > 2_000 for f in required_facts)):
        raise ValueError("Provide up to 50 required facts of 2,000 characters each.")

    results = [evaluate_one(claim, passages) for claim in claims]
    counts = {v: sum(r.verdict == v for r in results)
              for v in ("supported", "unsupported", "contradicted")}
    coverage = []
    for fact in required_facts or []:
        if not fact.strip():
            continue
        ref_result = evaluate_one(fact, passages)
        if ref_result.verdict != "supported":
            status = "unverified_reference"
        elif evaluate_one(fact, split_reference(answer)).verdict == "supported":
            status = "covered"
        else:
            status = "missing_or_unverified"
        coverage.append({"fact": fact.strip(), "status": status,
                         "reference_evidence": ref_result.evidence})
    return {
        "total_claims": len(results),
        "counts": counts,
        "grounding_score": round(100 * counts["supported"] / len(results), 1),
        "claims": [asdict(r) for r in results],
        "required_facts": coverage,
    }


def load_examples() -> list[dict]:
    directory = Path(__file__).parent / "examples"
    demo = json.loads((directory / "demo_cases.json").read_text(encoding="utf-8"))
    own = json.loads((directory / "my_cases.json").read_text(encoding="utf-8"))
    return demo + own


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", choices=[case["id"] for case in load_examples()])
    group.add_argument("--reference", type=Path, help="UTF-8 reference text file")
    parser.add_argument("--answer", type=Path, help="UTF-8 answer text file")
    parser.add_argument("--required-facts", type=Path, help="Optional one fact per line")
    args = parser.parse_args()
    try:
        if args.demo:
            case = next(c for c in load_examples() if c["id"] == args.demo)
            report = check_grounding(case["reference"], case["answer"], case.get("required_facts"))
        else:
            if args.answer is None:
                parser.error("--reference requires --answer")
            facts = (args.required_facts.read_text(encoding="utf-8-sig").splitlines()
                     if args.required_facts else None)
            report = check_grounding(args.reference.read_text(encoding="utf-8-sig"),
                                     args.answer.read_text(encoding="utf-8-sig"), facts)
        print(json.dumps(report, indent=2, ensure_ascii=True))
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
