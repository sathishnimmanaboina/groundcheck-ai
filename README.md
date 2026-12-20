# GroundCheck AI

A small deterministic checker for the **Grounded or not** take-home. Given a reference document and an AI-generated answer, it extracts claims, identifies closest source passages and returns claim-level verdicts with reasons.

The core is standard-library Python: no API keys, paid models, network calls, embedding downloads or databases. The optional Streamlit interface shares exactly the same evaluation function as the CLI.

## Quick start

Python 3.12 recommended (core works on Python 3.10+).

From this folder:

```bash
python checker.py --demo mixed
```

No packages are needed for this command. The mixed example should return 3 claims: 1 supported, 1 contradicted, 1 unsupported, a 33.3% score and a missing/unverified required fact.

Run with your own UTF-8 text files:

```bash
python checker.py --reference examples/reference.txt --answer examples/answer.txt --required-facts examples/required_facts.txt
```

Or import the reusable function:

```python
from checker import check_grounding

report = check_grounding(
    "The service fee is $10.",
    "The service fee is $20.",
)
print(report["claims"][0]["verdict"])  # contradicted
```

## Web interface (optional)

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Load an example, evaluate it, or enter your own text, and download the JSON report. Required facts are optional.

## Tests

Core tests, with no extra dependency:

```bash
python -m unittest discover -s tests -v
```

With the web and pytest dependencies, this also exercises Streamlit interactions:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

### Included demonstration cases

| ID | Expected verdicts |
| --- | --- |
| supported | supported, supported |
| unsupported | unsupported, unsupported |
| mixed | supported, contradicted, unsupported |
| negation | contradicted |
| off_topic | unsupported |

These are illustrative scaffold cases. The assessment asks for **three examples personally authored by the candidate**. Add them to `examples/my_cases.json`, including one wholly supported, one wholly non-supported, and one mixed case. The same tests and interface pick them up automatically. The own-cases test is skipped when that file is empty; do not leave it empty for submission.

Each case has an ID, reference, answer, and expected verdict list; optionally add required_facts. IDs must be unique. Set expected verdicts before running the checker, then investigate mismatches rather than simply changing expected labels to match the output.

## How it works

1. Split answer into sentences, bullet points, lines, and selected independently phrased clauses.
2. Split the reference into passages. Consider full passages plus selected independent clauses (not explicitly conditional or alternative statements), retaining original passage text.
3. Normalize case, punctuation and a narrow set of permission/negation constructions. Preserve word order, numbers, signs, units and qualifiers.
4. Classify an exact normalized match as supported unless another reference passage conflicts with it.
5. Detect narrow contradictions: an otherwise identical statement with explicit opposite negation, or one differing exact numeric value with identical surrounding context and units. Bound/range mismatches and unit changes stay unsupported rather than automatically being called contradictions.
6. Rank remaining passages using token-overlap F1 (70%) and sequence similarity (30%). A score above a small threshold provides a potentially relevant passage, **not** support. With no established match, return unsupported.
7. Return a structured report with the claim, verdict, evidence, explanation, reference passage index, and lexical match score. The grounding score is the supported-claim fraction multiplied by 100.

Required facts must be explicitly supplied. A fact is marked covered only when the same narrow checker establishes it from reference and answer; otherwise it is missing/unverified or unverified in reference.

### Why this approach?

It is cheap (no API costs), deterministic, easy to debug and fast on small policy documents. It favors precision over recall: a relevant passage is not proof of entailment. A high match score must never be interpreted as probability or confidence.

### Where this checker gets it wrong

- **False negatives:** paraphrases using different vocabulary, synonyms, coreference, cross-sentence inference, equivalent time-unit conversions and complex conjunctions may be unsupported even when implied.
- **False positives:** surface normalization may lose meaning carried by punctuation; separate sentences, footnotes, or headings might qualify an otherwise matching statement. Limited clause splitting can separate dependent context. Numeric/negation rules are not formal logic and can overstate a conflict.
- Multiple reference passages may disagree without matching the narrow conflict rules.
- Required facts cannot be inferred automatically without a question or explicit checklist. The tool does not determine completeness, factual truth outside the source, or whether a claim is relevant to a user's unstated question.
- English short-text heuristics only; not a production policy decision system. Lexical similarity is not semantic entailment. Duplicate/repeated claims can affect the aggregate score.

With more time, add a small locally runnable natural-language inference (NLI) model after evidence retrieval, evaluate it on a human-annotated set of diverse claims, and measure false-support and false-rejection rates before changing thresholds. Add stronger clause segmentation and evidence spanning multiple passages.

## File structure

```text
groundcheck-ai/
  checker.py              Core + CLI
  app.py                  Streamlit UI
  examples/
    demo_cases.json       Scaffold demonstration cases
    my_cases.json         Candidate-authored cases (fill before submitting)
    reference.txt         CLI example reference
    answer.txt            CLI example answer
    required_facts.txt    CLI example completeness checklist
  tests/
    test_checker.py       Core regression and example tests
    test_app.py           Optional Streamlit smoke tests
  .streamlit/config.toml   App theme
  requirements.txt         Web UI dependency
  requirements-dev.txt     Optional dev/test dependencies
  .gitignore
  README.md
```

## Privacy

No credentials required. The checker does not call a remote model, persist submitted text, or write to a database. Do not paste secrets or employer materials into this public repository or a public demo.
