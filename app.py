"""Optional Streamlit interface. The evaluation logic lives in checker.py."""
import json

import streamlit as st

from checker import MAX_CHARS, check_grounding, load_examples

st.set_page_config(page_title="GroundCheck AI", page_icon="🔎", layout="wide")

cases = {case["id"]: case for case in load_examples()}


def load_case(case_id: str) -> None:
    case = cases[case_id]
    st.session_state.reference = case["reference"]
    st.session_state.answer = case["answer"]
    st.session_state.required = "\n".join(case.get("required_facts", []))
    st.session_state.pop("report", None)


if "reference" not in st.session_state:
    load_case("mixed")

with st.sidebar:
    st.header("Example cases")
    case_id = st.selectbox("Choose a scenario", list(cases),
                           format_func=lambda value: value.replace("_", " ").title())
    if st.button("Load example", use_container_width=True):
        load_case(case_id)
    st.divider()
    st.subheader("Verdicts")
    st.success("Supported: statement matches reference")
    st.warning("Unsupported: not established by reference")
    st.error("Contradicted: clear contextual conflict")
    st.caption("Deterministic heuristic. No external model or API calls.")

st.title("GroundCheck AI")
st.write("Check which claims in an AI answer are grounded in a reference document.")

left, right = st.columns(2)
with left:
    st.text_area("Reference document", key="reference", height=230,
                 max_chars=MAX_CHARS, placeholder="Paste your source text here.")
with right:
    st.text_area("AI-generated answer", key="answer", height=230,
                 max_chars=MAX_CHARS, placeholder="Paste the answer to check.")
with st.expander("Optional: required facts"):
    st.text_area("One required fact per line", key="required", height=100,
                 placeholder="Add facts that must appear in the answer.")
    st.caption("Only explicitly listed facts are checked. Facts not established by the reference are flagged separately.")

inputs = (st.session_state.reference, st.session_state.answer, st.session_state.required)
if st.button("Evaluate answer", type="primary"):
    try:
        st.session_state.report = check_grounding(inputs[0], inputs[1], inputs[2].splitlines())
        st.session_state.report_inputs = inputs
    except ValueError as err:
        st.session_state.pop("report", None)
        st.error(str(err))

if "report" in st.session_state:
    if st.session_state.get("report_inputs") != inputs:
        st.info("Inputs have changed. Evaluate the answer again to refresh results.")
    else:
        report = st.session_state.report
        st.divider()
        st.header("Evaluation results")
        stat1, stat2, stat3, stat4 = st.columns(4)
        stat1.metric("Grounding score", f"{report['grounding_score']}%")
        stat2.metric("Supported", report["counts"]["supported"])
        stat3.metric("Unsupported", report["counts"]["unsupported"])
        stat4.metric("Contradicted", report["counts"]["contradicted"])
        st.progress(report["grounding_score"] / 100)
        st.caption(f"{report['total_claims']} claims checked. Score is the share of claims classified as supported, not model confidence.")

        verdict_label = {"supported": "Supported", "unsupported": "Unsupported",
                         "contradicted": "Contradicted"}
        for idx, result in enumerate(report["claims"], 1):
            with st.container(border=True):
                a, b = st.columns([4, 1])
                with a:
                    st.caption(f"Claim {idx}")
                    st.text(result["claim"])
                with b:
                    label = verdict_label[result["verdict"]]
                    if result["verdict"] == "supported":
                        st.success(label)
                    elif result["verdict"] == "contradicted":
                        st.error(label)
                    else:
                        st.warning(label)
                st.write(result["reason"])
                if result["evidence"]:
                    st.caption(f"Reference passage {result['evidence_index']} (closest evidence)")
                    st.text(result["evidence"])
                else:
                    st.caption("No related reference passage.")
        if report["required_facts"]:
            st.subheader("Required fact coverage")
            for item in report["required_facts"]:
                st.text(item["fact"])
                status = item["status"]
                if status == "covered":
                    st.success("Covered")
                elif status == "unverified_reference":
                    st.warning("Fact cannot be established from the reference.")
                else:
                    st.warning("Missing or not established in the answer.")
        st.download_button("Download JSON report", json.dumps(report, indent=2),
                           file_name="groundcheck-report.json", mime="application/json")

st.divider()
st.caption("Best for short English policy statements. Paraphrases, cross-sentence reasoning and complex conditions may require human review. Avoid entering sensitive documents in a public demo.")
