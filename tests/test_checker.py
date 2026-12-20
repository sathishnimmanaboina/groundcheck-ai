import unittest
import json
from pathlib import Path

from checker import check_grounding, load_examples, split_claims


class GroundingTests(unittest.TestCase):
    def verdict(self, reference, answer):
        return check_grounding(reference, answer)["claims"][0]["verdict"]

    def test_demo_cases(self):
        for case in load_examples():
            with self.subTest(case=case["id"]):
                report = check_grounding(case["reference"], case["answer"],
                                         case.get("required_facts"))
                self.assertEqual([c["verdict"] for c in report["claims"]], case["expected"])
                self.assertEqual(sum(report["counts"].values()), report["total_claims"])

    def test_own_cases(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "my_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        if not cases:
            self.skipTest("Add your three personally authored cases before submission.")
        ids = [case["id"] for case in load_examples()]
        self.assertEqual(len(ids), len(set(ids)), "Example IDs must be unique.")
        self.assertGreaterEqual(len(cases), 3)
        expected = [case["expected"] for case in cases]
        self.assertTrue(any(v and all(x == "supported" for x in v) for v in expected))
        self.assertTrue(any(v and all(x != "supported" for x in v) for v in expected))
        self.assertTrue(any("supported" in v and any(x != "supported" for x in v)
                            for v in expected))

    def test_independent_reference_clause(self):
        ref = "Users can register, and customers receive updates."
        self.assertEqual(self.verdict(ref, "Customers receive updates."), "supported")

    def test_conditional_reference_clause(self):
        ref = "Users can register and customers receive updates only if verified."
        self.assertEqual(self.verdict(ref, "Customers receive updates."), "unsupported")

    def test_summary_and_evidence(self):
        case = next(c for c in load_examples() if c["id"] == "mixed")
        report = check_grounding(case["reference"], case["answer"], case["required_facts"])
        self.assertEqual(report["grounding_score"], 33.3)
        self.assertEqual(report["claims"][0]["evidence_index"], 1)
        self.assertEqual(report["claims"][1]["evidence"], "The service fee is $10.")
        self.assertEqual(report["required_facts"][0]["status"], "missing_or_unverified")

    def test_reversed_roles_not_supported(self):
        self.assertEqual(self.verdict("Agents contact customers.", "Customers contact agents."),
                         "unsupported")

    def test_conditions_not_dropped(self):
        self.assertEqual(self.verdict("Customers can return items if unopened.",
                                      "Customers can return items."), "unsupported")

    def test_new_qualifier_not_supported(self):
        self.assertEqual(self.verdict("Refunds are processed in 5 days.",
                                      "Refunds are always processed in 5 days."), "unsupported")

    def test_bound_mismatch_not_called_contradiction(self):
        self.assertEqual(self.verdict("Refunds are processed within 5 days.",
                                      "Refunds are processed within 2 days."), "unsupported")

    def test_different_units_not_called_contradiction(self):
        self.assertEqual(self.verdict("The trial lasts 5 days.", "The trial lasts 5 hours."),
                         "unsupported")

    def test_currency_and_numbers(self):
        self.assertEqual(self.verdict("The fee is $10.", "The fee is $15."), "contradicted")
        self.assertEqual(self.verdict("The fee is $10.", "The fee is €10."), "unsupported")

    def test_independent_claims(self):
        self.assertEqual(split_claims("Users can register, and customers receive updates."),
                         ["Users can register", "customers receive updates"])

    def test_combined_claim_not_partially_supported(self):
        self.assertEqual(self.verdict("Customers can return items.",
                                      "Customers can return items and receive a gift."),
                         "unsupported")

    def test_conflicting_reference(self):
        self.assertEqual(self.verdict("The fee is $10. The fee is $15.", "The fee is $10."),
                         "unsupported")

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            check_grounding("", "A statement.")
        with self.assertRaises(ValueError):
            check_grounding("A statement.", "   ")

    def test_required_fact_not_in_reference(self):
        report = check_grounding("The fee is $10.", "The fee is $10.",
                                 ["The fee is $20.", "The fee is $10."])
        self.assertEqual([x["status"] for x in report["required_facts"]],
                         ["unverified_reference", "covered"])

    def test_off_topic_has_no_evidence(self):
        result = check_grounding("Refunds are processed in 5 days.", "Saturn has rings.")
        self.assertIsNone(result["claims"][0]["evidence"])

    def test_decimal_and_bullets(self):
        report = check_grounding("The fee is $2.50. Support is online.",
                                 "- The fee is $2.50.\n- Support is online.")
        self.assertEqual(report["grounding_score"], 100.0)


if __name__ == "__main__":
    unittest.main()
