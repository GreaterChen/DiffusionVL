import unittest

from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span
from DiffusionVLexer.trajectory_schema import validate_record


class SpanToTokenMappingTest(unittest.TestCase):
    def test_manual_char_span_mapping(self):
        text = "No pleural effusion is seen."
        span = find_span(text, "No pleural effusion", span_id="s1", span_type="negated_finding")
        record = build_record_from_text(
            example_id="ex1",
            report_text=text,
            spans=[span],
            block_size=8,
            expanded_position_start=0,
            include_assistant_format=True,
        )
        self.assertTrue(validate_record(record)["valid"])
        clinical = [t for t in record["tokens"] if t["semantic_span_id"] == "s1"]
        self.assertEqual([t["token_text"] for t in clinical], ["No", "pleural", "effusion"])
        self.assertTrue(all(t["is_clinical_content"] for t in clinical))
        self.assertTrue(all(t["order_unit_type"] == "local_fragment" for t in clinical))
        self.assertIn("assistant_format", {t["token_role"] for t in record["tokens"]})

    def test_word_span_fallback_token_units(self):
        record = build_record_from_text(
            example_id="fallback",
            report_text="Heart size normal.",
            spans=None,
            block_size=8,
            expanded_position_start=0,
        )
        units = [u for b in record["blocks"] for u in b["units"]]
        self.assertEqual(len(units), 3)
        self.assertTrue(all(u["order_unit_type"] == "token" for u in units))


if __name__ == "__main__":
    unittest.main()
