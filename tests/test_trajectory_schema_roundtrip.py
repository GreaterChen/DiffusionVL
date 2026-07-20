import unittest

from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span
from DiffusionVLexer.trajectory_schema import adapt_legacy_row, roundtrip_record, validate_record


class TrajectorySchemaRoundtripTest(unittest.TestCase):
    def test_schema_roundtrip_preserves_fields(self):
        text = "Moderate pulmonary edema is present."
        record = build_record_from_text(
            example_id="roundtrip",
            report_text=text,
            spans=[find_span(text, "Moderate pulmonary edema", span_id="s1", span_type="finding_severity")],
            block_size=8,
            expanded_position_start=0,
            include_assistant_format=True,
            align_eos_to_block=True,
        )
        loaded = roundtrip_record(record)
        self.assertEqual(loaded["schema_version"], record["schema_version"])
        self.assertEqual(loaded["tokens"][0]["token_role"], "assistant_format")
        self.assertIn("exposure_weight", loaded["tokens"][1])
        self.assertTrue(validate_record(loaded)["valid"])

    def test_legacy_adapter_reads_old_blocks(self):
        legacy = {
            "example_id": "legacy",
            "block_size": 8,
            "answer_token_ids": [1, 2, 3],
            "tokens": ["a", "b", "c"],
            "blocks": [{"block_id": 0, "token_positions": [0, 1, 2], "rank_in_block": [1, 0, 2]}],
        }
        adapted = adapt_legacy_row(legacy)
        self.assertEqual(adapted["schema_version"], "block_local_ptd.v1")
        self.assertTrue(adapted["blocks"][0]["rank_validity"]["valid"])
        self.assertIsNone(adapted["blocks"][0]["block_id"])


if __name__ == "__main__":
    unittest.main()
