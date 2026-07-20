import unittest

from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span


class CrossBlockSpanTest(unittest.TestCase):
    def test_cross_block_span_fragmentation(self):
        text = "Right IJ central venous catheter tip projects over the lower SVC without pneumothorax."
        span = find_span(
            text,
            "catheter tip projects over the lower SVC",
            span_id="device_position",
            span_type="device_position",
        )
        record = build_record_from_text(
            example_id="device",
            report_text=text,
            spans=[span],
            block_size=8,
            expanded_position_start=0,
            include_assistant_format=True,
        )
        semantic_span = record["semantic_spans"][0]
        self.assertTrue(semantic_span["cross_block_span"])
        self.assertEqual(semantic_span["num_fragments_per_span"], 2)
        self.assertEqual(len(semantic_span["fragments"]), 2)
        fragment_ids = {t["local_fragment_id"] for t in record["tokens"] if t["semantic_span_id"] == "device_position"}
        self.assertEqual(len(fragment_ids), 2)


if __name__ == "__main__":
    unittest.main()
