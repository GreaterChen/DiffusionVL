import unittest

from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span


class BlockLocalRankTest(unittest.TestCase):
    def test_fragment_level_rank_is_unit_permutation(self):
        text = "Small left pneumothorax and trace pleural effusion persist."
        spans = [
            find_span(text, "Small left pneumothorax", span_id="s1", span_type="finding_laterality"),
            find_span(text, "trace pleural effusion", span_id="s2", span_type="finding"),
        ]
        record = build_record_from_text(
            example_id="rank_frag",
            report_text=text,
            spans=spans,
            block_size=16,
            expanded_position_start=0,
        )
        units = record["blocks"][0]["units"]
        self.assertEqual([u["rank_in_block"] for u in units], [0, 1])
        s1_ranks = {t["unit_rank_in_block"] for t in record["tokens"] if t["semantic_span_id"] == "s1"}
        self.assertEqual(s1_ranks, {0})

    def test_token_level_rank_is_token_permutation(self):
        record = build_record_from_text(
            example_id="rank_token",
            report_text="Heart size normal.",
            spans=None,
            block_size=8,
            expanded_position_start=0,
        )
        ranks = [u["rank_in_block"] for u in record["blocks"][0]["units"]]
        self.assertEqual(sorted(ranks), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
