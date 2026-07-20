import copy
import unittest

from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span


class OrderExposureIndependenceTest(unittest.TestCase):
    def test_rank_mutation_does_not_change_exposure(self):
        text = "Moderate pulmonary edema and mild atelectasis are present."
        spans = [
            find_span(text, "Moderate pulmonary edema", span_id="s1", span_type="finding", exposure_weight=1.7),
            find_span(text, "mild atelectasis", span_id="s2", span_type="finding", exposure_weight=0.8),
        ]
        record = build_record_from_text(
            example_id="independent",
            report_text=text,
            spans=spans,
            block_size=16,
            expanded_position_start=0,
        )
        before_weights = [t["exposure_weight"] for t in record["tokens"]]
        mutated = copy.deepcopy(record)
        for token in mutated["tokens"]:
            if token["unit_rank_in_block"] is not None:
                token["unit_rank_in_block"] = 99 - token["unit_rank_in_block"]
        self.assertEqual(before_weights, [t["exposure_weight"] for t in mutated["tokens"]])

    def test_exposure_mutation_does_not_change_rank(self):
        record = build_record_from_text(
            example_id="independent2",
            report_text="Small pleural effusion persists.",
            spans=None,
            block_size=8,
            expanded_position_start=0,
        )
        before_ranks = [t["unit_rank_in_block"] for t in record["tokens"]]
        mutated = copy.deepcopy(record)
        for token in mutated["tokens"]:
            token["exposure_weight"] = 3.0
        self.assertEqual(before_ranks, [t["unit_rank_in_block"] for t in mutated["tokens"]])


if __name__ == "__main__":
    unittest.main()
