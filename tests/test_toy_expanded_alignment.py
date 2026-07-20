import unittest

from DiffusionVLexer.inspect_real_multimodal_alignment import (
    IGNORE_INDEX,
    assign_real_blocks,
    build_alignment_rows,
    classify_token_role,
    compute_aligned_eos_positions,
    fragment_spans_after_real_expansion,
)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        if text != "mild edema":
            raise ValueError(text)
        row = {"input_ids": [101, 102]}
        if return_offsets_mapping:
            row["offset_mapping"] = [(0, 4), (5, 10)]
        return row

    def decode(self, ids, skip_special_tokens=False):
        vocab = {
            198: "\\n",
            101: "mild",
            102: " edema",
            151645: "<|im_end|>",
        }
        return "".join(vocab.get(int(idx), f"<{idx}>") for idx in ids)


def toy_alignment():
    tokenizer = FakeTokenizer()
    input_ids = [1, -200, 2, 198, 101, 102, 151645]
    labels = [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 198, 101, 102, 151645]
    base = [
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        198,
        101,
        102,
        151645,
    ]
    aligned = base + [151645, 151645, 151645, 151645, 151645, 151645]
    spans = [
        {
            "semantic_span_id": "finding:edema",
            "text": "mild edema",
            "char_start": 0,
            "char_end": 10,
            "span_type": "finding",
            "exposure_weight": 1.4,
        }
    ]
    rows, semantic_spans, extra = build_alignment_rows(
        tokenizer=tokenizer,
        input_ids=input_ids,
        labels=labels,
        base_new_labels=base,
        aligned_new_labels=aligned,
        report_text="mild edema",
        spans=spans,
        block_size=8,
        eos_token_id=151645,
        format_token_ids={198, 151644, 151645},
        image_feature_token_count=4,
    )
    return rows, semantic_spans, extra


class ToyExpandedAlignmentTest(unittest.TestCase):
    def test_toy_expanded_alignment_smoke(self):
        rows, semantic_spans, extra = toy_alignment()
        content_rows = [row for row in rows if row["answer_token_index"] is not None]
        self.assertEqual([row["expanded_sequence_position"] for row in content_rows], [7, 8])
        self.assertEqual([row["new_label"] for row in content_rows], [101, 102])
        self.assertTrue(extra["validation"]["answer_content_labels_match_report_tokenization"])
        self.assertTrue(extra["validation"]["image_feature_shift_observed"])
        self.assertTrue(extra["validation"]["loss_ordinal_not_used_as_block_proxy"])
        self.assertEqual(semantic_spans[0]["num_fragments_per_span"], 2)

    def test_format_token_role_assignment(self):
        role, eligible, clinical = classify_token_role(
            is_loss_target=True,
            is_aligned_eos=False,
            is_answer_content=False,
            semantic_span_id=None,
            label_id=198,
            format_token_ids={198, 151644, 151645},
        )
        self.assertEqual(role, "assistant_format")
        self.assertFalse(eligible)
        self.assertFalse(clinical)

    def test_aligned_eos_role(self):
        positions = compute_aligned_eos_positions(
            base_length=3,
            aligned_labels=[IGNORE_INDEX, 101, 102, 151645, 151645],
            eos_token_id=151645,
        )
        self.assertEqual(positions, [3, 4])
        role, eligible, clinical = classify_token_role(
            is_loss_target=True,
            is_aligned_eos=True,
            is_answer_content=False,
            semantic_span_id=None,
            label_id=151645,
            format_token_ids={198, 151645},
        )
        self.assertEqual(role, "aligned_eos")
        self.assertFalse(eligible)
        self.assertFalse(clinical)

    def test_real_block_assignment(self):
        rows = [
            {"expanded_sequence_position": 0},
            {"expanded_sequence_position": 7},
            {"expanded_sequence_position": 8},
            {"expanded_sequence_position": 15},
        ]
        assign_real_blocks(rows, 8)
        self.assertEqual([row["block_id"] for row in rows], [0, 0, 1, 1])
        self.assertEqual([row["position_in_block"] for row in rows], [0, 7, 0, 7])

    def test_span_fragment_after_real_expansion(self):
        rows = [
            {
                "expanded_sequence_position": 7,
                "answer_token_index": 0,
                "semantic_span_id": "finding:edema",
                "is_trajectory_eligible": True,
            },
            {
                "expanded_sequence_position": 8,
                "answer_token_index": 1,
                "semantic_span_id": "finding:edema",
                "is_trajectory_eligible": True,
            },
        ]
        assign_real_blocks(rows, 8)
        spans = [
            {
                "semantic_span_id": "finding:edema",
                "text": "mild edema",
                "char_start": 0,
                "char_end": 10,
                "span_type": "finding",
            }
        ]
        semantic_spans = fragment_spans_after_real_expansion(rows=rows, spans=spans)
        self.assertTrue(semantic_spans[0]["cross_block_span"])
        self.assertEqual(semantic_spans[0]["num_fragments_per_span"], 2)
        self.assertEqual({row["local_fragment_id"] for row in rows}, {"finding:edema:real_frag0", "finding:edema:real_frag1"})


if __name__ == "__main__":
    unittest.main()
