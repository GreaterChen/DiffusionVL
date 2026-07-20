import unittest

from DiffusionVLexer.teacher_rollout_schema import MASK_TOKEN_ID, apply_gold_reveal_state, validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class GoldRevealStateUpdateTest(unittest.TestCase):
    def test_apply_gold_reveal_state(self):
        state = [7, MASK_TOKEN_ID, 9]
        updated = apply_gold_reveal_state(state, local_position=1, gold_token_id=123)
        self.assertEqual(updated, [7, 123, 9])
        self.assertEqual(state, [7, MASK_TOKEN_ID, 9])

    def test_validator_checks_gold_reveal_state(self):
        record = valid_rollout_record()
        record["steps"][0]["state_after_selected_gold_token_id"] = 999
        result = validate_rollout_record(record)
        self.assertFalse(result["valid"])
        self.assertIn("gold_reveal_state_mismatch:step=0", result["issues"])


if __name__ == "__main__":
    unittest.main()
