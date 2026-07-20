import unittest

from DiffusionVLexer.teacher_rollout_schema import select_argmax_position, validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class TeacherSelectionArgmaxTest(unittest.TestCase):
    def test_selects_highest_predicted_token_confidence(self):
        selected = select_argmax_position(
            [
                {"expanded_position": 12, "predicted_token_confidence": 0.4},
                {"expanded_position": 9, "predicted_token_confidence": 0.8},
                {"expanded_position": 10, "predicted_token_confidence": 0.8},
            ]
        )
        self.assertEqual(selected["expanded_position"], 9)

    def test_validator_rejects_non_argmax_selection(self):
        record = valid_rollout_record()
        record["steps"][0]["selected_expanded_position"] = 8
        record["reveal_order_expanded"] = [8, 10]
        result = validate_rollout_record(record)
        self.assertFalse(result["valid"])
        self.assertIn("selected_position_not_argmax:step=0", result["issues"])


if __name__ == "__main__":
    unittest.main()
