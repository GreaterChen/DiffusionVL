import unittest

from DiffusionVLexer.teacher_rollout_schema import validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class TeacherRolloutCompleteTest(unittest.TestCase):
    def test_rollout_complete_matches_eligible_set(self):
        record = valid_rollout_record()
        self.assertTrue(record["rollout_complete"])
        self.assertEqual(set(record["reveal_order_expanded"]), set(record["eligible_positions"]))
        self.assertEqual(len(record["steps"]), len(record["eligible_positions"]))
        self.assertTrue(validate_rollout_record(record)["valid"])


if __name__ == "__main__":
    unittest.main()
