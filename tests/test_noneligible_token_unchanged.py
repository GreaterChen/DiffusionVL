import unittest

from DiffusionVLexer.teacher_rollout_schema import validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class NoneligibleTokenUnchangedTest(unittest.TestCase):
    def test_noneligible_unchanged_required(self):
        record = valid_rollout_record()
        self.assertTrue(validate_rollout_record(record)["valid"])
        record["noneligible_unchanged"] = False
        result = validate_rollout_record(record)
        self.assertFalse(result["valid"])
        self.assertIn("noneligible_token_changed", result["issues"])


if __name__ == "__main__":
    unittest.main()
