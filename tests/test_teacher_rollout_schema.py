import unittest

from DiffusionVLexer.teacher_rollout_schema import SCHEMA_VERSION, validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class TeacherRolloutSchemaTest(unittest.TestCase):
    def test_schema_valid_record(self):
        record = valid_rollout_record()
        self.assertEqual(record["schema_version"], SCHEMA_VERSION)
        result = validate_rollout_record(record)
        self.assertTrue(result["valid"], result["issues"])
        self.assertEqual(record["rank_mapping"], {"10": 0, "8": 1})

    def test_duplicate_reveal_rejected(self):
        record = valid_rollout_record()
        record["reveal_order_expanded"] = [10, 10]
        result = validate_rollout_record(record)
        self.assertFalse(result["valid"])
        self.assertIn("reveal_order_has_duplicates", result["issues"])


if __name__ == "__main__":
    unittest.main()
