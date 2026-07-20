import copy
import unittest

from DiffusionVLexer.extract_block_local_teacher_rollout import rollout_signature
from DiffusionVLexer.teacher_rollout_schema import validate_rollout_record
from tests.teacher_rollout_fixtures import valid_rollout_record


class RolloutSignatureTest(unittest.TestCase):
    def test_identical_records_have_identical_signature(self):
        first = valid_rollout_record()
        second = copy.deepcopy(valid_rollout_record())
        self.assertEqual(first["temperature"], 0)
        self.assertEqual(first["reveal_order_expanded"], second["reveal_order_expanded"])
        self.assertEqual(first["rank_mapping"], second["rank_mapping"])
        self.assertEqual(rollout_signature([first]), rollout_signature([second]))
        self.assertTrue(validate_rollout_record(first)["valid"])
        self.assertTrue(validate_rollout_record(second)["valid"])


if __name__ == "__main__":
    unittest.main()
