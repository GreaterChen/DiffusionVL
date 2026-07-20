import unittest

from DiffusionVLexer.block_local_parallelism import (
    apply_schedule_until_empty,
    official_transfer_schedule,
    paper_constant_topk_schedule,
    teacher_k1_schedule,
)


class ParallelismScheduleTest(unittest.TestCase):
    def test_main_schedules(self):
        self.assertEqual(paper_constant_topk_schedule(8, 8), [1] * 8)
        self.assertEqual(paper_constant_topk_schedule(8, 4), [2, 2, 2, 2])
        self.assertEqual(paper_constant_topk_schedule(8, 2), [4, 4])
        self.assertEqual(paper_constant_topk_schedule(8, 1), [8])

    def test_paper_and_official_can_differ(self):
        self.assertEqual(paper_constant_topk_schedule(8, 3), [3, 3, 2])
        self.assertEqual(official_transfer_schedule(8, 3), [3, 3, 2, 2])
        self.assertEqual(apply_schedule_until_empty(official_transfer_schedule(8, 3), 8), [3, 3, 2, 0])
        self.assertEqual(paper_constant_topk_schedule(10, 4), [3, 3, 3, 1])
        self.assertEqual(official_transfer_schedule(10, 4), [3, 3, 2, 2, 2])

    def test_official_extra_iteration_noop_after_empty(self):
        actual = apply_schedule_until_empty(official_transfer_schedule(8, 4), 8)
        self.assertEqual(actual, [2, 2, 2, 2, 0])

    def test_teacher_k1(self):
        self.assertEqual(teacher_k1_schedule(5), [1, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
