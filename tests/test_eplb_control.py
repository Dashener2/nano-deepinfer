import unittest
import sys

from minideepinfer.eplb_control import EPLBTransitionError, StaticEPLBController


@unittest.skipUnless(sys.version_info >= (3, 10), 'project requires Python 3.10+')
class EPLBControlTests(unittest.TestCase):
    def setUp(self):
        self.base = {0: (0,), 1: (0,), 2: (1,), 3: (1,)}

    def test_versions_cannot_be_edited_through_aliases(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1), expert_bytes=100)
        active = ctl.begin_batch('A')
        ctl.begin_batch('B')
        proposed = self.base.copy()
        proposed[0] = [0, 1]
        pending = ctl.prepare(proposed, migration_budget_bytes=100)
        proposed[0].clear()
        for version in (active, ctl.resolve('A'), ctl.current, ctl.pending, pending):
            with self.assertRaises(TypeError):
                version.placement[0] = (1,)
        ctl.end_batch('B')
        self.assertEqual(ctl.resolve('A').placement[0], (0,))
        ctl.end_batch('A')
        self.assertEqual(ctl.current.placement[0], (0, 1))

    def test_invalid_expert_sets_leave_state_untouched(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1))
        ctl.begin_batch('A')
        before = ctl.snapshot()
        for bad in ({0: (0,)}, {**self.base, 4: (0,)}, {**self.base, '0': (1,)}):
            with self.subTest(bad=bad):
                with self.assertRaises(EPLBTransitionError):
                    ctl.prepare(bad)
                self.assertEqual(ctl.snapshot(), before)

    def test_commit_waits_for_inflight_batches_and_preserves_old_version(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1), expert_bytes=100)
        old = ctl.begin_batch('b0')
        pending = ctl.prepare({0: (0, 1), 1: (0,), 2: (1,), 3: (1,)})
        self.assertEqual(old.version, 1)
        self.assertEqual(pending.version, 2)
        self.assertEqual(ctl.resolve('b0').version, 1)
        self.assertEqual(ctl.current.version, 1)
        ctl.end_batch('b0')
        self.assertEqual(ctl.current.version, 2)
        self.assertIsNone(ctl.pending)

    def test_budget_reject_and_abort_do_not_change_active_placement(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1), expert_bytes=100)
        with self.assertRaises(EPLBTransitionError):
            ctl.prepare({0: (0, 1), 1: (0, 1), 2: (1,), 3: (1,)}, migration_budget_bytes=50)
        self.assertEqual(ctl.current.version, 1)
        ctl.begin_batch('b0')
        ctl.prepare({0: (0, 1), 1: (0,), 2: (1,), 3: (1,)})
        self.assertTrue(ctl.abort())
        ctl.end_batch('b0')
        self.assertEqual(ctl.current.version, 1)

    def test_idle_prepare_returns_committed_version(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1), expert_bytes=100)
        version = ctl.prepare({0: (0, 1), 1: (0,), 2: (1,), 3: (1,)})
        self.assertEqual(version.version, 2)
        self.assertEqual(ctl.current.version, 2)
        self.assertIsNone(ctl.pending)
        self.assertEqual(ctl.snapshot()['current_placement'],
                         {str(k): list(v) for k, v in version.placement.items()})

    def test_invalid_duplicate_batches_and_unknown_end_are_rejected(self):
        ctl = StaticEPLBController(self.base, devices=(0, 1))
        ctl.begin_batch('b0')
        with self.assertRaises(EPLBTransitionError):
            ctl.begin_batch('b0')
        with self.assertRaises(EPLBTransitionError):
            ctl.end_batch('missing')
        ctl.end_batch('b0')
