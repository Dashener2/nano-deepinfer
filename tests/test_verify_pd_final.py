import unittest

from benchmarks.verify_pd_final import compute_aggregates


def trial(*, warmup, group, handoff, ttft=10.0, e2e=20.0):
    return dict(
        fmt='fp32', case='mixed', backend='hccl_p2p', warmup=warmup,
        group=group, elapsed_s=1.0,
        requests={'r': dict(
            handoff_ms=handoff, transfer_ms=handoff / 2,
            ready_to_ack_ms=handoff, ttft_ms=ttft, e2e_ms=e2e,
            deliveries=[0, 1_000_000], output_tokens=2,
        )},
    )


class FinalPDVerifierTests(unittest.TestCase):
    def test_warmups_are_excluded_from_formal_aggregates(self):
        result = compute_aggregates([
            trial(warmup=True, group=-2, handoff=9999.0, ttft=9999.0),
            trial(warmup=True, group=-1, handoff=8888.0, ttft=8888.0),
            trial(warmup=False, group=0, handoff=3.0, ttft=10.0),
            trial(warmup=False, group=1, handoff=4.0, ttft=11.0),
        ])
        row = result[('fp32', 'mixed', 'hccl_p2p')]
        self.assertEqual(row['trials'], 2)
        self.assertEqual(row['requests'], 2)
        self.assertEqual(row['handoff_p50'], 3.0)
        self.assertLess(row['handoff_p95'], 10.0)
        self.assertLess(row['ttft_p95'], 20.0)

    def test_all_warmup_input_has_no_formal_metric(self):
        self.assertEqual(compute_aggregates([
            trial(warmup=True, group=-2, handoff=9999.0),
            trial(warmup=True, group=-1, handoff=8888.0),
        ]), {})


if __name__ == '__main__':
    unittest.main()
