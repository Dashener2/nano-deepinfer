# Final PD high-speed transport analysis

Frozen source revision: `ad053c1fcd23fce391d32ae611284c93a5aa1555`
Container: `nano-pd-link`; logical NPU 0/1/2/3 = physical Phy-ID 2/3/4/5.
Links: logical 0-1 = SIO; logical 0-2 = HCCS_SW. No UB link was observed or used.

## 1. Verification gate

- `benchmarks/verify_pd_final.py ... --write-report` prints `PASS`.
- Correctness: 54/54 combinations (3 KV formats × 9 lengths × 2 backends), 2,596 state checks, max logit error 0.0.
- Integrated `minideepinfer.verify_pd_process --transport hccl_p2p` passed for fp32 and int8_group (`passed=True`, clean source/target, output/logit checks true); see `integrated-verify-fp32.json` and `integrated-verify-int8_group.json`.
- Cancellation: 9/9 trials (3 formats × 3 stages) cancelled cleanly with resource snapshots clean and member exits 0.
- Fault injection: 9/9 negative trials observed the requested stage and raised an error; worker exits were nonzero after abort cleanup.
- Topology: 1P1D, 1P2D, 2P1D, 2P2D all completed mixed workloads across fp32/int8_head/int8_group with clean exits and tags keyed by `(source, generation)`.
- CPU tests: 43 passed, 1 skipped (`final/cpu-tests.txt`).
- Verifier negative self-test: 9/9 corruptions rejected (`missing_source_hash`, `wrong_backend`, `missing_numerical_check`, `hardcoded_clean`, `missing_performance_metric`, `tampered_metric`, `missing_fault_stage`, `missing_topology`, `mixed_revision`); see `verifier-selftest.txt`.

## 2. Microbenchmark (frozen source, formal groups only)

| Link / payload | hccl_p2p P50 ms | hccl_p2p P95 ms | hccl_p2p P50 GB/s | host P50 GB/s |
|---|---:|---:|---:|---:|
| SIO 20 MiB | 0.3006 | 0.3612 | 69.77 | 1.08 |
| HCCS_SW 20 MiB | 0.3816 | 0.5229 | 54.96 | 0.92 |
| SIO 256 MiB | 1.9856 | 2.2322 | 135.19 | 0.89 |
| HCCS_SW 256 MiB | 2.3923 | 2.7430 | 112.21 | 0.89 |

Previous archived baselines were 55.50/47.80 GB/s at 20 MiB and 125.46/105.04 GB/s at 256 MiB; the frozen rerun is at least as fast on these links. UB is not claimed.

## 3. Mixed tail and handoff performance

All values are P50/P95 handoff (`ready -> restored`) in ms from 5 paired groups with 2 warmups per backend:

| Format | host P50/P95 | hccl_p2p P50/P95 | host mixed TTFT95 / ITL95 / E2E95 | hccl_p2p mixed TTFT95 / ITL95 / E2E95 |
|---|---:|---:|---|---|
| fp32 | 91.98 / 118.25 | 2.75 / 3.82 | 689.6 / 72.96 / 1196.5 | 550.8 / 70.25 / 1062.5 |
| int8_head | 95.04 / 121.92 | 3.30 / 3.67 | 723.6 / 64.61 / 1211.2 | 571.7 / 70.83 / 1070.0 |
| int8_group | 101.19 / 144.93 | 3.84 / 4.57 | 732.3 / 79.12 / 1250.3 | 574.9 / 65.89 / 1084.9 |

- Mixed handoff tail P95 drops from 118.25-144.93 ms to 3.67-4.57 ms (about 32-38x).
- Mixed TTFT P95 drops by about 100-160 ms and E2E P95 drops by about 130-170 ms.
- Mixed ITL P95 is similar between host_staging and hccl_p2p (65-79 ms) because three concurrent requests are decoded together; mixed ITL/tail is dominated by decode batching/model execution, not the new data path. Raw and joint-SLO goodput in `metrics.json`: fp32 host 25.16 -> P2P 28.72 tok/s; int8_head 24.49 -> 28.04; int8_group 24.14 -> 27.46. The stated SLO is TTFT <= 2 s, E2E <= 10 s, per-request ITL P95 <= 120 ms.

## 4. INT8 long-context restore

Target slot allocation was changed to ascending contiguous slots; reverse contiguous slots remain supported by `Layout._slot_range` and an NPU-free unit test, with a faster INT8 `index_copy_` reverse fallback. Combined scale validation is retained (`scale_check='combined'`); legacy mode remains available for ablation.

| Format / prompt | host P50/P95 ms | hccl_p2p P50/P95 ms |
|---|---:|---:|
| int8_head 2048 | 128.44 / 135.21 | 4.18 / 4.71 |
| int8_head 4096 | 173.10 / 178.82 | 5.15 / 5.38 |
| int8_group 2048 | 174.60 / 192.60 | 6.36 / 6.86 |
| int8_group 4096 | 197.42 / 251.56 | 7.09 / 8.21 |

Before the ascending-slot fix, the frozen code's INT8 2048/4096 P2P handoff was about 18.9/34.4 ms due to an NPU slow reverse-INT8 copy; the final frozen values are 4.2-6.4/5.2-7.1 ms P50 while correctness stayed at max logit error 0.0 and 2,596 state checks.

## 5. Cancellation and fault semantics

`after_pack_before_receive`, `during_transfer`, and `after_restore_before_ack` are deterministic cancellation request points. An HCCL transfer already in flight is safely drained before cleanup; delivery is suppressed, state/reservation resources are released, and the target/source resource snapshot is clean. This is intentional: aborting an HCCL peer operation mid-flight is not safe.

Faults injected at `after_source_pack`, `during_transfer`, and `after_target_restore` all produce an observed stage/error without false clean PASS; worker processes are terminated/aborted and their nonzero exits are recorded.

## 6. Files

- Raw final JSON: `correctness.json`, `performance.json`, `cancel.json`, `fault.json`, `topology-*.json`, `sio.json`, `hccs.json`, `integrated-verify-*.json`.
- Independent recomputation: `metrics.json`, generated `README.md`, `verifier-selftest.txt`, `cpu-tests.txt`.
- Environment mapping/topology: `mapping.txt`, `topology.txt`.
- Reproduce: run from repository root with the frozen commit using `docs/new_job/pd_high_speed_transport/run.sh`, then `python benchmarks/verify_pd_final.py --dir docs/new_job/pd_high_speed_transport/final --revision ad053c1fcd23fce391d32ae611284c93a5aa1555 --write-report`.
