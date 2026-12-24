# PD 高速互联最终验收结果

- Frozen revision: `ad053c1fcd23fce391d32ae611284c93a5aa1555`
- Source SHA verified: true
- Backends: `host_staging` / `hccl_p2p`; formats: fp32 / int8_head / int8_group
- Goodput SLO: per request TTFT <= 2000 ms, E2E <= 10000 ms, per-request P95 ITL <= 120 ms; goodput = eligible tokens / total observation seconds.
- Cancel semantics: cancel_requested stage is recorded; an in-flight HCCL transfer/restore is safely drained, delivery is suppressed, and buffers/resources are released cleanly.
- Mixed ITL P95 reflects three concurrent requests/decoder batching; host_staging and hccl_p2p have comparable ITL while handoff tail improves.

## Source manifest

```json
{
  "minideepinfer/pd_transport.py": "5a6f0260ba5f6e48db78c17c8db4bc6c81a2c2a6491644f0772775b10f9aa6eb",
  "minideepinfer/pd_direct.py": "d257e244facf692464e944128692516ce5f40fbfa14946939f4ee2d7040477ee",
  "minideepinfer/pd_process.py": "3e10be24f8739153aad45c0f54c7d69dee6d86f2b4b2d9f0e52eb658389b9504",
  "minideepinfer/pd_runtime.py": "fd285707c6d3011a824645e3df9161ce3a02676d49a6d27db39e6170c98aa08d",
  "minideepinfer/pd_state.py": "6739f567e0c35df5643c22b62a62d07b450eafa02c0fde57ac46d2ae8b38f900",
  "minideepinfer/verify_pd_process.py": "fd7d005c1974781de13503885289151ccfe0e41096b60197cf8b14189cf5a20d",
  "benchmarks/pd_final.py": "6e8511882f89e83f35b9914c9d9e646d077df9781a5f4d598e245d611f016d8c"
}
```

## Correctness

- trials=54, combinations=54, state_checks=2596, max_logit_error=0

## Microbenchmark (formal groups, computed from raw rows)

| Size/backend | n | P50 ms | P95 ms | P99 ms | P50 GB/s |
|---|---:|---:|---:|---:|---:|
| hccs.json:4096/hccl_p2p | 25 | 0.1790 | 0.2082 | 0.2176 | 0.02 |
| hccs.json:4096/host_staging | 25 | 0.1539 | 0.1648 | 0.2697 | 0.03 |
| hccs.json:65536/hccl_p2p | 25 | 0.1805 | 0.2086 | 0.2174 | 0.36 |
| hccs.json:65536/host_staging | 25 | 0.1877 | 0.2694 | 0.3186 | 0.35 |
| hccs.json:1048576/hccl_p2p | 25 | 0.1798 | 0.1978 | 0.2063 | 5.83 |
| hccs.json:1048576/host_staging | 25 | 0.8576 | 0.9033 | 1.1300 | 1.22 |
| hccs.json:4194304/hccl_p2p | 25 | 0.1983 | 0.2651 | 0.2763 | 21.15 |
| hccs.json:4194304/host_staging | 25 | 4.2314 | 4.9596 | 6.5968 | 0.99 |
| hccs.json:16777216/hccl_p2p | 25 | 0.3142 | 0.4107 | 4.7094 | 53.40 |
| hccs.json:16777216/host_staging | 25 | 16.3630 | 19.8795 | 36.5801 | 1.03 |
| hccs.json:20971520/hccl_p2p | 25 | 0.3816 | 0.5229 | 0.7054 | 54.96 |
| hccs.json:20971520/host_staging | 25 | 22.8301 | 24.1543 | 25.4080 | 0.92 |
| hccs.json:33554432/hccl_p2p | 25 | 0.5061 | 0.6207 | 0.9525 | 66.30 |
| hccs.json:33554432/host_staging | 25 | 42.5297 | 52.8244 | 53.6907 | 0.79 |
| hccs.json:67108864/hccl_p2p | 25 | 0.7513 | 1.0100 | 1.0370 | 89.33 |
| hccs.json:67108864/host_staging | 25 | 81.2285 | 86.1291 | 90.3088 | 0.83 |
| hccs.json:134217728/hccl_p2p | 25 | 1.2992 | 1.6688 | 1.8505 | 103.31 |
| hccs.json:134217728/host_staging | 25 | 163.1476 | 178.5584 | 192.6922 | 0.82 |
| hccs.json:268435456/hccl_p2p | 25 | 2.3923 | 2.7430 | 3.1193 | 112.21 |
| hccs.json:268435456/host_staging | 25 | 301.1277 | 325.2406 | 335.3600 | 0.89 |
| sio.json:4096/hccl_p2p | 25 | 0.1866 | 0.2823 | 8.6485 | 0.02 |
| sio.json:4096/host_staging | 25 | 0.1978 | 0.4961 | 0.5998 | 0.02 |
| sio.json:65536/hccl_p2p | 25 | 0.1723 | 0.1893 | 0.2519 | 0.38 |
| sio.json:65536/host_staging | 25 | 0.2300 | 0.4294 | 0.5423 | 0.28 |
| sio.json:1048576/hccl_p2p | 25 | 0.1794 | 0.2236 | 0.2702 | 5.85 |
| sio.json:1048576/host_staging | 25 | 0.9378 | 1.0325 | 1.1414 | 1.12 |
| sio.json:4194304/hccl_p2p | 25 | 0.2039 | 0.2360 | 0.2867 | 20.57 |
| sio.json:4194304/host_staging | 25 | 3.3877 | 3.9254 | 4.0314 | 1.24 |
| sio.json:16777216/hccl_p2p | 25 | 0.2940 | 0.4473 | 1.3073 | 56.48 |
| sio.json:16777216/host_staging | 25 | 14.2864 | 16.4001 | 26.3092 | 1.17 |
| sio.json:20971520/hccl_p2p | 25 | 0.3006 | 0.3612 | 0.3716 | 69.77 |
| sio.json:20971520/host_staging | 25 | 19.3779 | 23.6347 | 40.8872 | 1.08 |
| sio.json:33554432/hccl_p2p | 25 | 0.3992 | 0.5965 | 0.5994 | 84.06 |
| sio.json:33554432/host_staging | 25 | 38.7743 | 41.3996 | 43.3643 | 0.87 |
| sio.json:67108864/hccl_p2p | 25 | 0.6287 | 1.0666 | 1.2901 | 106.74 |
| sio.json:67108864/host_staging | 25 | 86.0266 | 96.8074 | 97.7337 | 0.78 |
| sio.json:134217728/hccl_p2p | 25 | 1.0577 | 1.1939 | 1.2293 | 126.90 |
| sio.json:134217728/host_staging | 25 | 159.0024 | 172.4203 | 173.1447 | 0.84 |
| sio.json:268435456/hccl_p2p | 25 | 1.9856 | 2.2322 | 2.3438 | 135.19 |
| sio.json:268435456/host_staging | 25 | 302.7553 | 321.7063 | 342.2344 | 0.89 |

## Handoff / E2E (5 paired groups, 2 warmups/backend)

| fmt/case | backend | n | handoff P50/P95/P99 ms | TTFT P95 ms | ITL P95 ms | E2E P95 ms | raw tok/s | SLO goodput tok/s | SLO req/tok |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| fp32/1024 | hccl_p2p | 7 | 3.520/3.910/3.910 | 3551.9 | 36.034 | 3794.7 | 2.14 | 0.00 | 0/0 |
| fp32/1024 | host_staging | 7 | 162.828/170.164/170.164 | 3798.0 | 36.605 | 4043.5 | 2.04 | 0.00 | 0/0 |
| fp32/128 | hccl_p2p | 7 | 2.614/3.022/3.022 | 449.1 | 35.134 | 686.7 | 11.84 | 11.84 | 7/56 |
| fp32/128 | host_staging | 7 | 98.139/102.578/102.578 | 546.1 | 35.894 | 797.9 | 10.30 | 10.30 | 7/56 |
| fp32/2048 | hccl_p2p | 7 | 4.224/4.345/4.345 | 7099.5 | 36.911 | 7343.6 | 1.10 | 0.00 | 0/0 |
| fp32/2048 | host_staging | 7 | 290.786/301.137/301.137 | 7381.3 | 40.282 | 7626.6 | 1.05 | 0.00 | 0/0 |
| fp32/32 | hccl_p2p | 7 | 2.742/8.834/8.834 | 117.1 | 37.653 | 372.0 | 22.58 | 22.58 | 7/56 |
| fp32/32 | host_staging | 7 | 80.478/91.372/91.372 | 387.6 | 38.159 | 1352.3 | 14.02 | 12.02 | 6/48 |
| fp32/4096 | hccl_p2p | 7 | 5.489/6.160/6.160 | 14336.9 | 38.096 | 14596.3 | 0.55 | 0.00 | 0/0 |
| fp32/4096 | host_staging | 7 | 480.290/490.590/490.590 | 14991.6 | 38.575 | 15244.6 | 0.53 | 0.00 | 0/0 |
| fp32/512 | hccl_p2p | 7 | 3.105/3.659/3.659 | 1814.1 | 36.013 | 2054.3 | 3.97 | 3.97 | 7/56 |
| fp32/512 | host_staging | 7 | 120.094/134.706/134.706 | 1925.2 | 36.442 | 2173.3 | 3.75 | 3.75 | 7/56 |
| fp32/64 | hccl_p2p | 7 | 2.590/3.614/3.614 | 223.2 | 41.088 | 479.0 | 17.05 | 17.05 | 7/56 |
| fp32/64 | host_staging | 7 | 86.454/91.324/91.324 | 312.1 | 37.200 | 563.5 | 14.53 | 14.53 | 7/56 |
| fp32/96 | hccl_p2p | 7 | 2.766/3.088/3.088 | 331.8 | 35.790 | 578.4 | 13.93 | 13.93 | 7/56 |
| fp32/96 | host_staging | 7 | 98.714/100.915/100.915 | 437.7 | 36.329 | 682.1 | 11.91 | 11.91 | 7/56 |
| fp32/mixed | hccl_p2p | 21 | 2.745/3.824/3.982 | 550.8 | 70.245 | 1062.5 | 28.72 | 28.72 | 21/210 |
| fp32/mixed | host_staging | 21 | 91.984/118.252/136.028 | 689.6 | 72.956 | 1196.5 | 25.16 | 25.16 | 21/210 |
| int8_group/1024 | hccl_p2p | 7 | 5.154/7.699/7.699 | 3642.6 | 42.083 | 3911.4 | 2.07 | 0.00 | 0/0 |
| int8_group/1024 | host_staging | 7 | 123.479/185.215/185.215 | 3821.1 | 46.725 | 4134.9 | 1.99 | 0.00 | 0/0 |
| int8_group/128 | hccl_p2p | 7 | 4.916/6.267/6.267 | 466.0 | 47.783 | 777.3 | 10.43 | 10.43 | 7/56 |
| int8_group/128 | host_staging | 7 | 102.308/123.237/123.237 | 574.1 | 47.825 | 879.7 | 9.30 | 9.30 | 7/56 |
| int8_group/2048 | hccl_p2p | 7 | 6.359/6.859/6.859 | 7381.3 | 42.554 | 7657.6 | 1.05 | 0.00 | 0/0 |
| int8_group/2048 | host_staging | 7 | 174.602/192.598/192.598 | 7518.8 | 42.945 | 7803.7 | 1.04 | 0.00 | 0/0 |
| int8_group/32 | hccl_p2p | 7 | 3.078/3.273/3.273 | 119.9 | 40.671 | 401.8 | 20.82 | 20.82 | 7/56 |
| int8_group/32 | host_staging | 7 | 83.764/85.204/85.204 | 202.7 | 41.679 | 490.9 | 16.99 | 16.99 | 7/56 |
| int8_group/4096 | hccl_p2p | 7 | 7.093/8.208/8.208 | 14685.6 | 43.796 | 14970.9 | 0.54 | 0.00 | 0/0 |
| int8_group/4096 | host_staging | 7 | 197.418/251.559/251.559 | 14966.1 | 42.847 | 15253.3 | 0.53 | 0.00 | 0/0 |
| int8_group/512 | hccl_p2p | 7 | 5.503/6.639/6.639 | 1831.7 | 47.244 | 2134.4 | 3.83 | 3.83 | 7/56 |
| int8_group/512 | host_staging | 7 | 134.052/164.751/164.751 | 2000.4 | 48.216 | 2282.3 | 3.58 | 3.07 | 6/48 |
| int8_group/64 | hccl_p2p | 7 | 4.025/5.362/5.362 | 237.2 | 50.594 | 572.8 | 14.63 | 14.63 | 7/56 |
| int8_group/64 | host_staging | 7 | 129.330/154.430/154.430 | 385.6 | 49.095 | 690.6 | 12.11 | 12.11 | 7/56 |
| int8_group/96 | hccl_p2p | 7 | 4.801/5.063/5.063 | 352.9 | 51.522 | 690.3 | 12.08 | 12.08 | 7/56 |
| int8_group/96 | host_staging | 7 | 113.543/133.566/133.566 | 480.4 | 50.089 | 821.5 | 10.44 | 10.44 | 7/56 |
| int8_group/mixed | hccl_p2p | 21 | 3.840/4.567/4.577 | 574.9 | 65.885 | 1084.9 | 27.46 | 27.46 | 21/210 |
| int8_group/mixed | host_staging | 21 | 101.195/144.932/150.773 | 732.3 | 79.120 | 1250.3 | 24.14 | 24.14 | 21/210 |
| int8_head/1024 | hccl_p2p | 7 | 3.755/4.089/4.089 | 3662.6 | 38.966 | 3925.0 | 2.07 | 0.00 | 0/0 |
| int8_head/1024 | host_staging | 7 | 118.609/131.450/131.450 | 3729.9 | 38.847 | 3992.1 | 2.01 | 0.00 | 0/0 |
| int8_head/128 | hccl_p2p | 7 | 3.048/3.633/3.633 | 456.0 | 38.872 | 720.6 | 11.23 | 11.23 | 7/56 |
| int8_head/128 | host_staging | 7 | 92.920/96.681/96.681 | 556.0 | 38.710 | 824.5 | 9.98 | 9.98 | 7/56 |
| int8_head/2048 | hccl_p2p | 7 | 4.185/4.709/4.709 | 7270.4 | 41.915 | 7534.5 | 1.07 | 0.00 | 0/0 |
| int8_head/2048 | host_staging | 7 | 128.437/135.212/135.212 | 7363.3 | 39.654 | 7625.6 | 1.06 | 0.00 | 0/0 |
| int8_head/32 | hccl_p2p | 7 | 3.330/54.890/54.890 | 176.9 | 39.761 | 442.6 | 20.56 | 20.56 | 7/56 |
| int8_head/32 | host_staging | 7 | 81.318/111.050/111.050 | 259.1 | 40.693 | 554.3 | 16.84 | 16.84 | 7/56 |
| int8_head/4096 | hccl_p2p | 7 | 5.148/5.385/5.385 | 14814.3 | 41.193 | 15093.8 | 0.54 | 0.00 | 0/0 |
| int8_head/4096 | host_staging | 7 | 173.102/178.822/178.822 | 15006.0 | 40.965 | 15277.3 | 0.53 | 0.00 | 0/0 |
| int8_head/512 | hccl_p2p | 7 | 3.316/3.481/3.481 | 1810.7 | 39.443 | 2082.3 | 3.91 | 3.91 | 7/56 |
| int8_head/512 | host_staging | 7 | 98.638/101.738/101.738 | 1913.2 | 39.135 | 2169.8 | 3.74 | 3.74 | 7/56 |
| int8_head/64 | hccl_p2p | 7 | 3.063/3.668/3.668 | 229.2 | 38.317 | 496.1 | 16.54 | 16.54 | 7/56 |
| int8_head/64 | host_staging | 7 | 81.519/86.151/86.151 | 312.4 | 38.587 | 573.9 | 14.23 | 14.23 | 7/56 |
| int8_head/96 | hccl_p2p | 7 | 3.156/3.631/3.631 | 348.7 | 37.681 | 602.7 | 13.40 | 13.40 | 7/56 |
| int8_head/96 | host_staging | 7 | 89.465/94.283/94.283 | 430.4 | 38.549 | 690.7 | 11.69 | 11.69 | 7/56 |
| int8_head/mixed | hccl_p2p | 21 | 3.299/3.669/4.316 | 571.7 | 70.834 | 1070.0 | 28.04 | 28.04 | 21/210 |
| int8_head/mixed | host_staging | 21 | 95.040/121.920/127.541 | 723.6 | 64.607 | 1211.2 | 24.49 | 24.49 | 21/210 |

## Cancellation / Fault

- cancellation: {'stages': ['after_pack_before_receive', 'after_restore_before_ack', 'during_transfer'], 'trials': 9}
- fault injection: {'stages': ['after_source_pack', 'after_target_restore', 'during_transfer'], 'negative': 9}

## Topology

- topology-1p1d.json: np=1, devices=2, trials=3
- topology-1p2d.json: np=1, devices=3, trials=3
- topology-2p1d.json: np=2, devices=3, trials=3
- topology-2p2d.json: np=2, devices=4, trials=3

