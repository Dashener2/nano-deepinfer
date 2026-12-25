# PD 高速互联最终验收结果

- Frozen revision: `3d06ce628cb0f3061fd08c7469af3e8601f589cd`
- Source SHA verified: true
- Backends: `host_staging` / `hccl_p2p`; formats: fp32 / int8_head / int8_group
- Goodput SLO: per request TTFT <= 2000 ms, E2E <= 10000 ms, per-request P95 ITL <= 120 ms; goodput = eligible tokens / total observation seconds.
- Cancel semantics: cancel_requested stage is recorded; an in-flight HCCL transfer/restore is safely drained, delivery is suppressed, and buffers/resources are released cleanly.
- Mixed ITL P95 reflects three concurrent requests/decoder batching; host_staging and hccl_p2p have comparable ITL while handoff tail improves.

## Source manifest

```json
{
  "minideepinfer/pd_transport.py": "5a6f0260ba5f6e48db78c17c8db4bc6c81a2c2a6491644f0772775b10f9aa6eb",
  "minideepinfer/pd_direct.py": "338e126f55023c4ab99960f33f7e698cf595a754487d67e845523a42b3d78874",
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
| hccs.json:4096/hccl_p2p | 25 | 0.1559 | 0.1813 | 0.1864 | 0.03 |
| hccs.json:4096/host_staging | 25 | 0.1801 | 0.2923 | 0.3025 | 0.02 |
| hccs.json:65536/hccl_p2p | 25 | 0.1506 | 0.2436 | 1.3952 | 0.44 |
| hccs.json:65536/host_staging | 25 | 0.2194 | 0.4116 | 0.4367 | 0.30 |
| hccs.json:1048576/hccl_p2p | 25 | 0.1551 | 0.1655 | 0.1687 | 6.76 |
| hccs.json:1048576/host_staging | 25 | 0.7419 | 0.7896 | 0.9660 | 1.41 |
| hccs.json:4194304/hccl_p2p | 25 | 0.1841 | 0.2144 | 0.2188 | 22.78 |
| hccs.json:4194304/host_staging | 25 | 3.6099 | 3.9425 | 3.9939 | 1.16 |
| hccs.json:16777216/hccl_p2p | 25 | 0.2776 | 0.3058 | 0.3263 | 60.43 |
| hccs.json:16777216/host_staging | 25 | 12.8255 | 15.2356 | 16.4322 | 1.31 |
| hccs.json:20971520/hccl_p2p | 25 | 0.3061 | 0.3201 | 0.3279 | 68.51 |
| hccs.json:20971520/host_staging | 25 | 16.0451 | 18.6783 | 18.8920 | 1.31 |
| hccs.json:33554432/hccl_p2p | 25 | 0.4236 | 0.5121 | 0.5247 | 79.21 |
| hccs.json:33554432/host_staging | 25 | 39.8292 | 44.9799 | 45.0261 | 0.84 |
| hccs.json:67108864/hccl_p2p | 25 | 0.7057 | 0.9026 | 0.9466 | 95.10 |
| hccs.json:67108864/host_staging | 25 | 82.4713 | 90.2139 | 96.5449 | 0.81 |
| hccs.json:134217728/hccl_p2p | 25 | 1.2938 | 1.4574 | 1.5699 | 103.74 |
| hccs.json:134217728/host_staging | 25 | 163.4162 | 187.1683 | 213.1961 | 0.82 |
| hccs.json:268435456/hccl_p2p | 25 | 2.3747 | 2.7858 | 3.1661 | 113.04 |
| hccs.json:268435456/host_staging | 25 | 318.0251 | 349.4479 | 357.5722 | 0.84 |
| sio.json:4096/hccl_p2p | 25 | 0.1617 | 0.2779 | 0.3585 | 0.03 |
| sio.json:4096/host_staging | 25 | 0.1869 | 0.2838 | 0.3159 | 0.02 |
| sio.json:65536/hccl_p2p | 25 | 0.1650 | 0.2418 | 10.4159 | 0.40 |
| sio.json:65536/host_staging | 25 | 0.2208 | 1.2522 | 1.4276 | 0.30 |
| sio.json:1048576/hccl_p2p | 25 | 0.1652 | 0.1773 | 0.1858 | 6.35 |
| sio.json:1048576/host_staging | 25 | 0.8499 | 1.0429 | 1.2010 | 1.23 |
| sio.json:4194304/hccl_p2p | 25 | 0.1997 | 0.4513 | 0.5677 | 21.00 |
| sio.json:4194304/host_staging | 25 | 3.9973 | 5.8858 | 16.5863 | 1.05 |
| sio.json:16777216/hccl_p2p | 25 | 0.2881 | 0.4027 | 1.1462 | 58.23 |
| sio.json:16777216/host_staging | 25 | 16.3786 | 18.0177 | 22.0557 | 1.02 |
| sio.json:20971520/hccl_p2p | 25 | 0.3659 | 0.5130 | 0.5258 | 57.31 |
| sio.json:20971520/host_staging | 25 | 19.2952 | 20.9659 | 23.8196 | 1.09 |
| sio.json:33554432/hccl_p2p | 25 | 0.4288 | 0.5396 | 0.6384 | 78.26 |
| sio.json:33554432/host_staging | 25 | 37.7543 | 50.0403 | 57.5836 | 0.89 |
| sio.json:67108864/hccl_p2p | 25 | 0.6332 | 0.6841 | 1.1435 | 105.98 |
| sio.json:67108864/host_staging | 25 | 78.7103 | 91.8225 | 93.9098 | 0.85 |
| sio.json:134217728/hccl_p2p | 25 | 1.0632 | 1.3522 | 1.5111 | 126.24 |
| sio.json:134217728/host_staging | 25 | 156.4758 | 169.6777 | 171.0442 | 0.86 |
| sio.json:268435456/hccl_p2p | 25 | 1.9906 | 2.4040 | 2.5126 | 134.85 |
| sio.json:268435456/host_staging | 25 | 317.6170 | 345.8274 | 347.1768 | 0.85 |

## Handoff / E2E (5 paired groups, 2 warmups/backend)

| fmt/case | backend | n | handoff P50/P95/P99 ms | TTFT P95 ms | ITL P95 ms | E2E P95 ms | raw tok/s | SLO goodput tok/s | SLO req/tok |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| fp32/1024 | hccl_p2p | 5 | 3.505/3.553/3.553 | 3328.0 | 36.877 | 3576.7 | 2.25 | 0.00 | 0/0 |
| fp32/1024 | host_staging | 5 | 167.308/174.156/174.156 | 3624.5 | 37.207 | 3875.3 | 2.12 | 0.00 | 0/0 |
| fp32/128 | hccl_p2p | 5 | 2.707/2.966/2.966 | 424.1 | 36.340 | 668.9 | 12.07 | 12.07 | 5/40 |
| fp32/128 | host_staging | 5 | 88.447/99.369/99.369 | 516.8 | 37.374 | 777.4 | 10.54 | 10.54 | 5/40 |
| fp32/2048 | hccl_p2p | 5 | 4.342/4.624/4.624 | 6673.2 | 37.934 | 6928.9 | 1.16 | 0.00 | 0/0 |
| fp32/2048 | host_staging | 5 | 308.564/316.095/316.095 | 7184.9 | 37.775 | 7432.7 | 1.09 | 0.00 | 0/0 |
| fp32/32 | hccl_p2p | 5 | 2.897/3.268/3.268 | 119.2 | 38.934 | 361.7 | 22.42 | 22.42 | 5/40 |
| fp32/32 | host_staging | 5 | 78.345/83.424/83.424 | 189.9 | 38.833 | 451.1 | 18.50 | 18.50 | 5/40 |
| fp32/4096 | hccl_p2p | 5 | 5.636/5.845/5.845 | 13521.0 | 41.006 | 13786.7 | 0.58 | 0.00 | 0/0 |
| fp32/4096 | host_staging | 5 | 484.160/490.579/490.579 | 14042.7 | 39.018 | 14305.8 | 0.56 | 0.00 | 0/0 |
| fp32/512 | hccl_p2p | 5 | 3.338/3.413/3.413 | 1676.3 | 36.126 | 1925.7 | 4.18 | 4.18 | 5/40 |
| fp32/512 | host_staging | 5 | 117.480/120.803/120.803 | 1823.8 | 36.435 | 2064.2 | 3.93 | 3.93 | 5/40 |
| fp32/64 | hccl_p2p | 5 | 2.667/4.240/4.240 | 219.1 | 36.520 | 463.9 | 17.43 | 17.43 | 5/40 |
| fp32/64 | host_staging | 5 | 91.145/94.046/94.046 | 306.3 | 38.157 | 572.8 | 14.43 | 14.43 | 5/40 |
| fp32/96 | hccl_p2p | 5 | 2.792/3.382/3.382 | 320.7 | 37.530 | 569.9 | 14.11 | 14.11 | 5/40 |
| fp32/96 | host_staging | 5 | 92.780/95.649/95.649 | 415.4 | 37.700 | 663.4 | 12.25 | 12.25 | 5/40 |
| fp32/mixed | hccl_p2p | 15 | 3.064/4.273/4.273 | 537.1 | 76.342 | 1125.1 | 28.20 | 28.20 | 15/150 |
| fp32/mixed | host_staging | 15 | 106.193/163.576/163.576 | 712.0 | 84.844 | 1266.4 | 24.74 | 24.74 | 15/150 |
| int8_group/1024 | hccl_p2p | 5 | 4.676/5.149/5.149 | 3469.8 | 48.543 | 3742.7 | 2.15 | 0.00 | 0/0 |
| int8_group/1024 | host_staging | 5 | 117.406/129.184/129.184 | 3571.8 | 46.232 | 3870.9 | 2.09 | 0.00 | 0/0 |
| int8_group/128 | hccl_p2p | 5 | 3.692/4.105/4.105 | 438.1 | 38.935 | 709.1 | 11.49 | 11.49 | 5/40 |
| int8_group/128 | host_staging | 5 | 104.285/114.880/114.880 | 616.7 | 39.033 | 875.7 | 9.79 | 9.79 | 5/40 |
| int8_group/2048 | hccl_p2p | 5 | 5.785/6.437/6.437 | 6964.4 | 41.801 | 7240.6 | 1.12 | 0.00 | 0/0 |
| int8_group/2048 | host_staging | 5 | 172.921/236.938/236.938 | 7344.0 | 44.958 | 7615.2 | 1.08 | 0.00 | 0/0 |
| int8_group/32 | hccl_p2p | 5 | 3.407/3.521/3.521 | 113.9 | 39.392 | 383.3 | 21.18 | 21.18 | 5/40 |
| int8_group/32 | host_staging | 5 | 96.118/100.809/100.809 | 209.4 | 39.369 | 474.5 | 17.02 | 17.02 | 5/40 |
| int8_group/4096 | hccl_p2p | 5 | 6.411/6.538/6.538 | 13912.8 | 43.253 | 14194.6 | 0.57 | 0.00 | 0/0 |
| int8_group/4096 | host_staging | 5 | 190.900/197.511/197.511 | 14113.5 | 42.524 | 14387.9 | 0.56 | 0.00 | 0/0 |
| int8_group/512 | hccl_p2p | 5 | 4.231/6.780/6.780 | 1753.2 | 43.305 | 2028.5 | 3.98 | 3.98 | 5/40 |
| int8_group/512 | host_staging | 5 | 116.472/128.498/128.498 | 1854.0 | 46.101 | 2150.4 | 3.78 | 3.78 | 5/40 |
| int8_group/64 | hccl_p2p | 5 | 3.188/3.614/3.614 | 274.4 | 39.194 | 540.6 | 16.13 | 16.13 | 5/40 |
| int8_group/64 | host_staging | 5 | 101.021/112.471/112.471 | 330.3 | 39.300 | 596.8 | 13.73 | 13.73 | 5/40 |
| int8_group/96 | hccl_p2p | 5 | 3.260/3.582/3.582 | 328.2 | 39.464 | 594.9 | 13.53 | 13.53 | 5/40 |
| int8_group/96 | host_staging | 5 | 98.146/101.568/101.568 | 425.0 | 39.202 | 689.5 | 11.70 | 11.70 | 5/40 |
| int8_group/mixed | hccl_p2p | 15 | 3.243/3.954/3.954 | 588.9 | 63.891 | 1093.8 | 28.49 | 28.49 | 15/150 |
| int8_group/mixed | host_staging | 15 | 94.436/102.418/102.418 | 748.5 | 84.827 | 1258.0 | 24.35 | 24.35 | 15/150 |
| int8_head/1024 | hccl_p2p | 5 | 4.412/6.010/6.010 | 3473.9 | 50.430 | 3782.9 | 2.14 | 0.00 | 0/0 |
| int8_head/1024 | host_staging | 5 | 128.131/161.005/161.005 | 3586.2 | 46.971 | 3888.7 | 2.07 | 0.00 | 0/0 |
| int8_head/128 | hccl_p2p | 5 | 2.859/3.000/3.000 | 431.5 | 38.750 | 697.7 | 11.56 | 11.56 | 5/40 |
| int8_head/128 | host_staging | 5 | 96.728/102.558/102.558 | 528.8 | 39.140 | 789.5 | 10.23 | 10.23 | 5/40 |
| int8_head/2048 | hccl_p2p | 5 | 6.140/7.953/7.953 | 6955.6 | 43.484 | 7249.1 | 1.12 | 0.00 | 0/0 |
| int8_head/2048 | host_staging | 5 | 156.777/166.232/166.232 | 7050.4 | 41.271 | 7325.9 | 1.10 | 0.00 | 0/0 |
| int8_head/32 | hccl_p2p | 5 | 3.443/3.934/3.934 | 115.3 | 45.331 | 418.7 | 19.83 | 19.83 | 5/40 |
| int8_head/32 | host_staging | 5 | 100.239/109.019/109.019 | 219.9 | 45.960 | 509.9 | 15.92 | 15.92 | 5/40 |
| int8_head/4096 | hccl_p2p | 5 | 6.650/6.887/6.887 | 14000.6 | 43.745 | 14288.3 | 0.56 | 0.00 | 0/0 |
| int8_head/4096 | host_staging | 5 | 180.694/189.355/189.355 | 15935.0 | 42.190 | 16217.1 | 0.54 | 0.00 | 0/0 |
| int8_head/512 | hccl_p2p | 5 | 3.812/4.160/4.160 | 1769.4 | 45.903 | 2031.4 | 4.06 | 4.06 | 5/40 |
| int8_head/512 | host_staging | 5 | 110.419/118.271/118.271 | 1936.0 | 39.451 | 2198.2 | 3.82 | 3.82 | 5/40 |
| int8_head/64 | hccl_p2p | 5 | 3.446/4.016/4.016 | 218.9 | 41.532 | 500.4 | 16.45 | 16.45 | 5/40 |
| int8_head/64 | host_staging | 5 | 98.320/104.148/104.148 | 342.5 | 40.303 | 623.3 | 13.73 | 13.73 | 5/40 |
| int8_head/96 | hccl_p2p | 5 | 3.006/3.493/3.493 | 325.0 | 37.502 | 583.1 | 13.88 | 13.88 | 5/40 |
| int8_head/96 | host_staging | 5 | 92.446/101.209/101.209 | 419.7 | 38.436 | 679.2 | 11.86 | 11.86 | 5/40 |
| int8_head/mixed | hccl_p2p | 15 | 3.732/4.434/4.434 | 573.2 | 81.617 | 1161.4 | 27.61 | 27.61 | 15/150 |
| int8_head/mixed | host_staging | 15 | 107.341/138.075/138.075 | 707.1 | 79.549 | 1218.1 | 24.84 | 24.84 | 15/150 |

## Cancellation / Fault

- cancellation: {'stages': ['after_pack_before_receive', 'after_restore_before_ack', 'during_transfer'], 'trials': 9}
- fault injection: {'stages': ['after_source_pack', 'after_target_restore', 'during_transfer'], 'negative': 9}

## Topology

- topology-1p1d.json: np=1, devices=2, trials=3
- topology-1p2d.json: np=1, devices=3, trials=3
- topology-2p1d.json: np=2, devices=3, trials=3
- topology-2p2d.json: np=2, devices=4, trials=3


## 当前分支更新

当前正式证据绑定源码 `3d06ce628cb0f3061fd08c7469af3e8601f589cd`。性能表只使用五轮 `warmup=false` formal groups；两轮 warmup 已从所有 aggregate 排除。碎片化恢复真机证据见 `fragmentation.json`，协议级通信 timing 见 `communication-profile.json`。
