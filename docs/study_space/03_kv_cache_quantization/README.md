# KV Cache 量化学习笔记

[返回学习空间](../README.md)

## 学习目标

- [ ] 理解 KV 的存储布局、容量和读写过程。
- [ ] 理解 INT8、FP8、scale、舍入与饱和的含义。
- [ ] 区分 per-token、per-head、per-group 等量化粒度。
- [ ] 区分缓存分配量、活跃状态、临时缓冲和峰值设备内存。
- [ ] 理解量化质量验证，以及存储收益与执行收益的区别。

## 参考资料

| 资料名称与链接 | 阅读日期/版本 | 解决的问题 | 对应笔记 |
| --- | --- | --- | --- |
| 待补充 | — | — | — |

## 仓库阅读入口

- [量化实验说明](../../new_job/kv_cache_quant/README.md)
- [TensorKVCache](../../../minideepinfer/tensor_cache.py)
- [GroupQuantizedCache](../../../minideepinfer/kv_group.py)
- [基础量化对照](../../../minideepinfer/benchmark_kv_quant.py)
- [上下文长度扫描](../../../minideepinfer/benchmark_kv_long.py)
- [相关开发建议](../../GPT_suggestions/03_kv_cache_quantization/2026-12-07_01.md)

## 我的理解与推导

待记录。可以用一组小数手算量化、反量化、误差，以及包含 scale 的存储字节数。

## 源码阅读记录

| 日期 / commit | 文件与函数 | dtype、shape、scale 与读写路径 | 我的理解 / 疑问 |
| --- | --- | --- | --- |
| 待补充 | — | — | — |

## 实验记录

记录模型、计算精度、缓存格式、量化粒度、上下文长度、语料、误差与内存/耗时。

## 待解决的问题

- INT8 和 FP8 的数值表示有什么区别？硬件支持要验证哪些环节？
- scale 的粒度为什么会影响精度和存储开销？
- KV 压缩比为什么不等于整个模型或整卡内存的压缩比？
- 恢复成高精度再计算时，会产生哪些临时内存和执行开销？
- 怎样在相同 token 前缀上比较误差，并独立评估自由生成质量？

## 我的笔记索引

待补充，可按 `YYYY-MM-DD_主题.md` 新建专题。
