# 从 TorchTurbo 的 FSDP2 实现迁移 MegaMoE

主参考为 [TorchTurbo PR #72](https://github.com/inclusionAI/TorchTurbo/pull/72)，核对时仍在评审、尚未合入。下列代码固定在贡献者 `zongshuai1/TorchTurbo` 的提交 `c0192d3fb147d4e3616e6b371085a69fc296dcdc`。用同一提交比对模型、算子和测试。目标框架的配置、并行组及参数归属以实际工程为准。

## 按一次前向读取

| 公开代码 | 源仓行为 | 迁移决策 |
| --- | --- | --- |
| [engine/config.py](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/src/torchturbo/engine/config.py) · `MegaMoEConfig` | `engine_config.moe.mega_moe.enable` 控制开启。普通融合路径用 `expert_balance=null`。 | 该版要求 alltoall 配置，且不能同时启用 virtual_expert_load_balance。核对 EP、精度、激活、虚拟专家和微调限制。 |
| [moe_layer.py](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/src/torchturbo/models/modules/moe/moe_layer.py#L111-L173) · `MoELayer` | 构造时选择 `MegaMoeGMM` 并跳过 dispatcher。前向保留 router，传入原输入、概率和专家编号，另加共享分支并返回 logits。 | 找到目标 router 后、首次 dispatch 前的分支点。确保融合已覆盖的分发与合并只执行一次，共享专家、辅助损失仍按原约定处理。 |
| [experts.py](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/src/torchturbo/models/modules/moe/experts.py#L277-L318) · `MegaMoeGMM.forward` | 继承原专家模块，在前向中取得当步 FC1、FC2 权重，按本地专家维度创建视图并调用 `ops.mega_moe`。 | 核对 FSDP 还原时机、矩阵方向、门控拼接顺序和优化器参数身份。不能跨步缓存权重视图。 |
| [NPU provider](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/src/torchturbo/ops/providers/npu/mega_moe.py#L30-L121) · `HmcMegaMoe`、`_HmcExpertCall` | 按并行组、几何与激活等复用执行器，每次传入实际权重与路由。该版在 FC2 前乘概率。 | 按目标原生算式比对概率位置、裁剪及类型转换。保留被选中但权重为零的项。后端不支持原语义时报告差异。 |
| [HyperMulticore 模块](https://github.com/mindspore-ai/hyper-multicore/blob/2ebbd58db1bdfc57012664342e118b24ad0ea082/hyper_multicore/modules/mega_moe/module.py#L475-L507) · `MegaMoeExperts.forward` | 该依赖提交由 [PR 配套构建说明](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/docs/runs/README_NPU.md#L305-L359) 指定。 | 核对全局专家 ID、[tokens, top_k] 权重和还原后的局部专家参数。BF16 支持 EIO 与 EOI 布局，首次调用确定布局，EOI 要求连续。此例针对 Ascend A3、BF16、SwiGLU、EP 大于 1 的全参数训练，其他环境需独立验证。 |

## 迁移测试

- [算子分发测试](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/tests/ops/test_mega_moe_dispatch.py) 的 `test_dispatch_keeps_live_weights_and_reuses_executor` 适合检查参数更新后是否读取新值。再迁移共享分支、空输入、整数路由和不兼容包的用例。模拟执行器无法验证设备算子精度。
- [分布式对照测试](https://github.com/zongshuai1/TorchTurbo/blob/c0192d3fb147d4e3616e6b371085a69fc296dcdc/tests/models/test_mega_moe_distributed.py) 的 `test_mega_moe_matches_native_expert_parallel` 对齐原生与融合输出、输入梯度及具名参数梯度。若目标框架将专家梯度在副本组上平均，先统一归约语义，再按目标精度标准比较。

## 何时参考另一条实现

只有需要对照独立 MoonEP 接口时，再看已关闭且未合入的 [PR #19](https://github.com/inclusionAI/TorchTurbo/pull/19) 中 [MegaMoeBackend](https://github.com/zongshuai1/TorchTurbo/blob/e694c629ed5dc16c409031189ca33da3a383d970/src/torchturbo/optimizations/mega_moe/backend.py)。该版通过两个开关选择后端。不要将其 `enable_moonep` 等同于 #72 的 `hot_replica`，或直接拼接两版参数与依赖。
