# 从公开训练框架迁移 MoonEP

主参考是 TorchTurbo 的 [PR #60](https://github.com/inclusionAI/TorchTurbo/pull/60) 和 [PR #106](https://github.com/inclusionAI/TorchTurbo/pull/106)，均已合入。下文固定在 #106 合并提交 `7332826ac68d9be872803487bb505c6c69b30094`，包含权重和梯度存储以及规划索引的调整。先确认目标框架的设备、并行方式、分发器和参数归属。

## 先核对 MoonEP 原始接口

[MoonshotAI/MoonEP 的 Buffer](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/api.py) 分别提供 `dispatch`、`prefetch_weight`、`combine` 和 `reduce_grad`。对照 [test_e2e](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/tests/test_e2e.py#L195-L270) 追踪计划快照与异步事件，再读 [test_grad_reduce](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/tests/test_grad_reduce.py) 的空计划、多来源和重复执行用例。CUDA 目标可从这套接口开始。昇腾目标对照下方框架实现迁移相同语义，CUDA API 不能直接代替该 PR 依赖的 NPU 组件。

## 从执行入口追到梯度归还

| 主干代码 | 在目标框架中定位并核对 |
| --- | --- |
| [MoEConfig](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/engine/config.py#L480-L506) 和 [MoELayer](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/models/modules/moe/moe_layer.py#L140-L221) | 该提交要求 `engine_config.moe.token_dispatcher=flex` 才能启用 `virtual_expert_load_balance`。沿 `bind_experts` 找到原专家模块。保留路由概率、共享专家、辅助损失和参数归属。 |
| [token_dispatcher.py](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/models/modules/moe/token_dispatcher.py#L411-L531) · `_VirtualExpertHybridEPManager` | 从 `setup_metadata` 跟到 dispatch 和 combine，核对哪些 ID 变为虚拟槽、何时等待规划完成，以及谁还原输出。避免重复通信。 |
| [virtual_expert_load_balancer.py](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/models/modules/moe/virtual_expert_load_balancer.py#L521-L685) · `VirtualExpertLoadBalancer` | 从 `plan_dispatch` 跟到 `_start_weight_push` 和 `_wait_weight_push`。在 `finalize_layer_output` 看到每次调用的计划如何交给反向。核对重算、`_start_backward`、`_start_grad_reduce` 和 `_finish_grad_reduce` 的顺序。每份副本梯度仅归还一次。 |
| [规划](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/ops/providers/npu/plan_virtual_expert_routes.py)、[权重交换](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/ops/providers/npu/virtual_expert_weight_exchange.py)、[梯度归还](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/src/torchturbo/ops/providers/npu/virtual_expert_grad_reduce.py) | 检查 NPU provider 的 `available` 与 `__call__`，追到目标运行时对应接口。确认 SHMEM 资源、索引类型、权重可见时机及梯度累加精度。没有配套运行时不能声称设备路径可执行。 |

## 对照其他框架

[PR #60](https://github.com/inclusionAI/TorchTurbo/pull/60) 标明了 [NVIDIA Megatron-LM 的原实现](https://github.com/NVIDIA/Megatron-LM/blob/928ce7ce256b734f00f1c81ddd3a8958d6b61ebf/megatron/core/transformer/moe/virtual_expert_load_balancer.py#L596-L960)。对照两边同名的 `VirtualExpertLoadBalancer` 和 `bind_experts`，拆分公共调度逻辑和框架特有的权重、梯度桥接。Megatron 目标优先检查已有能力，FSDP2 则重点看 TorchTurbo 的 `_FSDPWeightBridge`，不能照搬参数存储方式。

## 迁移测试

先读 [训练对照用例](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/tests/models/moonep_training_reference.py) 的 `check_joint_backward`、`check_gradient_accumulation`。再读 [NPU 分布式测试](https://github.com/inclusionAI/TorchTurbo/blob/7332826ac68d9be872803487bb505c6c69b30094/tests/models/test_moonep_distributed_training_npu.py)，迁移热点切换、检查点重算与梯度累积断言。固定输入与权重，按[验收指南](integration.md)补做均衡负载、空参与者、连续两次更新和未触发迁移的情况。报告规划是否生效及设备测试是否跳过。

## 联合后端仅作对照

已关闭且未合入的 [PR #19](https://github.com/inclusionAI/TorchTurbo/pull/19) 使用 `enable_mega_moe` 和 `enable_moonep` 两项独立开关。两项均开启时，读 [backend.py](https://github.com/zongshuai1/TorchTurbo/blob/e694c629ed5dc16c409031189ca33da3a383d970/src/torchturbo/optimizations/mega_moe/backend.py) 的 `MegaMoeBackend._executor` 如何注入 [megamoe_provider.py](https://github.com/zongshuai1/TorchTurbo/blob/e694c629ed5dc16c409031189ca33da3a383d970/src/torchturbo/optimizations/moonep/megamoe_provider.py) 的 `build_official_placement` 和 `OfficialTransferBackend`。核对目标执行器是否接受对应的规划、预取、梯度归还接口。融合执行器已处理的分发、合并和归还只执行一次。此路径需要另行核对 `npu_patch` 与 `hyper_multicore.moonep`，不要混入主干 flex 配置或假设公开安装包支持这些接口。
