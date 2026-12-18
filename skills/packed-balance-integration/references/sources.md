# 从 TorchTurbo 迁移 Packed Balance

先读 [TorchTurbo PR #20](https://github.com/inclusionAI/TorchTurbo/pull/20) 和[完整差异](https://github.com/inclusionAI/TorchTurbo/pull/20/files)。该 PR 已关闭、未合并。以下链接固定在 PR 提交 `a63326bdaf99fb374f2c704ef9ff16e11198cc43`，不要假定主干或已发行版本提供这些接口。

## 按调用顺序读代码

| 公共源码 | 读取位置 | 映射到目标工程 |
| --- | --- | --- |
| [core.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/src/torchturbo/engine/core.py#L844-L923) | `TorchTurboEngine.create_dataloader` | 先找训练集最后一次分片的位置。参考实现只在显式配置全局批量、数据并行度大于 1、缓存受支持时包装采样器。目标侧以实际参数更新边界为准，检查下游是否又分片或打乱。 |
| [core.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/src/torchturbo/engine/core.py#L42-L129) | `DPBlockDistributedSampler.__iter__` | 对照种子、epoch、补齐与丢尾。一个更新窗口内每个逻辑 DP 分片取 `rank_block = 累积步数 × 每微批索引数`。同一分片的序列并行副本须拿到相同顺序。 |
| [packed_workload.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/src/torchturbo/engine/packed_workload.py#L17-L78) | `supports_packed_costs`、`packed_costs`、`PackedCost.score` | 沿最终索引还原子集、拼接和重复样本。该版按 `packed_idx` 读取缓存的 `lengths`，用 64 对齐的各段长度之和加上长度平方和除以打包容量估算代价。目标侧核实段长来源与算子粒度，不能从普通二值 mask 推测段边界。 |
| [packed_workload.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/src/torchturbo/engine/packed_workload.py#L108-L137) | `PackedWorkloadSampler.set_epoch`、`__iter__` | 参考实现复制基础采样器并重放所有 DP 流，按更新窗口调用 `balance_step`，只发出本地分片。目标流若不可重放，改从完整窗口生成共享计划。无法确定窗口时统一沿用原路径。 |
| [packed_workload.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/src/torchturbo/engine/packed_workload.py#L81-L105) | `balance_step` | 优先复用完整微批分组与分轮分配逻辑。按代价降序排列微批，每轮给累计负载低的分片分配较重的微批。源实现同分时按索引元组排序，随附示例同分时保留输入顺序。所有分片必须采用同一种规则。 |

## 迁移验收

1. 对照 [test_packed_workload.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/tests/engine/test_packed_workload.py#L26-L110) 的 `test_automatic_dataloader_selection` 和 `test_batch_membership_and_sp`。逐次更新比较原始与开启路径的完整微批多重集、批内顺序、重复次数和副本一致性。增加目标框架中断恢复后下一窗口的对照。
2. 参考同文件的 `test_optimizer_update_equivalence`。该用例覆盖单进程线性层的一次 SGD 更新。目标训练另查随机增强、损失归一化、梯度同步和更新后权重。
3. `test_wave_cost_floor` 比较各轮最大估算代价之和。[packed_workload_benchmark.py](https://github.com/inclusionAI/TorchTurbo/blob/a63326bdaf99fb374f2c704ef9ff16e11198cc43/tests/performance/packed_workload_benchmark.py#L15-L31) 的 `measure` 统计整轮采样的 CPU 时间。训练收益须在目标框架单独实测。

## 参考 PR #84 防止最大累计负载升高

两分片微批代价为 `(8,6,2)` 和 `(5,4,7)` 时，#20 重排得到 `(8,5,4)` 和 `(7,6,2)`。各轮最大代价之和从 21 降到 18，但分片最大累计代价从 16 升到 17。若以最大累计代价为目标，所有分片应统一保留原分配。

[PR #84](https://github.com/inclusionAI/TorchTurbo/pull/84) 核验时仍开放、未合并。可参考 [dp_rebalance.py](https://github.com/inclusionAI/TorchTurbo/blob/6072f96f3da799ab0d66ff31accc20f275a4b2bb/src/torchturbo/engine/dp_rebalance.py#L856-L1021) 中 `StepRebalancePlanner._window_metrics` 与 `_assign` 的分配前后比较和回退。该版本的 `__call__` 还可调用 `repack_window` 重组段，可能改变原有 pack。要求保留微批组合时仅借用分配与回退逻辑，不开启重打包，不混用两个提交的配置项。

## 合入记录

修改前写明源文件与符号、目标文件与符号、可直接复用的部分、接口差异和对应测试。已有完整源仓时，可向 `scripts/review.py` 追加 `--provider "$SOURCE" --api balance_step` 辅助定位。复用源码前核对许可证与依赖。若固定链接失效，从公开 PR 重新核实提交和调用链，记录差异。没有可查证的公开实现时只报告目标接入点和证据缺口，不凭示例补造源仓接口。
