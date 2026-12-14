# Faster CosyVoice 前端显存从 30 GB 涨到 45 GB，怎么定位？

[Issue #3](https://github.com/yuekaizhang/faster-cosyvoice/issues/3) · [PR #5 显存诊断和 Flow 位置卷积优化](https://github.com/yuekaizhang/faster-cosyvoice/pull/5)

48 GB 的 RTX 5880 连续运行约一周，显存从约 30 GB 涨到 45 GB。每次跳涨几 GB，增长集中在 front 进程，合成仍然正常。**仅凭这条曲线还不能确认有显存泄漏。** 我们需要找出哪类请求触发了大额分配，以及请求结束后显存由谁持有。

## 先提供哪些信息？

**第一轮只需填下面的模板。** 有监控的话，请附同一次跳涨前后各 5 分钟及流量回落后的曲线。无需重启生产服务，也无需在接近满载的卡上做压力测试。请隐去密钥、内网地址和用户信息，不需要原始文本或音频。

```text
代码 commit 或镜像版本、启动命令（脱敏）、是否自行封装 WebSocket 或修改 worker：
驱动、PyTorch、vLLM、FlashInfer 版本，是否开启 MPS、同卡实例数：
30 → 45 GB 是整卡还是单个 PID？front 和 EngineCore 各涨了多少？PID 是否变化：
一次跳涨的时间和时区，跳涨前、跳涨后、空闲几分钟后的显存：
平时和当时的并发、最长生成音频秒数、参考音频秒数：
固定注册音色复用，还是每次传 ref_audio？是否有并发注册：
是否出现 hit max_tokens、超时、断连、OOM 或延迟升高：
```

如果没有监控，可以在看得到 GPU 进程的主机上执行以下命令。每 30 秒记录一次，按 Ctrl+C 停止采集。分享相关时间段即可。

```bash
while true; do
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
    sleep 30
done 2>&1 | tee -a fcv-gpu-memory.log
```

容器内外的 PID 可能不同。开启 MPS 后，部分监控工具会把多个客户端的用量归到 MPS server。若无法区分，请注明。可以同时提供服务日志中的 `request_done`、`hit max_tokens` 和 `hift stream graph captured` 记录。长请求可能在显存跳涨之后才完成。

## 怎么用 PR #5 采集更详细的数据？

在测试实例或下一次灰度部署中，使用 [PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5) 的代码，在原启动命令末尾追加 `--log-gpu-memory`。保留原来的模型、batch 和 CUDA Graph 参数。该开关默认关闭，开启后会在每个成功的 Token2Wav 批次结束时读取 PyTorch 统计，建议同时观察服务延迟。

如需在独立目录验证，可在现有仓库根目录执行以下命令。使用原有依赖环境和模型路径，确认服务加载的是新目录下的代码。

```bash
git fetch origin refs/pull/5/head
git worktree add --detach ../fcv-issue3-test FETCH_HEAD
cd ../fcv-issue3-test
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
faster-cosyvoice-server --help | grep -- --log-gpu-memory
```

如果模型使用相对路径，请将原命令中的模型路径改为绝对路径。启动后搜索日志中的 `gpu_memory`。**已有生产服务无需另起 Python 进程读取 PyTorch 统计**，另一个进程看不到原服务的分配器。

- `periodic` 在 worker 启动时和之后每 60 秒记录一次，空闲时也会记录。第一条在合成预热前，比较时请选预热完成后的空闲记录。
- `jump` 在相邻成功批次之间，预留显存或已分配显存的历史峰值增加至少 512 MiB 时记录。首次比较以启动采样为准。缓慢累积的增长请看 `periodic`。
- 日志记录 PID、设备、Unix 时间和数值，不采集文本或音频，也不会清理缓存或重置峰值。请提供跳涨前后的几条 `periodic` 和中间的 `jump`。

| 字段 | 含义 |
| --- | --- |
| `allocated_mib` | 采样时 PyTorch 活跃分配占用的显存 |
| `reserved_mib` | PyTorch 分配器管理的总显存，含活跃分配和缓存 |
| `peak_allocated_mib` | 自进程启动或上次重置以来的分配峰值，包含启动和预热 |
| `inactive_split_mib` | 原生分配器中已拆分、暂时无法整体归还的空闲块。其他分配器下可能无参考意义 |
| `flow_graph_count`、`hift_graph_count` | 当前缓存的 Flow 和 HiFT CUDA Graph 数量 |
| `reserved_delta_mib`、`peak_delta_mib` | 跳涨记录中，预留显存和历史峰值相对上一个批次的变化 |
| `batch_size`、`finalize_count` | 本次实际合批的请求数、其中的末块数 |
| `mel_lengths`、`max_mel_length`、`hift_lengths` | 各请求含参考音频的 Flow 长度、批内最大值、仅生成部分的 HiFT 长度，单位为 Mel 帧，每秒 50 帧。未计入 graph 补齐 |

这些指标只覆盖 front 进程在 Token2Wav 所在设备上的 PyTorch 分配。每条 `jump` 记录的是这段时间内最后完成的批次，并发处理参考音频也可能影响数值。**不能把历史峰值当作单个请求的峰值，也不能凭一条日志认定哪个算子触发了增长。**

## 怎么判断显存为什么没降下来？

优先比较同一 PID、相同负载、预热后且请求已完成的几个时间点。

| 观察结果 | 优先验证 | 对应措施 |
| --- | --- | --- |
| allocated 回落，reserved 上涨后趋稳 | 大额临时分配后，PyTorch 留下了可复用的缓存 | 重放同样请求看能否复用，降低单次峰值 |
| allocated 回落，reserved 和 inactive_split 持续增长 | 变化的 batch 和长度造成碎片化 | 在原生分配器上单独对照 `expandable_segments:True`，减少大块临时分配 |
| 显存上升同时 graph 数增加，覆盖常用长度后稳定 | 首次命中 bucket 后捕获 CUDA Graph | 预热常用 bucket，减少不必要的 bucket，核算预热后余量 |
| 相同负载多轮后，空闲 allocated 仍上涨，graph 数不变 | 常驻缓存、未释放的 GPU 张量或请求状态 | 对照正常完成与客户端取消，检查 session、future、异常回溯及自定义封装的引用 |
| allocated 和 reserved 都稳定，进程或整卡显存仍涨 | 进程归属、MPS 或 PyTorch 分配器外的显存 | 先对齐设备和 PID，再排查其他进程、库工作区、TensorRT 上下文和直接 CUDA 分配 |

如果图上只有整卡显存，先分离 EngineCore、front 和同卡其他进程。调整 `--gpu-memory-utilization` 主要改变 vLLM 的预算，不能直接限制 front 的临时显存。

## 哪些操作可能一次申请几 GB？

### 1. Flow 的位置卷积为什么值得先看？

FlashInfer Flow 在进入 packed attention 前，位置卷积仍然按批内最长序列补齐。原实现将卷积窗口展开后一次性做矩阵乘法。FP16 下，单层展开张量的理论大小约为：

```text
2（CFG）× 实际请求数 × 批内最大 Mel 帧数 × 1024 通道 × 31 个卷积位置 × 2 字节
```

| 实际请求数 | 最长 Flow 输入 | 原实现单个展开张量 |
| ---: | ---: | ---: |
| 1 | 512 帧，约 10 秒 | 62 MiB |
| 4 | 1024 帧，约 20 秒 | 496 MiB |
| 8 | 2048 帧，约 41 秒 | 1.94 GiB |
| 8 | 4096 帧，约 82 秒 | 3.88 GiB |

即使其余请求很短，一条长请求也会放大整个批次。原实现的两层卷积还可能短暂同时持有两份展开张量。这些数字是理论估算，不能直接解释累计增长的 15 GB。

[PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5) 先保留完整的左侧上下文，再沿时间维分块展开，矩阵乘法完成后释放当前块。**每个展开张量以 256 MiB 为目标，最小处理一帧。** 这一优化默认生效，独立于日志开关。整个模型及其他临时张量仍会占用额外显存。需要用相同负载实测显存和延迟。

### 2. 单并发也涨，应该查什么？

HiFT 每个 chunk 都会处理当前累计的生成 Mel。长音频可能增加上采样、卷积和 FFT 的中间张量及工作区。默认 HiFT graph 最大覆盖 512 帧，约 10.24 秒。末块和超过最大 bucket 的输入走原始推理路径。

对照单并发的短音频和长音频，观察 `hift_lengths`、`finalize_count` 与跳涨的关系。必要时在测试环境分别测 Flow 和 HiFT 的分配峰值。若确认与超长生成有关，可先分句或限制异常生成长度。改为有限历史窗口需要另做音频一致性验证。

### 3. CUDA Graph、FlashInfer 和音色缓存会一直增长吗？

- 开启默认流式 graph 后，Flow 和 HiFT 各有 6 个 bucket，首次命中才捕获。Flow 的不同捕获使用独立池，HiFT 共享池。两者数量稳定后，新增捕获很难解释后续反复跳涨。
- FlashInfer 默认保留 4 个 runner 和最多 64 份 packed 布局。缓存条目有上限，掩码和工作区大小仍可能随长度变化。如怀疑这一项，可以固定长度后重复运行，观察空闲值是否稳定。
- 已注册音色的特征和说话人向量保存在 CPU。若每次上传不同参考音频，S3Tokenizer 或可选的 TensorRT speaker encoder 仍会在前端执行。对照复用已注册音色与动态参考音频。差异明显时，再分别限制并发注册和检查线程、执行上下文复用。

## 有测试实例，怎么做对照实验？

先跑基线，再按观察结果选一两组即可。每次只改一个因素。固定请求顺序、音色、并发和预热方式，每组在同一进程内重复 2～3 轮。记录每轮峰值、全部请求结束并空闲 2 分钟后的 allocated 和 reserved、首包延迟及吞吐。**不要在已用 45 GB 的生产卡上额外启动测试实例。**

| 想验证的问题 | 对照方法 |
| --- | --- |
| 普通固定请求是否也会累积 | 固定短文本、音色和并发重复多轮，观察各轮空闲值 |
| 分块是否降低峰值 | 对比 [仅加诊断的 d816048](https://github.com/yuekaizhang/faster-cosyvoice/commit/d816048755d8a9fa6efd65461d6a09fd95232443) 与 [增加分块的 4429f73](https://github.com/yuekaizhang/faster-cosyvoice/commit/4429f73d2eaea57118477c54c139e1f9e8f8d07d)，两边都开日志，重放相同的长短混合请求 |
| 大批次是否放大峰值 | packed 模式下将 `--token2wav-batch-size 8` 降为 `4`。实际批次从未超过 4 时跳过 |
| 是否和碎片化有关 | 恢复基线，确认分配器支持后，在测试进程启动前增加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，保留已有的其他分配器设置 |
| 是否和 graph 捕获有关 | 恢复基线，移除 `--streaming-cuda-graph` 及显式指定的 Flow 和 vocoder graph bucket 参数 |
| 是否和参考音频处理有关 | 固定合成文本和并发，对照已注册音色复用与动态参考音频。反复传同一份音频可能命中缓存 |

上述两个提交均基于 `f1049c5`，未合入独立的 [RoPE 修复 PR #4](https://github.com/yuekaizhang/faster-cosyvoice/pull/4)。对照时请让参考和生成音频合计保持在 4096 Mel 帧以内，避免触发另一处已知越界风险。无需逼近该上限即可测试分块。

## 需要定期 empty_cache 吗？

建议先保留现场。若有可控的测试实例，可在全部请求完成后，在 **front 进程内** 依次记录初始值、调用 `gc.collect()` 后的值、调用 `torch.cuda.empty_cache()` 后的值。

- 回收 Python 对象后 allocated 明显下降，优先查循环引用和延迟回收。
- 清缓存后 reserved 明显下降，说明先前有可归还的缓存。频繁清空会改变复用和延迟，建议不要放进每次请求。
- 清缓存后仍然很高，结合 allocated、inactive_split 和 graph 数判断。单凭没有下降无法认定泄漏。

若相同负载下空闲 allocated 逐轮上涨，可在短时间的测试复现中使用 PyTorch Memory Snapshot 比较仍存活的分配和调用栈。快照可能含路径和栈信息，请先在本地检查，无需公开上传。

指标说明见 [PyTorch CUDA 显存管理](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management)、[PyTorch Memory Snapshot](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) 和 [NVIDIA MPS 进程归属说明](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)。
