# Faster CosyVoice 显存阶梯式增长的原因、排查思路与解决方案

相关讨论见 [Issue #3](https://github.com/yuekaizhang/faster-cosyvoice/issues/3)，对应的诊断和优化代码见 [PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5)。

## 一、目前已知的现象

- GPU 为 RTX 5880，48 GB 显存。
- 生产环境连续运行约一周，显存从 30 GB 增长到 45 GB。
- 显存呈阶梯式增长，每次突然增加好几 GB。
- 增长集中在 front 进程。
- 目前服务运行正常，尚未报告 OOM。

现在还不能直接认定是显存泄漏，也不能简单归因于 PyTorch 的缓存机制。首先要搞清楚两个问题。

1. **什么操作触发了这几 GB 的显存分配？**
2. **为什么请求结束后，这些显存没有释放？**

这两件事可能有不同的原因。例如，长音频触发了大额临时显存分配，随后 PyTorch allocator 保留了这部分显存。

## 二、可能的原因

下面按目前的怀疑程度排序。排序依据是现象和 [原实现 f1049c5](https://github.com/yuekaizhang/faster-cosyvoice/tree/f1049c5) 的代码，尚未拿到生产环境跳涨时的分配器统计。

| 排名 | 可能原因 | 怀疑程度 | 能否解释阶梯式增长 |
|---|---|---|---|
| 1 | 动态 shape 导致 PyTorch 显存缓存和碎片化 | 很高 | 能 |
| 2 | Flow 的 im2col 临时张量过大 | 很高 | 能，属于触发因素 |
| 3 | HiFT 长音频推理及 cuDNN workspace | 高 | 能 |
| 4 | CUDA Graph 延迟 capture | 中 | 能，但默认 bucket 数量有限 |
| 5 | 多线程 CUDA workspace 或其他非 PyTorch 显存分配 | 中 | 能 |
| 6 | 请求结束后 GPU Tensor 未释放 | 中低 | 可能 |
| 7 | FlashInfer 内部缓存不断增长 | 较低 | 部分可能 |
| 8 | 注册音色缓存 | 很低 | 很难直接解释 |

### 原因 1：PyTorch 显存缓存和碎片化

这是我目前最怀疑的原因。TTS 服务的输入长度、生成长度和并发量都在动态变化，很容易产生大量不同大小的显存分配。

假设生产服务经历了以下过程。下表是示意数据，只看 front 进程在请求结束后的状态。

| 时间 | 发生的事情 | 活跃分配 | PyTorch 保留显存 |
|---|---|---:|---:|
| 启动 | 模型加载完成 | 4 GB | 5 GB |
| 第一天 | 常规请求 | 4 GB | 7 GB |
| 第二天 | 首次遇到长音频 | 4 GB | 10 GB |
| 第四天 | 长音频叠加高并发 | 4 GB | 15 GB |
| 第七天 | 出现更大的 batch shape | 4 GB | 20 GB |

PyTorch 会缓存已经释放的显存供后续使用。如果遇到更大的连续显存需求，已有空闲块无法满足，就可能再次申请新的显存块。即使每次请求结束后活跃分配都回到 4 GB，`nvidia-smi` 看到的进程占用仍可能阶梯式增长。

#### 怎么确定？

在 front 进程内，对 Token2Wav 所在的 GPU 记录以下指标。

```python
stats = torch.cuda.memory_stats(device)
allocated = torch.cuda.memory_allocated(device)
reserved = torch.cuda.memory_reserved(device)
peak = torch.cuda.max_memory_allocated(device)
inactive_split = stats.get("inactive_split_bytes.all.current", 0)
```

如果业务空闲时 `allocated` 基本不变，但 `reserved` 持续上涨，优先查缓存。若使用原生分配器，且 `inactive_split` 也持续增加，碎片化的可能性就更大。只看 `reserved - allocated` 的差值无法区分可复用缓存和碎片。

#### 怎么解决？

如果使用原生分配器，可以在测试实例启动前单独尝试以下选项，保留其他已有配置。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

这个选项针对动态 batch size 等分配大小经常变化的场景。比较同一负载下的空闲显存、峰值和延迟，再决定是否启用。

代码侧还可以减少不同尺寸的临时分配，限制单次推理的最大显存需求，把长度接近的请求放在一起。必要时在服务空闲阶段有条件地归还缓存。

参考 [PyTorch CUDA Memory Management](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management)。

### 原因 2：Flow 的 im2col 实现产生了超大临时张量

这是看完代码之后，我认为最值得我们自己优化的地方。

为了加速位置卷积，原来的 [`_conv_pos_forward`](https://github.com/yuekaizhang/faster-cosyvoice/blob/f1049c5/faster_cosyvoice/token2wav/flashinfer_dit.py#L615-L655) 使用了下面的实现。

```python
windows = (
    padded.view(...)
    .unfold(3, kernel_size, 1)
    .permute(1, 0, 3, 4, 2)
    .reshape(...)
)

output = torch.bmm(windows, transposed_weight)
```

卷积核宽度为 31。`unfold` 和 `permute` 创建视图，最后的 `reshape` 为矩阵乘法排布数据时会将输入展开约 31 倍。结合 CFG、FP16 和模型维度，单个 `windows` 张量的理论大小为：

```text
2（CFG）× 实际 batch size × 批内最大 Mel 长度 × 1024 通道 × 31 × 2 字节
```

| Batch size | 10 秒 | 20 秒 | 40 秒 | 80 秒 |
|---:|---:|---:|---:|---:|
| 1 | 61 MiB | 121 MiB | 242 MiB | 484 MiB |
| 2 | 121 MiB | 242 MiB | 484 MiB | 969 MiB |
| 4 | 242 MiB | 484 MiB | 969 MiB | 1.89 GiB |
| 8 | 484 MiB | 969 MiB | 1.89 GiB | 3.78 GiB |

时长包含参考音频和已生成音频，按每秒 50 个 Mel 帧计算。表中的数字为理论估算，尚未通过 GPU 实测。

更关键的是，这个位置卷积有两层。第二层创建 `windows` 时，第一层的临时张量可能还没释放。默认最大 batch size 为 8，虽然 attention 使用了 packed 布局，但进入位置卷积时仍然有 padding。

例如，一个 batch 中有七条 5 秒的请求和一条 80 秒的请求，位置卷积仍然会按照八条 80 秒的输入分配显存。**仅这个地方，原实现理论上就可能产生超过 7 GiB 的瞬时临时显存需求。**

这能够解释为什么会突然涨好几个 GB。至于这些显存为什么留在进程中，需要结合原因 1 进一步判断。

#### 怎么确定？

每次显存出现新峰值时，记录实际 Token2Wav batch size、每条请求的 Mel 长度、最大 padded Mel 长度，以及 Flow 推理前后的分配峰值。

在相同的长短混合请求下，将 `--token2wav-batch-size` 依次设为 8、4、2，观察实际合批大小与显存峰值是否一起下降。若实际批次一直只有一两条，降低上限无法验证这个假设。

#### 怎么解决？

1. 在每次 `torch.bmm` 后及时 `del windows`，避免两层大张量同时存活。
2. 对 im2col 分块计算，限制单个临时张量的大小。
3. 给 scheduler 增加 `batch_size × max_mel_length` 的预算限制。当前只限制请求数量，8 条短请求和 8 条长请求的显存需求相差很大。

[PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5) 已实现前两项。先在完整输入上创建滑动窗口视图，保留分块边界的左侧上下文，再沿时间维分块展开。单个展开张量以 256 MiB 为目标，最少处理一帧。这个数值只约束该临时张量。第三项属于后续优化建议。

### 原因 3：HiFT 长音频推理

[Token2Wav 的 `_finish_chunk`](https://github.com/yuekaizhang/faster-cosyvoice/blob/f1049c5/faster_cosyvoice/token2wav/token2wav.py#L188-L200) 中有这样一段代码。

```python
if session.mel_cache is not None:
    mel = torch.cat([session.mel_cache, mel], dim=2)

session.mel_cache = mel

speech, _ = self.hift.inference(
    speech_feat=mel,
    finalize=plan.finalize,
)
```

这意味着每次生成新 chunk 时，HiFT 都会重新处理之前的全部 Mel。例如，假设累计生成音频从 1 秒增加到 3 秒、5 秒，最后达到 80 秒，HiFT 各次处理的输入也会增长到 1 秒、3 秒、5 秒，最后一次处理完整的 80 秒。

HiFT 中包含多层上采样、卷积、残差网络和 FFT 操作，可能产生较大的中间张量及 workspace。开启流式 CUDA Graph 时，默认 HiFT bucket 最大只覆盖 512 Mel 帧，约 10.24 秒。更长的音频和 final chunk 都会回退到原始推理路径。

#### 怎么确定？

在同一并发下对照短音频和长音频，分别统计 Flow 和 HiFT 的分配峰值、当前 HiFT 输入长度及是否为 final chunk。如果单并发下显存峰值仍然随生成长度大幅增加，HiFT 就是重点排查对象。

#### 怎么解决？

短期可以限制异常长的生成音频，对长文本合理分句。长期可以研究有界历史窗口的 streaming HiFT，复用之前的中间结果，限制长音频卷积的临时显存需求。这部分优化需要验证音频一致性，尤其是分块边界。

### 原因 4：CUDA Graph 延迟 capture

开启流式 CUDA Graph 后，默认有两组 bucket。

| 模块 | 默认 bucket（Mel 帧） |
|---|---|
| Flow | 512、640、768、896、1024、1280 |
| HiFT | 64、128、192、256、384、512 |

它们都是首次遇到相应长度时才捕获。Flow 的不同 graph 使用独立的显存池，HiFT 的不同 graph 共享显存池。服务启动时只用一条很短的合成请求预热，后续仍可能创建新的 graph。

CUDA Graph 使用的私有显存池会随 graph 一起保留。参见 [PyTorch CUDA Graph Memory Management](https://docs.pytorch.org/docs/main/notes/cuda.html#graph-memory-management)。

不过，**默认一共只有 12 个 bucket**。正常生产流量很可能在较短时间内就覆盖了大部分 bucket。如果运行几天后仍然继续大幅增长，单靠默认 graph capture 不太容易解释。

#### 怎么确定？

开启相应 graph 时，记录 `len(estimator._graph_cache)` 和 `len(hift._stream_graph.entries)`，对齐每次 capture 前后的显存变化。如果显存增长时两个数量都没有变化，就可以基本排除新增 graph capture。

#### 怎么解决？

启动时预热常用 bucket，核算预热后剩余显存，减少不必要的 bucket。可以单独对照关闭流式 CUDA Graph。如果考虑复用 Flow graph 显存池，需要先验证回放顺序、并发和输出生命周期满足共享要求。

### 原因 5：多线程 CUDA workspace 或非 PyTorch 显存分配

这个方向需要先了解生产环境如何使用音色。

| 模块 | 执行方式 |
|---|---|
| Token2Wav | 独立的单线程 executor |
| 参考音频处理、注册音色 | 默认线程池 executor |

如果每次请求都上传不同的 `ref_audio`，或者经常并发注册新音色，就可能有多个线程执行 S3Tokenizer 等 GPU 操作。需要考虑不同线程或 CUDA stream 使用的库 workspace、TensorRT execution context 以及其他运行时分配。

#### 怎么确定？

先确认几个问题。

- 是固定注册几个音色后一直复用，还是每条请求都上传参考音频？
- 是否开启 `--speaker-encoder-tensorrt`？
- 是否自行修改了线程池或部署了多个 worker？
- 是否开启 MPS？

对齐设备、进程和时间后，比较 NVML 记录的进程显存和 PyTorch 的 `memory_reserved()`。如果进程显存明显增长，但 PyTorch 的 allocated 和 reserved 基本没变，就需要调查分配器之外的显存，以及 [MPS 的显存归属](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)。

#### 怎么解决？

根据实际来源限制 frontend GPU 工作线程数量，使用固定的执行线程和 CUDA stream，复用 TensorRT context，避免重复初始化模型或 GPU 上下文。

### 原因 6：真正的 GPU Tensor 泄漏

目前看代码，没有发现明显的无限增长 GPU Tensor 容器。

| 缓存 | 当前限制 |
|---|---|
| FlashInfer runner pool | 默认 4 个 |
| Packed layout cache | 64 个 |
| Speaker cache | 默认 256 个，主要是 CPU 数据 |
| Flow CUDA Graph | 受流式 bucket 数量限制 |
| HiFT CUDA Graph | 受 bucket 数量限制 |
| Session Mel cache | 跟随单个请求生命周期 |

还需要验证客户端断开后 session 是否仍被引用，请求取消后 future 或 batcher 是否保留引用，异常路径是否通过 traceback 持有 GPU Tensor，自定义 WebSocket 封装是否长期保存 session，以及第三方库内部是否有持续增长的缓存。

#### 怎么确定？

最典型的信号是，**在完全相同的请求、并发和输入长度下反复运行，每轮所有请求结束后，`memory_allocated()` 仍然持续增长。**

这时可以在测试环境短时间使用 PyTorch Memory Snapshot。

```python
torch.cuda.memory._record_memory_history(max_entries=100000)
try:
    # 在这里重放出现显存增长的请求。
    torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
finally:
    torch.cuda.memory._record_memory_history(enabled=None)
```

通过快照分析哪些分配一直没有释放，以及对应的调用栈。快照只能覆盖分配器可见的显存，可能包含本地路径和调用栈，建议在本地分析。参考 [PyTorch Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)。

#### 怎么解决？

根据仍然存活的分配查找持有者。分别重放正常完成、超时和客户端取消的请求，检查结束路径是否都能解除引用，并为可增长的缓存设置合理上限。

### 原因 7 和 8：FlashInfer 缓存和注册音色缓存

FlashInfer runner 和 packed 布局缓存都限制了条目数。单个掩码或工作区仍可能随长度变化。可以固定长度和并发重复运行，观察缓存填满后空闲值是否趋稳。只有在这些缓存确实占用过多时，再考虑缩小容量或限制大掩码的保留。

注册音色保存的 prompt 特征和说话人向量在 CPU 上。`runtime.voices` 和有容量上限的 SpeakerCache 是两个容器，注册名称不断增加可能推高主机内存，很难直接解释十几 GB 的 GPU 显存增长。若只在上传新音色时跳涨，优先回到原因 5 检查提取特征时的 GPU 分配。

## 三、我建议的实际排查流程

没必要一开始就尝试各种配置。先通过少量监控把范围缩小。

### 第一步：确认显存增长属于哪一类

最重要的是同时记录同一时间段的几个指标。

| 指标 | 含义 |
|---|---|
| `allocated` | 当前活跃 Tensor 占用的显存 |
| `reserved` | PyTorch allocator 管理的显存总量 |
| `peak_allocated` | 自启动或上次重置以来的最大活跃显存 |
| `inactive_split` | 原生 allocator 中已拆分、暂时无法整体归还的空闲块 |
| NVML process memory | GPU 监控报告的进程显存 |
| `flow_graph_count` | 已捕获的 Flow graph 数量 |
| `hift_graph_count` | 已捕获的 HiFT graph 数量 |

比较同一 PID 在相同负载、预热完成且所有请求结束后的数据。

| 观察结果 | 初步判断 | 下一步 |
|---|---|---|
| allocated 稳定，reserved 上涨 | allocator 缓存 | 查峰值请求，重复同样的负载看能否复用 |
| allocated 稳定，reserved 和 inactive_split 上涨 | 显存碎片化 | 对照 expandable_segments |
| allocated 或 reserved 和 graph count 同时上涨 | CUDA Graph 常驻分配 | 预热及对照关闭 graph |
| allocated 持续上涨，graph count 不变 | Tensor 泄漏或其他常驻缓存 | Memory Snapshot |
| allocated、reserved 都不涨，NVML 上涨 | 其他显存分配或归属问题 | 查 CUDA 库、MPS、线程和同卡进程 |

**这一步是最关键的。** 目前缺少这些数据，不能确定累计增长的 15 GB 去了哪里。

### 第二步：显存跳涨时自动记录请求信息

[PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5) 提供可选的 `--log-gpu-memory` 参数。开启后，front 进程启动和每隔 60 秒会打印一次统计，包括空闲期。每个成功的 Token2Wav 批次结束后，如果预留显存或历史分配峰值较上一个成功批次增加至少 512 MiB，还会打印一次详细信息。

下面是便于阅读的示例，数据为示意值。

```json
{
  "event": "gpu_memory",
  "reason": "jump",
  "allocated_mib": 4311,
  "reserved_mib": 14152,
  "peak_allocated_mib": 11633,
  "inactive_split_mib": 3226,
  "reserved_delta_mib": 4301,
  "batch_size": 8,
  "mel_lengths": [320, 480, 520, 420, 640, 380, 560, 3200],
  "max_mel_length": 3200,
  "hift_lengths": [220, 380, 420, 320, 540, 280, 460, 3100],
  "flow_graph_count": 6,
  "hift_graph_count": 6,
  "finalize_count": 1
}
```

这个例子中，只有一条请求明显更长。如果两个 graph 数量在跳涨前后保持不变，空闲时 allocated 又回落，就优先验证长短混批触发的临时分配和缓存。

`mel_lengths` 包含参考音频，`hift_lengths` 只统计已经生成的部分，两者都未计入 graph 补齐。日志不记录原始文本或音频。NVML 进程显存需要从外部监控补充。进程历史峰值不能代表单个请求的峰值，并发处理参考音频也可能影响统计，单条日志只能提示排查方向。

### 第三步：进行控制变量实验

| 实验 | 配置 | 验证目标 |
|---|---|---|
| A | 相同短文本、相同音色、固定并发，重复运行 | 是否真的存在持续累积 |
| B | 单并发，逐步增加音频长度 | 长音频造成的显存峰值 |
| C | 混合长短文本，batch size 8 | Padding 放大效应 |
| D | 同样请求，batch size 4 | Flow 临时张量影响 |
| E | 同样请求，开启 expandable_segments | 显存碎片化影响 |
| F | 同样请求，关闭 streaming CUDA Graph 和显式 bucket | Graph 显存池影响 |
| G | 注册音色复用与动态参考音频对照 | Frontend 处理路径影响 |

每组记录预热后显存、运行期间峰值、全部请求结束并空闲后的显存。尤其是实验 A，如果固定输入运行大量请求后显存稳定，就应该重点调查生产环境中的动态请求分布。

要单独验证分块优化，可对比 [仅启用诊断的 d816048](https://github.com/yuekaizhang/faster-cosyvoice/commit/d816048755d8a9fa6efd65461d6a09fd95232443) 和 [增加分块的 4429f73](https://github.com/yuekaizhang/faster-cosyvoice/commit/4429f73d2eaea57118477c54c139e1f9e8f8d07d)。两个版本都开启日志，重放相同的长短混合请求，同时比较首包延迟和吞吐。

这些实验适合独立测试实例。上述两个提交未包含 [PR #4 的 RoPE 修复](https://github.com/yuekaizhang/faster-cosyvoice/pull/4)，测试时参考和生成音频合计应保持在 4096 Mel 帧以内，无需逼近上限。

## 四、有没有一个更简单的快速验证方法？

有。在测试实例显存已经涨上去、所有请求都结束时，在 **front 服务进程内部** 执行一次下面的代码。另起一个 Python 进程读取不到原进程的分配器状态。

```python
import gc
import torch

device = "cuda:0"  # 改为实际的 Token2Wav 设备

def show_memory():
    print(
        f"allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB, "
        f"reserved={torch.cuda.memory_reserved(device) / 2**30:.2f} GiB"
    )

show_memory()
gc.collect()
show_memory()
torch.cuda.empty_cache()
show_memory()
```

假设原来整卡显存已经涨到了 45 GB，其他进程占用保持稳定。

| 测试结果 | 说明 |
|---|---|
| `gc.collect()` 后 allocated 明显下降 | 可能存在等待垃圾回收的对象或循环引用 |
| `empty_cache()` 后整卡显存从 45 GB 降到 31 GB，reserved 同步下降 | 大部分增长来自可归还的 allocator 缓存 |
| `empty_cache()` 后只下降少量，inactive_split 很高 | 可能存在较严重的碎片化 |
| `empty_cache()` 后基本没变化，allocated 很高 | 检查长期存活的 Tensor 和 graph |
| PyTorch 统计一直很低，但 NVML 很高 | 检查 PyTorch 外部的分配和进程归属 |

这个方法能直观看到哪些显存可以归还。频繁清缓存会影响后续复用和延迟，我不建议把定期 `empty_cache()` 作为最终解决方案。

## 五、我的判断和建议

如果现在让我选一个最可能的原因，我会优先验证下面这条链路。

```text
生产环境偶发长音频或高并发
              ↓
Token2Wav 出现之前没有遇到过的大 shape
              ↓
Flow 的 im2col 或 HiFT 产生数 GB 临时显存需求
              ↓
PyTorch allocator 申请新的显存块
              ↓
请求完成，临时 Tensor 被释放
              ↓
allocator 保留显存，部分产生碎片
              ↓
nvidia-smi 看到显存阶梯式增长
```

目前还没有证据能够完整解释 15 GB 的累计增长。我建议我们自己先做两个改动。

1. **增加可选的 GPU 显存诊断。** 使用者只需加一个启动参数，就能收集定位需要的信息。
2. **优化 Flow 的 im2col 峰值显存。** 即使最后发现 Issue #3 有其他原因，控制这部分临时分配也有独立价值。

这两项改动已放入 [PR #5](https://github.com/yuekaizhang/faster-cosyvoice/pull/5)，实际显存收益和延迟影响仍需 GPU 验证。

第一轮只需要了解启动参数、音色使用方式、并发和音频长度分布，再对齐一次显存跳涨前后及空闲时的诊断日志。拿到数据后，再有针对性地选一两个对照实验。
