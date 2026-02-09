# CUDA Green Context - GPU SM 硬件分区

利用 CUDA 12.0+ 的 Green Context 特性，将 GPU 的 SM（流处理器）资源划分为多个物理隔离的分区，实现多个模型/任务在同一 GPU 上真正并发执行。

## 核心思路

传统的多 Stream 并发仅是软件层面的调度，多个 kernel 仍然会争抢 SM 资源。Green Context 则在硬件层面将 SM 分成独立的组，每组拥有专属的计算资源，互不干扰。

```
传统方式:  Stream A ──┐
                      ├──> 所有 SM (共享、竞争)
           Stream B ──┘

Green Context:  Stream A ──> SM 分区 1 (独占)
                Stream B ──> SM 分区 2 (独占)
```

## 文件说明

### green_context.py - 核心库

封装了 CUDA Driver API 的 Green Context 操作，提供以下函数：

| 函数 | 说明 |
|------|------|
| `split_device_green_ctx(dev, num_groups, min_count)` | 主入口。将设备 SM 分割为多个组，返回对应的 Stream 和资源列表 |
| `get_cudevice(dev)` | 获取 PyTorch device 对应的 CUDA 设备句柄 |
| `get_device_resource(cu_dev)` | 获取设备的 SM 资源 |
| `split_resource(resource, num_groups, min_count)` | 按数量分割 SM 资源 |
| `create_green_ctx_streams(cu_dev, resources)` | 为每个资源组创建 Green Context 和 Stream |
| `checkCudaErrors(result)` | CUDA API 错误检查工具函数 |

基本用法：

```python
import torch
import cuda.bindings.driver as driver
import green_context as green_ctx

driver.cuInit(0)
dev = torch.device("cuda:0")

# 分成 2 组，每组至少 16 个 SM
streams, resources = green_ctx.split_device_green_ctx(dev, num_groups=2, min_count=16)
# streams 长度为 3: [组1, 组2, 剩余SM]

with torch.cuda.stream(streams[0]):
    # 此 kernel 仅在分区 1 的 SM 上执行
    z = torch.randn(4096, 4096, device=dev) @ torch.randn(4096, 4096, device=dev)
```

> 注意：`min_count` 会按 8 对齐。返回的 streams/resources 长度为 `num_groups + 1`，最后一个是剩余的 SM 资源。

### test.py - 双模型并发推理测试

在一块 GPU 上同时运行两个 Qwen2.5-7B 模型实例，各自绑定到独立的 SM 分区，分别测量 Prefill 和 Decode 阶段的性能。

**流程：**

1. 初始化 CUDA Driver API
2. 将 GPU 的 SM 对半分成两个分区
3. 加载两个 Qwen2.5-7B 模型（支持 INT8 量化）
4. 使用两个线程分别在各自分区上并发执行推理
5. 输出每个分区的 Prefill/Decode 延迟和吞吐量

**配置项：**

```python
USE_INT8_QUANTIZATION = True   # 是否启用 INT8 量化
USE_BITSANDBYTES = True        # 优先使用 bitsandbytes（GPU 加速量化）
num_decode_tokens = 50         # 每次生成的 token 数
num_iterations = 10            # 重复测量次数
```

### event_example.py - CUDA Events 计时教程

演示如何使用 `torch.cuda.Event` 精确测量 GPU kernel 执行时间，包含：
- 基本用法：`record()` 插入时间戳标记
- 多 kernel 测量
- 循环中逐个测量

## 依赖

- CUDA 12.0+（Green Context 特性要求）
- `cuda-python`（CUDA Python 绑定）
- PyTorch
- transformers（test.py 使用）
- bitsandbytes（可选，GPU INT8 量化加速）

## 运行

```bash
# 运行双模型并发测试
python test.py

# 运行 CUDA Events 示例
python event_example.py
```
