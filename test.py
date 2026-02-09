from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.cuda import nvtx
import torch
import torch.quantization
import threading
import time
import cuda.bindings.driver as driver
import green_context as green_ctx

# 尝试导入 bitsandbytes（如果可用，提供更好的 GPU INT8 支持）
try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False
    print("警告: bitsandbytes 未安装，将使用 PyTorch 动态量化（主要在 CPU 上有效）")

# 1. 显式初始化 CUDA Driver API (必须!)
driver.cuInit(0)

# 2. 配置资源分割
device_id = 0
dev = torch.device(f"cuda:{device_id}")
prop = torch.cuda.get_device_properties(dev)
total_sm = prop.multi_processor_count

# 计算对半分的 SM 数量（按 8 对齐）
half_sm = (total_sm // 2) // 8 * 8

print(f"检测到 GPU: {prop.name}, 总 SM 数: {total_sm}")
print(f"正在进行硬件分区：每组分配 {half_sm} 个 SM")

# 3. 创建 Green Context Streams
# num_groups=1 会分出一个 half_sm 的组，剩下的 SM 自动成为第二组
streams, resources = green_ctx.split_device_green_ctx(dev, num_groups=1, min_count=half_sm)

# 获取两个硬件隔离的 Stream
# streams[0] 对应第一个分区，streams[1] 对应剩余资源分区
stream_a = streams[0]
stream_b = streams[1]

print(f"Green Context A 拥有 SM: {resources[0].sm.smCount}")
print(f"Green Context B 拥有 SM: {resources[1].sm.smCount}\n")

# 4. 模型加载与绑定
model_path = '/bigdata/models/Qwen2.5-7B-Instruct'  # Qwen2.5 7B 模型路径
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("正在并发加载模型到各自的硬件分区...")

def load_model(path, stream, quantize_int8=False, use_bitsandbytes=True):
    """加载模型，可选择进行 INT8 量化
    
    Args:
        path: 模型路径
        stream: CUDA stream
        quantize_int8: 是否进行 INT8 量化
        use_bitsandbytes: 如果可用，优先使用 bitsandbytes（GPU 加速）
    """
    with torch.cuda.stream(stream):
        if quantize_int8:
            if use_bitsandbytes and HAS_BITSANDBYTES:
                # 使用 bitsandbytes 进行 INT8 量化（GPU 加速）
                print(f"  正在使用 bitsandbytes 加载 INT8 量化模型...")
                model = AutoModelForCausalLM.from_pretrained(
                    path,
                    load_in_8bit=True,  # bitsandbytes INT8 量化
                    device_map="cuda",  # 自动分配到 GPU
                    torch_dtype=torch.bfloat16,
                )
                model.eval()
                print(f"  bitsandbytes INT8 量化完成")
                return model
            else:
                # 使用 PyTorch 动态量化（主要在 CPU 上有效）
                print(f"  正在使用 PyTorch 动态量化...")
                model = AutoModelForCausalLM.from_pretrained(
                    path, 
                    torch_dtype=torch.float32,  # 量化需要 float32
                    trust_remote_code=True
                )
                model.eval()
                
                # 动态量化：将 Linear 层量化为 INT8
                quantized_model = torch.quantization.quantize_dynamic(
                    model,
                    {torch.nn.Linear},  # 只量化 Linear 层
                    dtype=torch.qint8   # 使用 INT8 量化
                )
                
                # 注意：PyTorch 动态量化主要在 CPU 上有效
                # 对于 GPU，建议使用 bitsandbytes
                quantized_model = quantized_model.to('cuda')
                print(f"  PyTorch INT8 量化完成（注意：GPU 支持有限）")
                return quantized_model
        else:
            # 原始 FP16/BF16 模型
            model = AutoModelForCausalLM.from_pretrained(
                path, 
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            ).to('cuda')
            model.eval()
            return model

# 配置：是否启用 INT8 量化
USE_INT8_QUANTIZATION = True  # 设置为 True 启用量化
USE_BITSANDBYTES = True  # 如果可用，优先使用 bitsandbytes（GPU 加速）

# 这里也可以并发加载
print(f"模型量化设置: INT8 = {USE_INT8_QUANTIZATION}, bitsandbytes = {USE_BITSANDBYTES}")
if USE_INT8_QUANTIZATION and USE_BITSANDBYTES and not HAS_BITSANDBYTES:
    print("警告: bitsandbytes 不可用，将回退到 PyTorch 动态量化")
model_a = load_model(model_path, stream_a, quantize_int8=USE_INT8_QUANTIZATION, use_bitsandbytes=USE_BITSANDBYTES)
model_b = load_model(model_path, stream_b, quantize_int8=USE_INT8_QUANTIZATION, use_bitsandbytes=USE_BITSANDBYTES)

# 5. 推理逻辑：包含 Prefill 和 Decode 阶段
def run_inference_with_phases(model, tokenizer, prompt_texts, stream, model_name, 
                              num_decode_tokens=50, num_iterations=10,
                              is_quantized=False, quant_method=""):
    """在物理隔离的 Green Context 上运行推理，分别测量 Prefill 和 Decode 阶段
    
    Args:
        model: Qwen2.5 模型
        tokenizer: Tokenizer
        prompt_texts: 输入文本列表
        stream: Green Context Stream
        model_name: 模型名称（用于日志）
        num_decode_tokens: Decode 阶段生成的 token 数量
        num_iterations: 重复测试次数
        is_quantized: 模型是否已量化
        quant_method: 量化方法名称
    """
    with torch.cuda.stream(stream):
        # 准备输入数据
        encoded = tokenizer(prompt_texts, return_tensors='pt', padding=True).to('cuda')
        input_ids = encoded['input_ids']
        batch_size, seq_len = input_ids.shape
        
        # 创建 CUDA 事件用于精确计时
        prefill_events = []
        decode_events = []
        
        for i in range(num_iterations):
            prefill_start = torch.cuda.Event(enable_timing=True)
            prefill_end = torch.cuda.Event(enable_timing=True)
            decode_start = torch.cuda.Event(enable_timing=True)
            decode_end = torch.cuda.Event(enable_timing=True)
            
            prefill_events.append((prefill_start, prefill_end))
            decode_events.append((decode_start, decode_end))
        
        # 预热
        with torch.no_grad():
            _ = model(input_ids)
            stream.synchronize()
        
        # 开始测量
        nvtx.range_push(f"{model_name}_Total")
        
        prefill_times = []
        decode_times = []
        
        for iter_idx in range(num_iterations):
            with torch.no_grad():
                # ========== Prefill 阶段 ==========
                nvtx.range_push(f"{model_name}_Prefill_{iter_idx}")
                prefill_start, prefill_end = prefill_events[iter_idx]
                
                prefill_start.record(stream)
                # Prefill: 处理整个输入序列，生成第一个 token 的 logits
                outputs = model(input_ids)
                prefill_end.record(stream)
                
                # 获取第一个新 token 的 logits
                next_token_logits = outputs.logits[:, -1, :]
                next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                nvtx.range_pop()
                
                # ========== Decode 阶段 ==========
                nvtx.range_push(f"{model_name}_Decode_{iter_idx}")
                decode_start, decode_end = decode_events[iter_idx]
                
                # 准备 decode 的输入：原始 input_ids + 第一个生成的 token
                current_ids = torch.cat([input_ids, next_token_ids], dim=1)
                
                decode_start.record(stream)
                # Decode: 自回归生成后续 token
                for _ in range(num_decode_tokens - 1):
                    outputs = model(current_ids)
                    next_token_logits = outputs.logits[:, -1, :]
                    next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    current_ids = torch.cat([current_ids, next_token_ids], dim=1)
                decode_end.record(stream)
                
                nvtx.range_pop()
        
        nvtx.range_pop()
        
        # 同步并计算时间
        stream.synchronize()
        
        for prefill_start, prefill_end in prefill_events:
            prefill_times.append(prefill_start.elapsed_time(prefill_end))
        
        for decode_start, decode_end in decode_events:
            decode_times.append(decode_start.elapsed_time(decode_end))
        
        # 计算统计信息
        avg_prefill = sum(prefill_times) / len(prefill_times)
        avg_decode = sum(decode_times) / len(decode_times)
        total_prefill = sum(prefill_times)
        total_decode = sum(decode_times)
        
        # 计算吞吐量
        total_tokens_prefill = batch_size * seq_len * num_iterations
        total_tokens_decode = batch_size * num_decode_tokens * num_iterations
        
        prefill_throughput = total_tokens_prefill / (total_prefill / 1000.0)  # tokens/sec
        decode_throughput = total_tokens_decode / (total_decode / 1000.0)  # tokens/sec
        
        print(f"\n{'='*60}")
        print(f"{model_name} 性能统计:")
        print(f"{'='*60}")
        if is_quantized:
            print(f"量化: INT8 (方法: {quant_method})")
        else:
            print(f"量化: 无 (原始精度)")
        print(f"Batch Size: {batch_size}")
        print(f"Input Sequence Length: {seq_len}")
        print(f"Decode Tokens per Request: {num_decode_tokens}")
        print(f"Iterations: {num_iterations}")
        print(f"\nPrefill 阶段:")
        print(f"  - 平均时间: {avg_prefill:.3f} ms")
        print(f"  - 总时间: {total_prefill:.3f} ms")
        print(f"  - 吞吐量: {prefill_throughput:.2f} tokens/sec")
        print(f"\nDecode 阶段:")
        print(f"  - 平均时间: {avg_decode:.3f} ms")
        print(f"  - 总时间: {total_decode:.3f} ms")
        print(f"  - 吞吐量: {decode_throughput:.2f} tokens/sec")
        print(f"  - 单 token 延迟: {avg_decode/num_decode_tokens:.3f} ms/token")
        print(f"\n总计:")
        print(f"  - 总时间: {total_prefill + total_decode:.3f} ms")
        print(f"{'='*60}\n")

# 准备测试数据
# 注意：Qwen2.5 7B 是较大的模型，可能需要根据 GPU 内存调整 batch size
test_texts = ["Hello, how are you? This is a test prompt for measuring prefill and decode performance."] * 8
print(f"准备测试数据: {len(test_texts)} 个样本")

# 6. 启动并发测试
# 注意：Qwen2.5 7B 模型较大，如果内存不足可以减小 batch size 或 num_decode_tokens
num_decode_tokens = 50
num_iterations = 10

print(f"\n开始执行！")
print(f"Model A 在分区 1 运行，Model B 在分区 2 运行...")
print(f"每个请求将生成 {num_decode_tokens} 个 token，重复 {num_iterations} 次\n")

# 确定量化方法名称
if USE_INT8_QUANTIZATION:
    quant_method_name = "bitsandbytes" if (USE_BITSANDBYTES and HAS_BITSANDBYTES) else "PyTorch动态量化"
else:
    quant_method_name = ""

thread_a = threading.Thread(
    target=run_inference_with_phases,
    args=(model_a, tokenizer, test_texts, stream_a, "ModelA", num_decode_tokens, num_iterations,
          USE_INT8_QUANTIZATION, quant_method_name)
)
thread_b = threading.Thread(
    target=run_inference_with_phases,
    args=(model_b, tokenizer, test_texts, stream_b, "ModelB", num_decode_tokens, num_iterations,
          USE_INT8_QUANTIZATION, quant_method_name)
)

thread_a.start()
thread_b.start()
thread_a.join()
thread_b.join()

print("\n[成功] 两个 Qwen2.5-7B 实例已在物理隔离的 SM 分区上完成 Prefill 和 Decode 阶段测量。")
