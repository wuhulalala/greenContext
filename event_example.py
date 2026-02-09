"""
CUDA Events 如何记录特定 kernel 的示例说明
"""
import torch

# 创建一个 stream
stream = torch.cuda.Stream()

# 创建 Events
event_start = torch.cuda.Event(enable_timing=True)
event_end = torch.cuda.Event(enable_timing=True)

with torch.cuda.stream(stream):
    # ========== 关键点 1: 在 kernel 之前记录开始时间 ==========
    event_start.record(stream)  
    # ↑ 这个 record() 调用会：
    #   1. 在 stream 的命令队列中插入一个标记点
    #   2. 等待之前所有命令完成（如果有的话）
    #   3. 记录当前 GPU 时间戳
    
    # ========== 关键点 2: 提交要测量的 kernel ==========
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.randn(1000, 1000, device='cuda')
    z = x @ y  # ← 这个矩阵乘法 kernel 会被提交到 stream 队列
    # ↑ 此时 GPU 命令队列是：[event_start标记] → [matmul kernel]
    
    # ========== 关键点 3: 在 kernel 之后记录结束时间 ==========
    event_end.record(stream)
    # ↑ 这个 record() 调用会：
    #   1. 在 stream 的命令队列中插入另一个标记点
    #   2. 等待 matmul kernel 完成（因为它在队列中排在 kernel 之后）
    #   3. 记录当前 GPU 时间戳
    #   此时 GPU 命令队列是：[event_start标记] → [matmul kernel] → [event_end标记]

# ========== 关键点 4: 同步 stream 以确保 Events 完成 ==========
stream.synchronize()
# ↑ 这会等待 stream 中所有命令完成，包括两个 Event 标记

# 现在可以安全地获取时间差
elapsed_time = event_start.elapsed_time(event_end)
print(f"Kernel 执行时间: {elapsed_time:.3f} ms")


# ========== 错误示例：如果顺序不对会怎样？==========
print("\n--- 错误示例 ---")

event_wrong = torch.cuda.Event(enable_timing=True)
with torch.cuda.stream(stream):
    x = torch.randn(100, 100, device='cuda')
    y = torch.randn(100, 100, device='cuda')
    
    # ❌ 错误：在 kernel 提交之后才 record
    z = x @ y  # kernel 先提交
    event_wrong.record(stream)  # Event 标记在 kernel 之后
    
    # 问题：Event 标记在 kernel 之后，所以它记录的是 kernel 完成后的时间
    # 但无法知道 kernel 开始的时间，所以无法测量 kernel 的执行时间

# ========== 多个 kernel 的情况 ==========
print("\n--- 测量多个 kernel 的总时间 ---")

event_multi_start = torch.cuda.Event(enable_timing=True)
event_multi_end = torch.cuda.Event(enable_timing=True)

with torch.cuda.stream(stream):
    event_multi_start.record(stream)
    
    # 多个 kernel 按顺序执行
    a = torch.randn(500, 500, device='cuda')
    b = torch.randn(500, 500, device='cuda')
    c = a @ b  # kernel 1
    
    d = torch.randn(500, 500, device='cuda')
    e = torch.randn(500, 500, device='cuda')
    f = d @ e  # kernel 2
    
    event_multi_end.record(stream)
    # ↑ 这会记录 kernel 1 和 kernel 2 都完成后的时间

stream.synchronize()
total_time = event_multi_start.elapsed_time(event_multi_end)
print(f"两个 kernel 总时间: {total_time:.3f} ms")


# ========== 测量单个 kernel（在循环中）==========
print("\n--- 在循环中测量每个 kernel ---")

events = []
for i in range(3):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    events.append((start, end))

with torch.cuda.stream(stream):
    for i, (start, end) in enumerate(events):
        start.record(stream)  # 记录开始
        
        x = torch.randn(200, 200, device='cuda')
        y = torch.randn(200, 200, device='cuda')
        z = x @ y  # 每个 kernel 都被 start 和 end 包围
        
        end.record(stream)  # 记录结束

stream.synchronize()

for i, (start, end) in enumerate(events):
    elapsed = start.elapsed_time(end)
    print(f"Kernel {i} 执行时间: {elapsed:.3f} ms")

