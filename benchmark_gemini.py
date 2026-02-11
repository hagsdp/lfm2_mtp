import torch
import torch.nn.functional as F
import time

def chunk_conv_baseline(cache, x_chunk, weight, bias=None):
    B, H, L = cache.shape
    T = x_chunk.shape[1]
    window = torch.cat([cache, x_chunk.transpose(1, 2)], dim=-1) 
    windows = window.unfold(dimension=2, size=L, step=1)
    windows_t = windows[:, :, 1 : T + 1, :] 
    y = (windows_t * weight.squeeze(1).unsqueeze(0).unsqueeze(2)).sum(dim=-1) 
    y = y.permute(0, 2, 1).contiguous() 
    if bias is not None:
        y = y + bias.view(1, 1, -1)
    return y, window[:, :, -L:]

def chunk_conv_matmul(cache: torch.Tensor, x_chunk: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    B, H, L = cache.shape
    T = x_chunk.shape[1]
    
    # [B, H, L+T]
    window = torch.cat([cache, x_chunk.transpose(1, 2)], dim=-1)
    
    # Instead of unfold, we use stride tricks to create the windows 
    # without copying data, then use a batched matmul.
    # Shape: [B, H, T, L]
    # .as_strided is the "raw" version of unfold, often faster.
    s_b, s_h, s_l = window.stride()
    windows = window.as_strided(size=(B, H, T, L), stride=(s_b, s_h, 1, 1), storage_offset=1)
    
    # Batch Matrix-Vector multiplication
    # weight is [H, 1, L], we want [H, L, 1] for the matmul
    # y result: [B, H, T, 1]
    y = torch.matmul(windows, weight.view(H, L, 1))
    
    y = y.squeeze(-1).transpose(1, 2).contiguous()
    
    if bias is not None:
        y = y + bias # Broadcasting handles [B, T, H] + [H]
        
    return y, window[:, :, -L:]

# -----------------------------------------------------------------------------
# Compiling the optimized version (This is where the speed is!)
# -----------------------------------------------------------------------------
chunk_conv_compiled = torch.compile(chunk_conv_matmul)

def benchmark():
    device = torch.device("cuda")
    B, H, L, T = 27, 2048, 3, 4
    dtype = torch.float16
    
    cache = torch.randn(B, H, L, device=device, dtype=dtype)
    x_chunk = torch.randn(B, T, H, device=device, dtype=dtype)
    weight = torch.randn(H, 1, L, device=device, dtype=dtype)
    bias = torch.randn(H, device=device, dtype=dtype)

    print(f"--- Accuracy (at {dtype}) ---")
    y_base, c_base = chunk_conv_baseline(cache, x_chunk, weight, bias)
    y_opt, c_opt = chunk_conv_optimized(cache, x_chunk, weight, bias)
    
    # We use a more relaxed atol for FP16 or check in FP64
    is_correct = torch.allclose(y_base, y_opt, atol=2e-2)
    print(f"Match (atol=0.02): {'✅' if is_correct else '❌'}")
    print(f"Max Diff: {(y_base - y_opt).abs().max().item()}")

    def measure(func, name):
        # Warmup
        for _ in range(50): func(cache, x_chunk, weight, bias)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(1000):
            func(cache, x_chunk, weight, bias)
        torch.cuda.synchronize()
        avg = (time.time() - start) # ms for 1000 calls
        print(f"{name}: {avg:.4f} ms (total for 1k calls)")
        return avg

    print("\n--- Speed (1000 iterations) ---")
    t0 = measure(chunk_conv_baseline, "Baseline   ")
    t1 = measure(chunk_conv_optimized, "Conv1d     ")
    t2 = measure(chunk_conv_compiled,  "Compiled   ")

    print(f"\nFinal Speedup: {t0/t2:.2f}x")

if __name__ == "__main__":
    benchmark()