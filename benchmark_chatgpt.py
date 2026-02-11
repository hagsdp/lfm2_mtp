import torch
from torch.profiler import profile, ProfilerActivity, record_function

def chunk_conv_profiled(cache, x_chunk, weight, bias=None):
    B, H, L = cache.shape
    T = x_chunk.shape[1]

    with record_function("cat_window"):
        window = torch.cat([cache, x_chunk.transpose(1, 2)], dim=-1)

    with record_function("unfold_slice"):
        windows_t = window.unfold(2, L, 1)[:, :, 1:T+1, :]

    with record_function("mul_sum"):
        y_bht = (windows_t * weight.squeeze(1)[None, :, None, :]).sum(dim=-1)

    with record_function("permute_contig"):
        y = y_bht.permute(0, 2, 1).contiguous()

    if bias is not None:
        with record_function("add_bias"):
            y = y + bias.view(1, 1, -1)

    with record_function("cache_update"):
        cache_new = window[:, :, -L:]

    return y, cache_new

# ---- run profile ----
def run():
    device = "cuda"
    B,H,L,T = 27,2048,3,4
    cache = torch.randn(B,H,L, device=device)
    x = torch.randn(B,T,H, device=device)
    w = torch.randn(H,1,L, device=device)
    b = torch.randn(H, device=device)

    # warmup
    for _ in range(50):
        chunk_conv_profiled(cache, x, w, b)
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(200):
            chunk_conv_profiled(cache, x, w, b)
    torch.cuda.synchronize()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))

if __name__ == "__main__":
    run()
