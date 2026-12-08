import time
import torch

assert torch.xpu.is_available(), "XPU not available"
device = torch.device("xpu")

model = torch.nn.Sequential(
    torch.nn.Linear(2048, 2048),
    torch.nn.GELU(),
    torch.nn.Linear(2048, 2048),
).to(device)

x = torch.randn(256, 2048, device=device)

# Warmup
for _ in range(5):
    out = model(x)
torch.xpu.synchronize()

start = time.perf_counter()
for _ in range(100):
    out = model(x)
torch.xpu.synchronize()
elapsed = time.perf_counter() - start

print(f"100 forward passes on {device}: {elapsed:.3f}s | out.device={out.device}")