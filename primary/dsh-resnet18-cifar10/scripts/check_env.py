from __future__ import annotations

import platform
import sys

import torch
import torchvision


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and PyTorch wheel.")
    print(f"GPU count: {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        memory_gib = props.total_memory / (1024 ** 3)
        print(f"GPU {index}: {props.name}, {memory_gib:.1f} GiB")
    x = torch.ones(1024, device="cuda")
    print(f"CUDA tensor test: {float(x.sum().item()):.1f}")


if __name__ == "__main__":
    main()
