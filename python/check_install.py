"""Check whether the local computer can run the METT Streamlit application."""
from __future__ import annotations

import argparse
import platform
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Return an error when PyTorch cannot use an NVIDIA CUDA GPU.",
    )
    args = parser.parse_args()

    try:
        import numpy
        import scipy
        import pandas
        import pyarrow
        import streamlit
        import torch
    except (ImportError, OSError, ValueError) as exc:
        print(f"[ERROR] Could not load the METT packages: {exc}")
        print("Run the setup script again before starting the application.")
        return 1

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "Not available"
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend is not None and mps_backend.is_available())

    print("METT installation check")
    print(f"  Operating system : {platform.platform()}")
    print(f"  Python           : {sys.version.split()[0]}")
    print(f"  NumPy            : {numpy.__version__}")
    print(f"  SciPy            : {scipy.__version__}")
    print(f"  pandas           : {pandas.__version__}")
    print(f"  PyArrow          : {pyarrow.__version__}")
    print(f"  Streamlit        : {streamlit.__version__}")
    print(f"  PyTorch          : {torch.__version__}")
    print(f"  CUDA available   : {cuda_available}")
    print(f"  GPU              : {gpu_name}")
    print(f"  Apple MPS        : {mps_available}")

    # Exercise the pandas-to-Arrow conversion used when displaying candidate designs.
    sample = pandas.DataFrame({"n1": [11], "n": [54], "λ1": [3.0], "λ2": [3.9]})
    try:
        pyarrow.Table.from_pandas(sample, preserve_index=False)
    except (ImportError, OSError, ValueError, TypeError, pyarrow.ArrowException) as exc:
        print(f"[ERROR] Could not prepare the METT result table: {exc}")
        print("Run the setup script again before starting the application.")
        return 1
    print("[OK] Result table conversion passed.")

    if args.require_cuda and not cuda_available:
        print("[ERROR] An NVIDIA GPU was detected during setup, but PyTorch cannot use CUDA.")
        print("Update the NVIDIA driver and run setup_windows.bat again.")
        return 2

    if cuda_available:
        print("[OK] METT can use this computer's NVIDIA GPU.")
    elif mps_available:
        print("[OK] METT can run on the CPU. Apple MPS was detected, but the current")
        print("     macOS path uses CPU float64 computation.")
    else:
        print("[OK] METT can run on the CPU. Large searches may take considerably longer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
