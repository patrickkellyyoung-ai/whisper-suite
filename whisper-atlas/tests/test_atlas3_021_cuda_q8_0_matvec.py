import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas" / "native" / "gguf"))
from cuda_q8_0_matvec import CUDA_Q8_0_MATVEC_KERNEL, Q80MatVecKernel, quantize_q8_0


def main():
    assert "__shfl_down_sync" in CUDA_Q8_0_MATVEC_KERNEL

    # 2x64 matrix quantized to Q8_0
    row0 = [0.1 * ((i % 7) - 3) for i in range(64)]
    row1 = [0.2 * ((i % 5) - 2) for i in range(64)]
    x = [1.0 if i % 2 == 0 else -0.5 for i in range(64)]

    s0, q0 = quantize_q8_0(row0)
    s1, q1 = quantize_q8_0(row1)

    kernel = Q80MatVecKernel()
    y = kernel.forward(s0 + s1, q0 + q1, x, rows=2, cols=64)

    ref0 = sum(a * b for a, b in zip(row0, x))
    ref1 = sum(a * b for a, b in zip(row1, x))

    assert len(y) == 2
    assert abs(y[0] - ref0) < 0.05
    assert abs(y[1] - ref1) < 0.05

    print("ATLAS3-021-R2_OK")


if __name__ == "__main__":
    main()
