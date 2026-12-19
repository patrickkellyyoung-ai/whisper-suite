import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas" / "native" / "gguf"))
from gguf_lora import GGUFLoRAAdapter


def main():
    lora = GGUFLoRAAdapter(strength=1.0)
    # rank=2, in=3, out=2, alpha=4 -> scale = 2.0
    a = [[1.0, 0.0, -1.0], [0.5, 1.0, 0.0]]
    b = [[1.0, 0.0], [0.0, 2.0]]
    lora.add_pair("blk.0.attn_q.weight", a, b, alpha=4.0)

    x = [2.0, 1.0, 0.5]
    base_w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    # On-the-fly: base_w @ x + lora.apply_on_the_fly(x)
    base_y = [sum(row[j] * x[j] for j in range(3)) for row in base_w]
    delta_y = lora.apply_on_the_fly(x, "blk.0.attn_q.weight")
    otf_y = [b_i + d_i for b_i, d_i in zip(base_y, delta_y)]

    # Merged weight: (base_w + scale * B @ A) @ x
    merged_w = lora.merge_into_weight(base_w, "blk.0.attn_q.weight")
    merged_y = [sum(row[j] * x[j] for j in range(3)) for row in merged_w]

    for v1, v2 in zip(otf_y, merged_y):
        assert abs(v1 - v2) < 1e-9

    print("ATLAS3-030-R2_OK")


if __name__ == "__main__":
    main()
