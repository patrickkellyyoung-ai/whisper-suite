import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas" / "native" / "runtime"))
from runner_gemma import GemmaConfig, GemmaNativeRunner, softcap


def main():
    cfg = GemmaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    runner = GemmaNativeRunner(cfg)

    logits0 = runner.forward_token(token_id=3, pos=0)
    assert len(logits0) == cfg.vocab_size
    assert all(math.isfinite(v) and abs(v) <= cfg.final_logit_softcapping for v in logits0)

    logits1 = runner.forward_token(token_id=7, pos=1)
    assert len(logits1) == cfg.vocab_size
    assert len(runner.kv_cache[0][0]) == 2  # 2 cached positions

    # Softcap bound check
    assert abs(softcap(1000.0, 30.0) - 30.0) < 1e-6

    runner.reset_cache()
    assert len(runner.kv_cache[0][0]) == 0

    print("ATLAS3-067-R2_OK")


if __name__ == "__main__":
    main()
