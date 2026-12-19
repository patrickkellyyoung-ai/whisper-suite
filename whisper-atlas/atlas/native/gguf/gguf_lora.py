from dataclasses import dataclass


@dataclass
class LoRAPair:
    name: str
    a: list[list[float]]  # (rank, in_features)
    b: list[list[float]]  # (out_features, rank)
    alpha: float = 16.0

    @property
    def rank(self) -> int:
        return len(self.a)

    @property
    def scale(self) -> float:
        return self.alpha / max(1, self.rank)


class GGUFLoRAAdapter:
    """GGUF LoRA adapter tensor loader & on-the-fly merge kernel."""

    def __init__(self, strength: float = 1.0):
        self.strength = float(strength)
        self.pairs: dict[str, LoRAPair] = {}

    def add_pair(
        self,
        weight_name: str,
        a: list[list[float]],
        b: list[list[float]],
        alpha: float = 16.0,
    ) -> LoRAPair:
        if not a or not b or len(a) != len(b[0]):
            raise ValueError("LoRA A (r x in) and B (out x r) rank mismatch")
        pair = LoRAPair(name=weight_name, a=a, b=b, alpha=alpha)
        self.pairs[weight_name] = pair
        return pair

    def apply_on_the_fly(self, x: list[float], weight_name: str) -> list[float]:
        pair = self.pairs.get(weight_name)
        if not pair:
            return []
        # z = A @ x  (rank,)
        z = [sum(row[j] * x[j] for j in range(len(x))) for row in pair.a]
        # delta = scale * strength * (B @ z)
        factor = pair.scale * self.strength
        return [
            factor * sum(b_row[r] * z[r] for r in range(pair.rank))
            for b_row in pair.b
        ]

    def merge_into_weight(self, base_weight: list[list[float]], weight_name: str) -> list[list[float]]:
        pair = self.pairs.get(weight_name)
        if not pair:
            return [list(row) for row in base_weight]
        out_dim = len(base_weight)
        in_dim = len(base_weight[0])
        factor = pair.scale * self.strength
        merged = []
        for i in range(out_dim):
            row = []
            for j in range(in_dim):
                delta = sum(pair.b[i][r] * pair.a[r][j] for r in range(pair.rank))
                row.append(base_weight[i][j] + factor * delta)
            merged.append(row)
        return merged
