"""WHISP-445: ``std.signal`` -- dependency-free FFT and moving-average signal helpers.

Signals are flat sequences of finite real (or complex) samples.  ``fft`` is an iterative
radix-2 Cooley-Tukey transform (bit-reversal reordering, no recursion) that requires a
power-of-two length unless ``pad=True`` zero-pads to the next power of two; ``dft`` is the
direct O(n^2) reference used for verification.  ``ifft`` is the conjugate transform divided
by n.

Also provided: magnitude/phase spectra, power spectrum, ``dominant_frequency``, direct and
FFT-based convolution, ``moving_average`` (trailing or centred), ``exponential_moving_average``,
Hann/Hamming windows with ``apply_window``, and ``rms``.

Bad input raises ``SignalError`` with a machine-readable ``code`` (``empty``, ``not_numeric``,
``not_finite``, ``length``, ``window``, ``alpha``, ``mismatch``, ``sample_rate``).
Convolution follows ``numpy.convolve(..., mode="full")``.
"""
from __future__ import annotations

import cmath
import math
from typing import Any

__all__ = ["SignalError", "fft", "ifft", "dft", "magnitude", "phase", "power_spectrum",
           "dominant_frequency", "convolution", "fft_convolve", "moving_average",
           "exponential_moving_average", "hann", "hamming", "apply_window", "rms",
           "next_power_of_two"]


class SignalError(ValueError):
    """Invalid signal input or an unsupported transform request."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return "%s: %s" % (self.code, self.message)


def _complex(value: Any, where: str) -> complex:
    if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
        raise SignalError("not_numeric", "%s is not a number" % where)
    number = complex(value)
    if not (math.isfinite(number.real) and math.isfinite(number.imag)):
        raise SignalError("not_finite", "%s is not finite" % where)
    return number


def _samples(values: Any, name: str = "samples") -> list[complex]:
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise SignalError("empty", "%s must be a non-empty sequence" % name)
    return [_complex(value, "%s[%d]" % (name, index)) for index, value in enumerate(values)]


def _floats(values: Any, name: str) -> list[float]:
    out = []
    for index, value in enumerate(_samples(values, name)):
        if isinstance(value, complex) and value.imag != 0:
            raise SignalError("not_numeric", "%s[%d] must be real" % (name, index))
        out.append(float(value.real))
    return out


def next_power_of_two(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SignalError("length", "length must be a positive integer")
    return 1 << (value - 1).bit_length()


def _fft_inplace(data: list[complex]) -> list[complex]:
    size = len(data)
    j = 0
    for index in range(1, size):
        bit = size >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if index < j:
            data[index], data[j] = data[j], data[index]
    length = 2
    while length <= size:
        angle = -2.0 * math.pi / length
        step = complex(math.cos(angle), math.sin(angle))
        half = length // 2
        for start in range(0, size, length):
            w = 1.0 + 0.0j
            for offset in range(half):
                even = data[start + offset]
                odd = data[start + offset + half] * w
                data[start + offset] = even + odd
                data[start + offset + half] = even - odd
                w *= step
        length <<= 1
    return data


def fft(values: Any, *, pad: bool = False) -> list[complex]:
    """Forward FFT; ``pad=True`` zero-pads to the next power of two when necessary."""
    data = _samples(values)
    size = len(data)
    if size & (size - 1):
        if not pad:
            raise SignalError("length", "fft needs a power-of-two length, got %d "
                                        "(use pad=True for zero padding)" % size)
        target = next_power_of_two(size)
        data.extend([0j] * (target - size))
    return _fft_inplace([complex(number) for number in data])


def ifft(values: Any) -> list[complex]:
    """Inverse FFT: ``ifft(fft(x))`` reproduces ``x`` (within floating-point error)."""
    data = _samples(values, "spectrum")
    size = len(data)
    if size & (size - 1):
        raise SignalError("length", "ifft needs a power-of-two length, got %d" % size)
    transformed = _fft_inplace([number.conjugate() for number in data])
    return [number.conjugate() / size for number in transformed]


def dft(values: Any) -> list[complex]:
    """Direct O(n^2) DFT, used as the reference for ``fft``."""
    data = _samples(values)
    size = len(data)
    result = []
    for k in range(size):
        total = 0j
        for n, sample in enumerate(data):
            total += sample * cmath.exp(-2j * math.pi * k * n / size)
        result.append(total)
    return result


def magnitude(values: Any) -> list[float]:
    return [abs(number) for number in _samples(values, "spectrum")]


def phase(values: Any, degrees: bool = False) -> list[float]:
    angles = [cmath.phase(number) for number in _samples(values, "spectrum")]
    if degrees:
        return [math.degrees(angle) for angle in angles]
    return angles


def power_spectrum(values: Any) -> list[float]:
    """Two-sided power spectrum ``|X[k]|^2 / n`` (Parseval: total equals sum of ``x^2``)."""
    data = _samples(values)
    spectrum = _fft_inplace([complex(number) for number in data]) \
        if len(data) & (len(data) - 1) == 0 else dft(data)
    return [abs(number) ** 2 / len(data) for number in spectrum]


def dominant_frequency(values: Any, sample_rate: float) -> dict[str, float]:
    """Return ``{"frequency", "magnitude", "bin"}`` for the strongest non-DC FFT bin."""
    if not isinstance(sample_rate, (int, float)) or isinstance(sample_rate, bool) \
            or not math.isfinite(sample_rate) or sample_rate <= 0:
        raise SignalError("sample_rate", "sample_rate must be a positive finite number")
    data = _samples(values)
    if len(data) & (len(data) - 1):
        raise SignalError("length", "dominant_frequency needs a power-of-two length, got %d"
                          % len(data))
    spectrum = _fft_inplace([complex(number) for number in data])
    best_bin, best_magnitude = 0, -1.0
    for index in range(1, len(spectrum) // 2 + 1):
        value = abs(spectrum[index])
        if value > best_magnitude:
            best_bin, best_magnitude = index, value
    return {"frequency": best_bin * sample_rate / len(data),
            "magnitude": best_magnitude,
            "bin": float(best_bin)}


def convolution(left: Any, right: Any) -> list[float]:
    """Full linear convolution of two real signals."""
    a = _floats(left, "left")
    b = _floats(right, "right")
    output = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == 0.0:
            continue
        for j, y in enumerate(b):
            output[i + j] += x * y
    return output


def fft_convolve(left: Any, right: Any) -> list[float]:
    """FFT-based convolution; identical to ``convolution`` (verified by the tests)."""
    a = _floats(left, "left")
    b = _floats(right, "right")
    size = next_power_of_two(len(a) + len(b) - 1)
    spectrum_a = fft(a + [0.0] * (size - len(a)))
    spectrum_b = fft(b + [0.0] * (size - len(b)))
    product = ifft([x * y for x, y in zip(spectrum_a, spectrum_b)])
    return [number.real for number in product[:len(a) + len(b) - 1]]


def moving_average(values: Any, window: int, *, centered: bool = False) -> list[float]:
    """Mean of each window.

    By default returns the means of consecutive *full* windows (length ``n - window + 1``).
    With ``centered=True`` returns one value per sample using the window centred on it, with
    edge windows truncated to the samples that exist.
    """
    data = _floats(values, "samples")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise SignalError("window", "window must be a positive integer")
    if window > len(data):
        raise SignalError("window", "window %d is longer than the signal (%d)" % (window, len(data)))
    if window == 1:
        return data[:]
    if centered:
        output = []
        before = (window - 1) // 2
        for index in range(len(data)):
            low = max(0, index - before)
            high = min(len(data), index - before + window)
            output.append(math.fsum(data[low:high]) / (high - low))
        return output
    total = math.fsum(data[:window])
    output = [total / window]
    for index in range(window, len(data)):
        total += data[index] - data[index - window]
        output.append(total / window)
    return output


def exponential_moving_average(values: Any, alpha: float) -> list[float]:
    """EMA seeded with the first sample: ``ema[i] = alpha*x[i] + (1-alpha)*ema[i-1]``."""
    data = _floats(values, "samples")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise SignalError("alpha", "alpha must be a finite number in (0, 1]")
    output = [data[0]]
    for value in data[1:]:
        output.append(alpha * value + (1 - alpha) * output[-1])
    return output


def hann(size: int) -> list[float]:
    """Hann window of ``size`` points (single sample yields ``[1.0]``)."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise SignalError("window", "window size must be a positive integer")
    if size == 1:
        return [1.0]
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * index / (size - 1)) for index in range(size)]


def hamming(size: int) -> list[float]:
    """Hamming window of ``size`` points (single sample yields ``[1.0]``)."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise SignalError("window", "window size must be a positive integer")
    if size == 1:
        return [1.0]
    return [0.54 - 0.46 * math.cos(2.0 * math.pi * index / (size - 1)) for index in range(size)]


def apply_window(values: Any, window: Any) -> list[float]:
    """Element-wise product of a real signal and a window of equal length."""
    data = _floats(values, "samples")
    weights = _floats(window, "window")
    if len(weights) != len(data):
        raise SignalError("mismatch", "window length %d does not match signal length %d"
                          % (len(weights), len(data)))
    return [value * weight for value, weight in zip(data, weights)]


def rms(values: Any) -> float:
    data = _floats(values, "samples")
    return math.sqrt(math.fsum(value * value for value in data) / len(data))


def main() -> None:
    size = 16
    sample_rate = 16.0
    signal = [math.sin(2.0 * math.pi * 3 * index / size) for index in range(size)]
    spectrum = fft(signal)
    reference = dft(signal)
    error = max(abs(a - b) for a, b in zip(spectrum, reference))
    if error > 1e-9:
        raise SystemExit("fft differs from dft: %r" % error)
    restored = ifft(spectrum)
    if max(abs(a - b) for a, b in zip(restored, signal)) > 1e-12:
        raise SystemExit("ifft round trip failed")
    peak = dominant_frequency(signal, sample_rate)
    if abs(peak["frequency"] - 3.0) > 1e-9:
        raise SystemExit("dominant frequency wrong: %r" % peak)
    print("WHISP-445 SIGNAL OK: fft matches dft (max err %.1e), peak %.0f Hz" %
          (error, peak["frequency"]))


if __name__ == "__main__":
    main()
