"""Acceptance tests for WHISP-445: ``std.signal`` FFT and moving-average helpers."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.signal_lib import (  # noqa: E402
    SignalError,
    apply_window,
    convolution,
    dft,
    dominant_frequency,
    exponential_moving_average,
    fft,
    fft_convolve,
    hamming,
    hann,
    ifft,
    magnitude,
    moving_average,
    next_power_of_two,
    phase,
    power_spectrum,
    rms,
)


def _assert_close(actual, expected, tol=1e-9):
    assert abs(actual - expected) <= tol, "%r != %r" % (actual, expected)


def _sinusoid(size, frequency, amplitude=1.0):
    return [amplitude * math.sin(2.0 * math.pi * frequency * index / size) for index in range(size)]


def test_fft_of_impulse_and_constant():
    assert fft([1, 0, 0, 0]) == [1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j]
    assert fft([1, 1, 1, 1]) == [4 + 0j, 0j, 0j, 0j]
    assert fft([2.0]) == [2.0 + 0j]


def test_fft_matches_direct_dft():
    for size in (2, 8, 16, 64):
        signal = [math.sin(0.7 * index) + 0.3 * math.cos(0.11 * index) for index in range(size)]
        transformed = fft(signal)
        reference = dft(signal)
        assert len(transformed) == size
        for got, want in zip(transformed, reference):
            _assert_close(got.real, want.real, 1e-9)
            _assert_close(got.imag, want.imag, 1e-9)


def test_ifft_round_trip_real_and_complex():
    signal = [math.cos(index / 3.0) for index in range(32)]
    restored = ifft(fft(signal))
    for got, want in zip(restored, signal):
        _assert_close(got.real, want, 1e-12)
        _assert_close(got.imag, 0.0, 1e-12)

    complex_signal = [complex(index % 3, index % 2) for index in range(8)]
    rebuilt = ifft(fft(complex_signal))
    for got, want in zip(rebuilt, complex_signal):
        _assert_close(got.real, want.real, 1e-12)
        _assert_close(got.imag, want.imag, 1e-12)


def test_parseval_energy_is_preserved():
    signal = [math.sin(index) + 0.5 for index in range(16)]
    spectrum = fft(signal)
    time_energy = math.fsum(value * value for value in signal)
    frequency_energy = math.fsum(abs(value) ** 2 for value in spectrum) / len(signal)
    _assert_close(time_energy, frequency_energy, 1e-9)
    two_sided = power_spectrum(signal)
    _assert_close(math.fsum(two_sided), time_energy, 1e-9)


def test_spectrum_helpers_and_dominant_frequency():
    size, rate, target = 32, 32.0, 4
    signal = _sinusoid(size, target)
    spectrum = fft(signal)
    magnitudes = magnitude(spectrum)
    assert len(magnitudes) == size
    assert max(range(size), key=lambda index: magnitudes[index]) in (target, size - target)
    angles = phase(spectrum)
    assert len(angles) == size and all(-math.pi <= angle <= math.pi for angle in angles)
    peak = dominant_frequency(signal, rate)
    _assert_close(peak["frequency"], float(target))
    _assert_close(peak["magnitude"], size / 2, 1e-6)
    assert peak["bin"] == float(target)


def test_padding_and_length_errors():
    with pytest.raises(SignalError) as error:
        fft([1, 2, 3])
    assert error.value.code == "length"
    padded = fft([1, 2, 3], pad=True)
    assert len(padded) == 4
    for got, want in zip(padded, dft([1, 2, 3, 0])):
        _assert_close(got.real, want.real)
        _assert_close(got.imag, want.imag)
    assert next_power_of_two(1) == 1
    assert next_power_of_two(17) == 32
    with pytest.raises(SignalError):
        next_power_of_two(0)
    with pytest.raises(SignalError):
        ifft([1, 2, 3])
    with pytest.raises(SignalError):
        dominant_frequency([1, 2, 3], 10.0)
    with pytest.raises(SignalError) as error:
        dominant_frequency([1, 0, 0, 0], 0)
    assert error.value.code == "sample_rate"


def test_convolution_matches_fft_convolution():
    left = [1.0, 2.0, 3.0]
    right = [0.0, 1.0, 0.5]
    expected = [0.0, 1.0, 2.5, 4.0, 1.5]
    direct = convolution(left, right)
    for got, want in zip(direct, expected):
        _assert_close(got, want)
    fast = fft_convolve(left, right)
    assert len(fast) == len(expected)
    for got, want in zip(fast, expected):
        _assert_close(got, want, 1e-12)
    long_left = [math.sin(index / 2) for index in range(33)]
    long_right = [1.0, -0.5, 0.25]
    reference = convolution(long_left, long_right)
    fast_long = fft_convolve(long_left, long_right)
    assert len(fast_long) == len(reference) == 35
    for got, want in zip(fast_long, reference):
        _assert_close(got, want, 1e-9)
    assert convolution([2], [3]) == [6.0]


def test_moving_average_trailing_and_centered():
    data = [1, 2, 3, 4, 5]
    assert moving_average(data, 1) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert moving_average(data, 2) == [1.5, 2.5, 3.5, 4.5]
    assert moving_average(data, 3) == [2.0, 3.0, 4.0]
    assert moving_average(data, 5) == [3.0]
    assert moving_average([1, 2, 3, 4], 3, centered=True) == [1.5, 2.0, 3.0, 3.5]
    assert moving_average([7], 1) == [7.0]


def test_ema_and_rms():
    assert exponential_moving_average([1, 2, 3], 0.5) == [1.0, 1.5, 2.25]
    smooth = exponential_moving_average([10, 10, 10], 0.25)
    assert smooth == [10.0, 10.0, 10.0]
    _assert_close(rms([3, 4]), math.sqrt(12.5))
    _assert_close(rms([-2, 2]), 2.0)


def test_windows():
    assert hann(1) == [1.0]
    assert hann(2) == [0.0, 0.0]
    assert hann(3) == pytest.approx([0.0, 1.0, 0.0])
    window = hann(5)
    _assert_close(window[0], 0.0)
    _assert_close(window[2], 1.0)
    assert window == pytest.approx(list(reversed(window)))
    assert hamming(2) == pytest.approx([0.08, 0.08])
    assert hamming(3) == pytest.approx([0.08, 1.0, 0.08])
    assert hamming(5)[2] == pytest.approx(1.0)
    assert apply_window([1, 2, 3], [1, 0, 0.5]) == [1.0, 0.0, 1.5]
    assert apply_window([2, 4], [1.0, 0.5]) == [2.0, 2.0]
    with pytest.raises(SignalError) as error:
        apply_window([1, 2], [1])
    assert error.value.code == "mismatch"
    with pytest.raises(SignalError):
        hann(0)


def test_moving_average_validation():
    with pytest.raises(SignalError) as error:
        moving_average([1, 2, 3], 0)
    assert error.value.code == "window"
    with pytest.raises(SignalError):
        moving_average([1, 2, 3], 4)
    with pytest.raises(SignalError):
        exponential_moving_average([1, 2], 0)
    with pytest.raises(SignalError):
        exponential_moving_average([1, 2], 1.5)


def test_input_validation():
    with pytest.raises(SignalError) as error:
        fft([])
    assert error.value.code == "empty"
    with pytest.raises(SignalError) as error:
        fft(["x", 1])
    assert error.value.code == "not_numeric"
    with pytest.raises(SignalError):
        fft([True])
    with pytest.raises(SignalError) as error:
        fft([math.nan])
    assert error.value.code == "not_finite"
    with pytest.raises(SignalError):
        convolution([], [1])
    with pytest.raises(SignalError):
        convolution([1], [])


def main() -> None:
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        check()
    print("WHISP-445 SIGNAL TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()
