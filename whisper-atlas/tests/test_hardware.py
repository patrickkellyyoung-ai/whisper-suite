import pytest
import json
from atlas.hardware import detect_hardware


def test_detect_hardware():
    hardware_info = detect_hardware()
    assert 'OS' in hardware_info
    assert 'CPU Cores' in hardware_info
    assert 'Total RAM' in hardware_info
    assert 'GPUs' in hardware_info
    assert isinstance(hardware_info['GPUs'], list)

    # Check if the GPU information is correct
    for gpu in hardware_info['GPUs']:
        assert 'name' in gpu
        assert 'total_memory' in gpu
        assert 'free_memory' in gpu
