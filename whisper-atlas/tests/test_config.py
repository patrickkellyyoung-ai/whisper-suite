import pytest
from atlas.config import AtlasConfig


def test_valid_config():
    config = AtlasConfig(model_roots=['/models'], ports=[8080], thread_counts=2, gpu_limits=1)
    result = config.validate()  # Should not raise an exception
    assert result is None


def test_invalid_ports():
    config = AtlasConfig(model_roots=['/models'], ports=[-1], thread_counts=2, gpu_limits=1)
    with pytest.raises(ValueError, match='Invalid ports: must be non-negative') as exc:
        config.validate()


    assert isinstance(exc.value, ValueError)
def test_invalid_thread_count():
    config = AtlasConfig(model_roots=['/models'], ports=[8080], thread_counts=-1, gpu_limits=1)
    with pytest.raises(ValueError, match='Invalid thread count: must be non-negative') as exc:
        config.validate()


    assert isinstance(exc.value, ValueError)
def test_invalid_gpu_limit():
    config = AtlasConfig(model_roots=['/models'], ports=[8080], thread_counts=2, gpu_limits=-1)
    with pytest.raises(ValueError, match='Invalid GPU limit: must be non-negative') as exc:
        config.validate()


    assert isinstance(exc.value, ValueError)
def test_empty_model_roots():
    config = AtlasConfig(model_roots=[], ports=[8080], thread_counts=2, gpu_limits=1)
    with pytest.raises(ValueError, match='Model roots cannot be empty') as exc:
        config.validate()
    assert isinstance(exc.value, ValueError)
