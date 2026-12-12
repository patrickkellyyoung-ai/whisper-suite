import pytest
from atlas.errors import AtlasError, InvalidModelError, UnsupportedArchError, UnsupportedDtypeError, OutOfMemoryError, BackendFailureError, CancellationError, IOError


def test_invalid_model_error():
    error = InvalidModelError(cause='Model not found')
    assert error.code == 'INVALID_MODEL'
    assert error.subsystem == 'MODEL'
    assert error.message == 'Invalid model provided.'
    assert error.cause == 'Model not found'


def test_unsupported_arch_error():
    error = UnsupportedArchError(cause='Architecture not supported')
    assert error.code == 'UNSUPPORTED_ARCH'
    assert error.subsystem == 'ARCH'
    assert error.message == 'Unsupported architecture.'
    assert error.cause == 'Architecture not supported'


def test_unsupported_dtype_error():
    error = UnsupportedDtypeError(cause='Data type not supported')
    assert error.code == 'UNSUPPORTED_DTYPE'
    assert error.subsystem == 'DTYPE'
    assert error.message == 'Unsupported data type.'
    assert error.cause == 'Data type not supported'


def test_out_of_memory_error():
    error = OutOfMemoryError(cause='Memory limit exceeded')
    assert error.code == 'OOM'
    assert error.subsystem == 'MEMORY'
    assert error.message == 'Out of memory.'
    assert error.cause == 'Memory limit exceeded'


def test_backend_failure_error():
    error = BackendFailureError(cause='Backend crashed')
    assert error.code == 'BACKEND_FAILURE'
    assert error.subsystem == 'BACKEND'
    assert error.message == 'Backend failure.'
    assert error.cause == 'Backend crashed'


def test_cancellation_error():
    error = CancellationError(cause='Operation was cancelled')
    assert error.code == 'CANCELLATION'
    assert error.subsystem == 'CANCELLATION'
    assert error.message == 'Operation cancelled.'
    assert error.cause == 'Operation was cancelled'


def test_io_error():
    error = IOError(cause='File not found')
    assert error.code == 'IO_ERROR'
    assert error.subsystem == 'IO'
    assert error.message == 'Input/output error.'
    assert error.cause == 'File not found'
