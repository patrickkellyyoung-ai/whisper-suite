class AtlasError(Exception):
    """Base class for all Atlas errors."""
    def __init__(self, code, subsystem, message, cause=None):
        super().__init__(message)
        self.code = code
        self.subsystem = subsystem
        self.message = message
        self.cause = cause

class InvalidModelError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='INVALID_MODEL', subsystem='MODEL', message='Invalid model provided.', cause=cause)

class UnsupportedArchError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='UNSUPPORTED_ARCH', subsystem='ARCH', message='Unsupported architecture.', cause=cause)

class UnsupportedDtypeError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='UNSUPPORTED_DTYPE', subsystem='DTYPE', message='Unsupported data type.', cause=cause)

class OutOfMemoryError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='OOM', subsystem='MEMORY', message='Out of memory.', cause=cause)

class BackendFailureError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='BACKEND_FAILURE', subsystem='BACKEND', message='Backend failure.', cause=cause)

class CancellationError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='CANCELLATION', subsystem='CANCELLATION', message='Operation cancelled.', cause=cause)

class IOError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code='IO_ERROR', subsystem='IO', message='Input/output error.', cause=cause)
