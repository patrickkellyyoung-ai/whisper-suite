"""Core Subsystem Interfaces & Contracts (Day 0 Lock for Frenzy 1 & Frenzy 2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator


class RuntimeState(str, Enum):
    CREATED = "CREATED"
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class CompatibilityLevel(str, Enum):
    DISCOVERED = "DISCOVERED"
    PARSED = "PARSED"
    ARCHITECTURE_RECOGNIZED = "ARCHITECTURE_RECOGNIZED"
    TENSORS_SUPPORTED = "TENSORS_SUPPORTED"
    BACKEND_SUPPORTED = "BACKEND_SUPPORTED"
    INFERENCE_VERIFIED = "INFERENCE_VERIFIED"


class SourceAvailability(str, Enum):
    AVAILABLE = "AVAILABLE"
    MISSING = "MISSING"
    CHANGED = "CHANGED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    INVALID = "INVALID"


@dataclass
class AtlasError(Exception):
    code: str
    subsystem: str
    message: str
    cause: str | None = None

    def __str__(self) -> str:
        return f"[{self.subsystem}:{self.code}] {self.message}" + (f" ({self.cause})" if self.cause else "")


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    offset: int
    nbytes: int
    shard_path: str


@dataclass
class CompatibilityReport:
    format_name: str
    architecture: str | None
    level: CompatibilityLevel
    supported: bool
    reasons: list[str] = field(default_factory=list)


class TensorSource(ABC):
    """Universal read-only zero-copy tensor source (GGUF or Safetensors)."""

    @abstractmethod
    def format_name(self) -> str: ...

    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...

    @abstractmethod
    def list_tensors(self) -> list[TensorInfo]: ...

    @abstractmethod
    def read_tensor_view(self, name: str) -> memoryview: ...

    @abstractmethod
    def close(self) -> None: ...


class ExecutionBackend(ABC):
    """Pluggable compute backend (CPU, Torch-CUDA, or Native Rust/CUDA)."""

    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def device_info(self) -> dict[str, Any]: ...

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> Any: ...

    @abstractmethod
    def unload_model(self, handle: Any) -> None: ...

    @abstractmethod
    def forward(self, handle: Any, token_ids: list[int], kv_cache: Any | None = None) -> Any: ...


class TokenizerAdapter(ABC):
    @abstractmethod
    def encode(self, text: str) -> list[int]: ...

    @abstractmethod
    def decode(self, token_ids: list[int]) -> str: ...

    @abstractmethod
    def eos_token_id(self) -> int | None: ...


class ModelArchitecture(ABC):
    @abstractmethod
    def arch_name(self) -> str: ...

    @abstractmethod
    def required_tensors(self, config: dict[str, Any]) -> list[str]: ...

    @abstractmethod
    def validate(self, source: TensorSource) -> CompatibilityReport: ...
