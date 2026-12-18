"""Load, execute, poll and collect one compiled decoder program."""
from dataclasses import dataclass
from typing import Protocol

from .decoder import DecoderProgram


@dataclass(frozen=True)
class Result:
    observations: dict[str, tuple[int, ...]]
    counters: tuple[dict[str, int], ...]
    cycles: tuple[int, ...]


class Transport(Protocol):
    """A run owns its buffers through completion. Poll raises on device error."""
    def load(self, program: DecoderProgram) -> None: ...
    def execute(self) -> None: ...
    def poll(self) -> bool: ...
    def collect(self) -> Result: ...
    def close(self) -> None: ...
