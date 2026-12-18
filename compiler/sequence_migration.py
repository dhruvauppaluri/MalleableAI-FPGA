"""Plan packed DDR images for the default 37-bit paged sequence engine."""
from dataclasses import dataclass

from .isa import Instr


@dataclass(frozen=True)
class KVLayer:
    layer: int
    heads: int
    head_dim: int
    capacity: int
    ring: int | None = None

    def retained(self, length, beat):
        fields = self.layer, self.heads, self.head_dim, self.capacity
        if (any(type(value) is not int for value in fields)
                or not 0 <= self.layer < 32 or not 1 <= self.heads <= 255
                or self.head_dim not in (4, 8, 16, 32, 64, 128, 256)
                or self.head_dim * 4 % beat or not 1 <= self.capacity <= 4096):
            raise ValueError('unsupported migration geometry')
        if self.ring is None:
            if length > self.capacity:
                raise ValueError('history exceeds FULL capacity')
            return length
        if (type(self.ring) is not int or not self.capacity <= self.ring <= 4096
                or self.ring & (self.ring - 1)):
            raise ValueError('invalid WINDOW ring')
        return min(length, self.ring)


@dataclass(frozen=True)
class SequenceImage:
    """One host-owned allocation. Preserve this descriptor until restore completes.

    Slots must have matching layer descriptors at spill and restore. A caller
    may release the source only after every spill completion succeeds.
    """
    base: int
    positions: int
    layers: tuple[KVLayer, ...]
    beat: int = 32

    def __post_init__(self):
        if (type(self.beat) is not int or self.beat not in (8, 16, 32, 64, 128)
                or type(self.base) is not int or self.base < 16 << 30 or self.base % self.beat
                or type(self.positions) is not int or not 0 < self.positions < 1 << 24
                or not isinstance(self.layers, tuple) or not self.layers
                or any(not isinstance(item, KVLayer) for item in self.layers)):
            raise ValueError('invalid sequence image')
        if self.end > 80 << 30 or len({item.layer for item in self.layers}) != len(self.layers):
            raise ValueError('invalid layer allocation')

    @property
    def extents(self):
        """Return (layer, byte address, byte count) in transfer order."""
        address = self.base
        entries = []
        for item in self.layers:
            count = item.retained(self.positions, self.beat) * item.heads * item.head_dim * 8
            entries.append((item.layer, address, count))
            address += count
        return tuple(entries)

    @property
    def end(self):
        _, address, count = self.extents[-1]
        return address + count

    @property
    def blocks(self):
        slots = max(item.ring or item.capacity for item in self.layers)
        return (slots + 31) // 32

    def _commands(self, op, sequence):
        if type(sequence) is not int or not 1 <= sequence <= 4:
            raise ValueError('invalid sequence ID')
        return tuple(Instr(op, f'layer{layer}', dict(layer=layer, sequence=sequence,
                                                    positions=self.positions, address=address))
                     for layer, address, _ in self.extents)

    def spill(self, sequence):
        return self._commands('SEQ_SPILL', sequence)

    def restore(self, sequence, *, layers, beat=32):
        if layers != self.layers or type(beat) is not int or beat != self.beat:
            raise ValueError('restore geometry differs from spill')
        return self._commands('SEQ_RESTORE', sequence)
