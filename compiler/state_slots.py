"""Plan independent STATE slots and copy committed snapshots directly or via scratch."""
from dataclasses import dataclass

from .codegen import SEQ_FIELDS, SEQ_MODES, seq_geometry
from .isa import Instr


@dataclass(frozen=True)
class StateSlot:
    layer: int
    base: int
    words: int
    stride: int

    @property
    def end(self):
        return self.base + self.stride + self.words * 4

    def configure(self, *, head_dim=8, lanes=4, stream_bytes=32, layers=32, address_bits=34):
        if (not all(type(v) is int for v in (self.layer, self.base, self.words, self.stride,
                                             head_dim, lanes, stream_bytes, layers, address_bits))
                or not 0 <= self.layer < layers <= 256 or not 32 <= address_bits <= 64
                or stream_bytes not in (8, 16, 32, 64, 128)
                or head_dim not in (4, 8, 16, 32, 64, 128, 256)
                or lanes not in (1, 2, 4, 8) or min(lanes, head_dim) > stream_bytes // 4
                or not 0 < self.words <= 65535 or self.words % min(lanes, head_dim)
                or self.base < 0 or self.base % stream_bytes or self.stride % stream_bytes
                or self.stride < self.words * 4 or self.end > 1 << address_bits):
            raise ValueError('invalid STATE slot geometry')
        fields = dict(key_base=self.base, head_stride=self.stride, capacity=self.words,
                      geometry=seq_geometry(1, head_dim, SEQ_MODES['state'], 0))
        return tuple(Instr('SEQ_CFG', f'slot{self.layer}.{name}',
                           dict(layer=self.layer, field=SEQ_FIELDS[name], value=value))
                     for name, value in fields.items())

    def transfer(self, operation, local):
        if (operation not in ('SEQ_READ', 'SEQ_WRITE') or type(local) is not int
                or not 0 <= local < local + self.words <= 65536):
            raise ValueError('invalid whole-slot transfer')
        return Instr(operation, f'slot{self.layer}', dict(layer=self.layer, local=local, words=self.words))

    def snapshot(self, destination, local=None, **geometry):
        """Copy a committed slot to a configured, disjoint destination.

        Omit local for a direct snapshot to a clean destination. Supplying
        a scratch interval selects the explicit three-command sequence.
        """
        self.configure(**geometry)
        destination.configure(**geometry)
        if (self.words != destination.words or self.layer == destination.layer
                or self.base < destination.end and destination.base < self.end):
            raise ValueError('incompatible STATE snapshot')
        if local is None:
            return (Instr('SEQ_COPY', 'snapshot', dict(layer=self.layer,
                                                       destination_layer=destination.layer)),)
        return (self.transfer('SEQ_READ', local), destination.transfer('SEQ_WRITE', local),
                Instr('SEQ_COMMIT', 'publish_snapshot', dict(layer=destination.layer)))
