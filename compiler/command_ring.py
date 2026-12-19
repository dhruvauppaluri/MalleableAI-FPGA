"""Plan writes to a command_ring instance. No device access or cursor mutation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Publication:
    writes: tuple[tuple[int, bytes], ...]
    count: int
    producer: int


def publish(commands, *, base, slots, producer, consumer):
    """Produce up to two contiguous writes followed by a cursor publication.

    The host must make both writes visible before updating the producer.
    The consumer signals fetched storage, never completed work. Use SYNC
    completions to determine when model results may be read.
    """
    if (type(slots) is not int or slots < 2 or slots & (slots-1) or
            type(base) is not int or base < 0 or base % 32 or base+slots*32 > 2**34):
        raise ValueError('invalid command ring geometry')
    if any(type(c) is not int or not 0 <= c < slots*2 for c in (producer, consumer)):
        raise ValueError('invalid cursor')
    occupied = (producer-consumer) % (2*slots)
    if occupied > slots:
        raise ValueError('inconsistent cursor distance')
    count = min(len(commands), slots-occupied)
    offset = producer % slots
    boundary = min(count, slots-offset)
    writes = []
    for first, stop, slot in ((0, boundary, offset), (boundary, count, 0)):
        if first < stop:
            data = bytearray()
            for word in commands[first:stop]:
                if type(word) is not int or not 0 <= word < 2**128:
                    raise ValueError('invalid 128-bit command')
                data.extend(word.to_bytes(32, 'little'))
            writes.append((base + 32*slot, bytes(data)))
    return Publication(tuple(writes), count, (producer+count) % (2*slots))
