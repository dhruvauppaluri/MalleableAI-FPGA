"""Plan writes to a command_ring instance. No device access or cursor mutation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Publication:
    writes: tuple[tuple[int, bytes], ...]
    count: int
    producer: int


SLOT_BYTES = 32


def encode(commands):
    """The ring slots of a list of commands."""
    if any(type(word) is not int or not 0 <= word < 2**128 for word in commands):
        raise ValueError('invalid 128-bit command')
    return b''.join(word.to_bytes(SLOT_BYTES, 'little') for word in commands)


def publish(commands, *, base, slots, producer, consumer):
    """Produce up to two contiguous writes followed by a cursor publication.

    The host must make both writes visible before updating the producer.
    The consumer signals fetched storage, never completed work. Use SYNC
    completions to determine when model results may be read.
    """
    return publish_encoded(encode(commands[:slots] if type(slots) is int and slots > 0 else commands),
                           base=base, slots=slots, producer=producer, consumer=consumer)


def publish_encoded(data, *, base, slots, producer, consumer):
    """publish() for commands that encode() has already laid out."""
    if (type(slots) is not int or slots < 2 or slots & (slots-1) or
            type(base) is not int or base < 0 or base % 32 or base+slots*32 > 2**34):
        raise ValueError('invalid command ring geometry')
    if any(type(c) is not int or not 0 <= c < slots*2 for c in (producer, consumer)):
        raise ValueError('invalid cursor')
    occupied = (producer-consumer) % (2*slots)
    if occupied > slots:
        raise ValueError('inconsistent cursor distance')
    count = min(len(data) // SLOT_BYTES, slots-occupied)
    offset = producer % slots
    boundary = min(count, slots-offset)
    writes = []
    for first, stop, slot in ((0, boundary, offset), (boundary, count, 0)):
        if first < stop:
            writes.append((base + SLOT_BYTES*slot, bytes(data[SLOT_BYTES*first:SLOT_BYTES*stop])))
    return Publication(tuple(writes), count, (producer+count) % (2*slots))
