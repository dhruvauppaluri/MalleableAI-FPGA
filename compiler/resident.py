"""A program that stays on the card and serves one request after another (ADR-0028).

The model is loaded once. A request then costs its new tokens: they are written to the card's memory, and the parts of the
program that read and continue them run at their positions. Tokens that the cache still holds from the request before,
such as the conversation so far, are not read again. Results are those of a program made for the request alone.
"""
from dataclasses import dataclass, replace
import struct
import time

from .command_ring import encode
from .decoder import ResidentSteps
from .guesser_list import apply, patch


@dataclass(frozen=True)
class Answer:
    text: list                                     # the first token is picked by the prompt
    kinds: list                                    # as Card.generate gives them
    kept: int                                      # tokens of the prompt that the cache already held
    prompt_cycles: int
    step_cycles: tuple
    first_seconds: float                           # from the call to the first token, on the host's clock
    list_seconds: float                            # of which changing the word list


class Resident:
    """One card, one program and at most one conversation in its cache. `rows`, a ListRows, allows word lists."""

    def __init__(self, card, program, rows=None, *, timeout=60.0):
        if not isinstance(program.live, ResidentSteps):
            raise ValueError('expected a resident program')
        self.card, self.rows, self.timeout = card, rows, timeout
        self._image = bytearray(memoryview(program.memory).cast('B')) if isinstance(program.memory, (memoryview, bytes)) else bytearray(
            struct.pack(f'<{len(program.memory)}I', *program.memory))
        self.program = replace(program, memory=memoryview(self._image).cast('I'))
        self._starts = {key: encode(part) for key, part in program.live.starts.items()}
        self._ready = False
        self.load()

    def load(self):
        """Put the program on the card, also after an error."""
        self._ready, self._held, self._loose = False, [], []
        card = self.card
        if card._state in ('running', 'failed'):
            card.reset()
            card._state = 'complete'
        card.load(self.program)
        card.execute()
        end = time.monotonic() + self.timeout
        while not card.poll():
            if time.monotonic() > end:
                raise RuntimeError('the program did not start')
        self._ready = True

    def forget(self):
        """Read the next request from its first token. What the cache holds is overwritten, not erased."""
        self._held, self._loose = [], []

    def kept(self, prompt):
        """How many tokens of `prompt` the cache holds, in places that hold just those."""
        count, most = 0, min(len(self._held), len(prompt) - 1)
        while count < most and self._held[count] == prompt[count]:
            count += 1
        while count in self._loose:
            count -= 1
        return count

    def use_words(self, words):
        """Change the word list between two requests: writes only what differs."""
        if self.rows is None:
            raise ValueError('changing the word list needs the rows of the words')
        program, writes = patch(self.program, words, self.rows)
        for address, data in writes:
            self.card._store(address, data)
        apply(self._image, writes)
        self.program = program

    def plain(self, prompt, tokens):
        """The same without any guess, one position at a time: (text, cycles of every step). The host only waits."""
        card, prompt, live = self.card, [int(token) for token in prompt], self.program.live
        if not self._ready or tokens < 1 or not prompt or len(prompt) + tokens > live.capacity:
            raise ValueError('not ready, or the prompt does not fit')
        self._ready, kept, before = False, self.kept(prompt), len(card._stamps)
        self._held, self._loose = self._held[:kept], [p for p in self._loose if p < kept]
        card._store(4 * (live.tokens + kept), struct.pack(f'<{len(prompt) - kept}I', *prompt[kept:]))
        parts, syncs = live.prompt(kept, len(prompt))
        card._extend(parts + [live.part('plain', len(prompt) + i) for i in range(tokens)], syncs + tokens, stamp=True)
        end = time.monotonic() + self.timeout
        while not card.poll():
            if time.monotonic() > end:
                raise RuntimeError('the run did not end')
        read = card.windows.memory_read
        text = [struct.unpack('<I', read(4 * live.outcome, 4))[0], *struct.unpack(f'<{tokens}I', read(4 * (live.tokens + len(prompt) + 1), 4 * tokens))]
        self._held, self._ready = prompt + text[:-1], True
        stamps = [card._start, *card._stamps[before:]]
        return text, tuple(b - a for a, b in zip(stamps, stamps[1:]))[syncs:]

    def ask(self, prompt, tokens, *, copied=None, rule=None, words=None, stop=()):
        """Generate `tokens` more tokens than the prompt's own, or up to one of `stop`. The last step may go up to two further."""
        began, card, prompt = time.monotonic(), self.card, [int(token) for token in prompt]
        live = self.program.live
        if not self._ready:
            raise RuntimeError('the last request failed: load the program again')
        if tokens < 1 or not prompt or len(prompt) + tokens + 2 > live.capacity:
            raise ValueError(f'a prompt and its answer have {live.capacity - 2} positions')
        if min(prompt) < 0 or max(prompt) >= live.vocab:
            raise ValueError('not a token')
        self._ready = False                        # until this request has ended well
        if words is not None:
            self.use_words(words)
        listed, kept, before = time.monotonic(), self.kept(prompt), len(card._stamps)
        self._held, self._loose = self._held[:kept], [p for p in self._loose if p < kept]
        card._store(4 * (live.tokens + kept), struct.pack(f'<{len(prompt) - kept}I', *prompt[kept:]))
        parts, syncs = live.prompt(kept, len(prompt))
        card._extend(parts, syncs, stamp=True)
        first = []

        def step(position, kind, behind):
            if not first:
                first.append(time.monotonic())
            return live.part((kind, behind), position)
        text, kinds, position, behind, loose = card._steps_of_three(self.program, self._starts, step, len(prompt), tokens,
                                                                    copied, rule, self.timeout, stop)
        self._held = (prompt + text)[:position - behind]
        self._loose += [p for p in loose if p <= len(self._held)]
        self._ready = True
        stamps = [card._start, *card._stamps[before:]]
        cycles = tuple(b - a for a, b in zip(stamps, stamps[1:]))
        return Answer(text, kinds, kept, sum(cycles[:syncs]), cycles[syncs:], (first or [time.monotonic()])[0] - began, listed - began)
