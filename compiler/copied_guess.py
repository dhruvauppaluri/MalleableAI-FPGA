"""Guesses copied from the text so far, and when to prefer them (ADR-0023).

The guess is what followed the latest earlier occurrence of the longest suffix of the text. It
replaces the network's when at least MATCH tokens matched and copies have been right more often than
the network where both had a guess. optimizer/serving/mix_study.py chose MATCH and KEEP. A `memory` dict (suffix to next
token) may be shared between requests, and `longest` bounds the suffix length stored and looked up; the defaults are the card's.
CopyMemory is a bounded suffix memory for one user and one model, kept only in memory; KeptCopies uses it only while its
guesses have been right (trust above `needed`), and its own copies otherwise.
"""
from bisect import bisect_right
import json
from pathlib import Path

LONGEST = 32
MATCH, KEEP = 2, 0.8
KEPT_LONGEST, KEPT_NEEDED, KEPT_DECAY = 8, 0.7, 0.9


class CopiedGuess:
    def __init__(self, text, memory=None, longest=LONGEST):
        self.text, self.longest, self.network, self.copies = [], longest, 0.5, 0.5
        self.last, self.whole = {} if memory is None else memory, memory is None
        self.waiting = 0                           # tokens at the end of the text whose suffixes are not in `last` yet
        for token in text:
            self.add(token)
        self.enter()

    def add(self, token):
        self.text.append(token)
        self.waiting += 1
        if self.waiting > 8 or not self.whole:
            self.enter()

    def enter(self):
        """Note what followed the suffixes before the latest tokens. The slow part of `add`: a driver does it while the card works."""
        text = self.text
        for end in range(len(text) - self.waiting, len(text)):
            for n in range(MATCH, min(self.longest, end) + 1):
                self.last[tuple(text[end - n:end])] = text[end]
        self.waiting = 0

    def _after(self, suffix):
        text, n = self.text, len(suffix)
        for end in range(len(text) - 1, len(text) - 1 - self.waiting, -1):
            if n <= end and text[end - n:end] == suffix:
                return text[end]
        return self.last.get(tuple(suffix))

    def find(self, *then):
        """The copied guess, or None. `then` are tokens taken to follow the text."""
        end = [*self.text[-self.longest:], *then]
        if self.whole:                             # a suffix that came before did so with every shorter one: halve instead of trying all
            low, high = MATCH, min(self.longest, len(end))
            best = self._after(end[-low:]) if high >= low else None
            while best is not None and low < high:
                n = (low + high + 1) // 2
                found = self._after(end[-n:])
                if found is None:
                    high = n - 1
                else:
                    low, best = n, found
            return best
        for n in range(min(self.longest, len(end)), MATCH - 1, -1):
            found = self.last.get(tuple(end[-n:]))
            if found is not None:
                return found
        return None

    def score(self, network_right, copy_right):
        self.network = KEEP * self.network + (1 - KEEP) * network_right
        self.copies = KEEP * self.copies + (1 - KEEP) * copy_right

    @property
    def better(self):
        return self.copies > self.network


class OnlyCopies(CopiedGuess):
    """Copied guesses without a network, for comparison: where nothing can be copied the lanes carry `filler`, a token that no text has."""
    better = True

    def __init__(self, text, filler):
        super().__init__(text)
        self.filler = filler

    def find(self, *then):
        found = None if then and then[-1] == self.filler else super().find(*then)
        return self.filler if found is None else found


class CopyMemory:
    """Suffix to next token for one user and one model, at most `limit` suffixes; the newer half is kept when full."""
    def __init__(self, limit=1_000_000):
        if limit < 2:
            raise ValueError('a copy memory holds at least two suffixes')
        self.limit, self.new, self.old = limit, {}, {}

    def __setitem__(self, key, token):
        if len(self.new) >= self.limit // 2:
            self.old, self.new = self.new, {}
        self.new[key] = token

    def get(self, key):
        found = self.new.get(key)
        return self.old.get(key) if found is None else found

    def clear(self):
        self.new.clear()
        self.old.clear()

    def __len__(self):
        return len(self.new) + len(self.old)


class KeptCopies:
    """CopiedGuess of the request, and of a memory kept between requests, used only while its guesses have been right."""
    def __init__(self, text, memory, needed=KEPT_NEEDED):
        self.own = CopiedGuess(text)
        self.kept = CopiedGuess(text, memory=memory, longest=KEPT_LONGEST)
        self.needed, self.trust = needed, 0.0

    def add(self, token):
        guess = self.kept.find()
        if guess is not None:
            self.trust = KEPT_DECAY * self.trust + 0.1 * (guess == token)
        self.own.add(token)
        self.kept.add(token)

    def find(self, *then):
        return (self.kept if self.trust > self.needed else self.own).find(*then)

    def score(self, network_right, copy_right):
        self.own.score(network_right, copy_right)

    @property
    def better(self):
        return self.own.better

    @property
    def text(self):
        return self.own.text


class StepRule:
    """Which of the possible steps to take, from how often each kept its tokens in the past (made by live/choice.py).

    A place of the table is: how far the guess leads its runner-up, what the copied guess says (none; the same; another; each with
    or without a copy of the token after it), whether copies have been better lately, and how far the guess after the guess leads its own.
    An entry is the best kind of step there. Only the speed depends on it, never the text.
    """
    KINDS = 4                                      # guess and the guess after it, two candidates, copy and the copy after it, copy and guess

    def __init__(self, edges, edges_ahead, table, lead_scale=1.0, ahead_scale=1.0):
        self.edges = [round(e * lead_scale * 65536) for e in edges]                 # natural logarithms to differences of integer scores
        self.edges_ahead = [round(e * ahead_scale * 65536) for e in edges_ahead]
        self.table = table
        if (len(table) != len(edges) + 1 or any(len(a) != 5 or any(len(b) != 2 or any(len(c) != len(edges_ahead) + 1 or not all(0 <= k < self.KINDS for k in c)
                for c in b) for b in a) for a in table)):
            raise ValueError('invalid table of steps')

    @classmethod
    def load(cls, path, lead_wanted):
        """From a file of live/choice.py, for guessers whose fixed threshold of ln 2 is `lead_wanted`."""
        found = json.loads(Path(path).read_text())
        scale = lead_wanted / 65536 / 0.6931
        return cls(found['edges'], found['edges_ahead'], found['table'], scale, scale * found['ahead_scale'])

    def kind(self, lead, state, better, sure):
        return self.table[bisect_right(self.edges, lead)][state][better][bisect_right(self.edges_ahead, sure)]


def plan(copied, words, lead_wanted, best, other, lead, ahead, sure=None, rule=None):
    """What lanes B and C carry in a step of three positions (ADR-0027): (kind, source of B, of C, token of B, of C).

    A chain puts the token after B on lane C, a fork another candidate for B's own place. `best`, `other` and
    `ahead` are entries of the word list `words`; copies come from the text itself.
    """
    first, second, third = words[best], words[other], words[ahead]
    copy = None if copied is None else copied.find()
    if rule is not None:
        after = None if copy is None else copied.find(copy)
        state = 0 if copy is None else 1 + 2 * (copy != first) + (after is not None)
        kind = rule.kind(lead, state, copy is not None and bool(copied.better), sure)
        if kind == 2 and after is not None:
            return 'chain', 'copy', 'copy2', copy, after
        if kind == 3 and state > 2:
            return 'fork', 'copy', 'guess', copy, first
        if kind == 0:
            return 'chain', 'guess', 'ahead', first, third
        return ('fork', 'guess', 'copy', first, copy) if state > 2 else ('fork', 'guess', 'other', first, second)
    if copy is not None and copied.better:
        after = copied.find(copy)
        if after is not None:
            return 'chain', 'copy', 'copy2', copy, after
        if copy != first:
            return 'fork', 'copy', 'guess', copy, first
    if lead >= lead_wanted:
        return 'chain', 'guess', 'ahead', first, third
    if copy is not None and copy != first:
        return 'fork', 'guess', 'copy', first, copy
    return 'fork', 'guess', 'other', first, second


def outcome(kind, tokens, second, third):
    """(tokens kept, lane the text goes on from) of a step whose lanes picked `tokens`."""
    if tokens[0] == second:
        return (3, 2) if kind == 'chain' and tokens[1] == third else (2, 1)
    return (2, 2) if kind == 'fork' and tokens[0] == third else (1, 0)
