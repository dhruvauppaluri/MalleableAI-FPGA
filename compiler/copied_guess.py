"""Guesses copied from the text so far, and when to prefer them (ADR-0023).

The guess is what followed the latest earlier occurrence of the longest suffix of the text. It
replaces the network's when at least MATCH tokens matched and copies have been right more often than
the network where both had a guess. optimizer/serving/mix_study.py chose MATCH and KEEP. A `memory` dict (suffix to next
token) may be shared between requests, and `longest` bounds the suffix length stored and looked up; the defaults are the card's.
"""
LONGEST = 32
MATCH, KEEP = 2, 0.8


class CopiedGuess:
    def __init__(self, text, memory=None, longest=LONGEST):
        self.text, self.longest, self.network, self.copies = [], longest, 0.5, 0.5
        self.last = {} if memory is None else memory
        for token in text:
            self.add(token)

    def add(self, token):
        text = self.text
        for n in range(MATCH, min(self.longest, len(text)) + 1):
            self.last[tuple(text[-n:])] = token
        text.append(token)

    def find(self, *then):
        """The copied guess, or None. `then` are tokens taken to follow the text."""
        end = [*self.text[-self.longest:], *then]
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


def plan(copied, words, lead_wanted, best, other, lead, ahead):
    """What lanes B and C carry in a step of three positions (ADR-0027): (kind, source of B, of C, token of B, of C).

    A chain puts the token after B on lane C, a fork another candidate for B's own place. `best`, `other` and
    `ahead` are entries of the word list `words`; copies come from the text itself.
    """
    first, second, third = words[best], words[other], words[ahead]
    copy = None if copied is None else copied.find()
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
