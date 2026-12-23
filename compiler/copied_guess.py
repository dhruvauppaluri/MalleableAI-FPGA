"""Guesses copied from the text so far, and when to prefer them (ADR-0023).

The guess is what followed the latest earlier occurrence of the longest suffix of the text. It
replaces the network's when at least MATCH tokens matched and copies have been right more often than
the network where both had a guess. optimizer/serving/mix_study.py chose MATCH and KEEP.
"""
LONGEST = 32
MATCH, KEEP = 2, 0.8


class CopiedGuess:
    def __init__(self, text):
        self.text, self.last, self.network, self.copies = [], {}, 0.5, 0.5
        for token in text:
            self.add(token)

    def add(self, token):
        text = self.text
        for n in range(MATCH, min(LONGEST, len(text)) + 1):
            self.last[tuple(text[-n:])] = token
        text.append(token)

    def find(self):
        """The copied guess, or None."""
        for n in range(min(LONGEST, len(self.text)), MATCH - 1, -1):
            found = self.last.get(tuple(self.text[-n:]))
            if found is not None:
                return found
        return None

    def score(self, network_right, copy_right):
        self.network = KEEP * self.network + (1 - KEEP) * network_right
        self.copies = KEEP * self.copies + (1 - KEEP) * copy_right

    @property
    def better(self):
        return self.copies > self.network
