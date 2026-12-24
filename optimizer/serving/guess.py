"""When to guess the next token: policies scored on real greedy output.

A turn processes the latest token. It can also carry a guess for the token after it, at
`c` times the price. A right guess yields two tokens, a wrong one is discarded, so the text
never changes and one pass over it scores any policy exactly.
"""
import numpy as np

LONGEST = 32


def guesses(prompt, output):
    """For each turn: was the guess right, how many tokens matched, how often the guess was seen.

    The guess for position t+1 is what followed the most recent occurrence of the longest
    suffix (up to LONGEST tokens) of the text up to t. Nothing later is used."""
    text, last, counts = list(prompt) + list(output), {}, {}
    first, rows = len(prompt), []
    for t in range(len(text) - 1):
        for n in range(1, min(LONGEST, t) + 1):          # contexts that end at t-1 are now followed by text[t]
            key = tuple(text[t - n:t])
            last[key] = text[t]
            counts[key, text[t]] = counts.get((key, text[t]), 0) + 1
        if t < first:                                    # output[0] comes from the prompt itself
            continue
        match, guess, seen = 0, None, 0
        for n in range(min(LONGEST, t + 1), 0, -1):
            key = tuple(text[t + 1 - n:t + 1])
            if key in last:
                match, guess = n, last[key]
                seen = counts[key, guess]
                break
        rows.append((guess == text[t + 1], match, min(seen, 4)))
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def hindsight(hit, c):
    """Least possible time for a text, with every guess known in advance."""
    n = len(hit)
    v = np.zeros(n + 2)
    for t in range(n - 1, -1, -1):
        v[t] = min(1 + v[t + 1], c + v[t + 1 + hit[t]])
    return v[0]


def elapsed(hit, use, c):
    """Time of a text when turn t guesses iff use[t]; a right guess skips the next turn."""
    t = time = 0
    while t < len(hit):
        time += c if use[t] else 1
        t += 1 + (use[t] and hit[t])
    return time


def run_length(hit):
    """Right guesses in a row before each turn."""
    out, n = np.empty(len(hit), int), 0
    for t, x in enumerate(hit):
        out[t] = n
        n = n + 1 if x else 0
    return out


def running_average(hit, decay, start):
    """The estimate before each turn; every guess is checked afterwards, even an unused one."""
    out, h = np.empty(len(hit)), start
    for t, x in enumerate(hit):
        out[t] = h
        h = decay * h + (1 - decay) * x
    return out


INPUTS = 5


def features(rows):
    """What is known before each turn: the last outcome, and the present guess's match."""
    hit, match, seen = rows[:, 0], rows[:, 1], rows[:, 2]
    return np.stack([np.r_[0, hit[:-1]] * 2.0 - 1, np.log2(1 + match) / 5, seen / 4, match == 0, match == 1], 1).astype(np.float32)
