"""The guesser of ADR-0023: exact reference, weights and word list."""
import numpy as np

from .scaled_integer import Q, ScaledIntegerDecoder, scaled_rows

MATRICES = ('hidden', 'token', 'gate', 'up', 'down', 'words')
NORMS = ('first', 'last')
LEAD = round(0.6931 * 65536)                       # ln 2: look ahead when the best word leads the next by this


class GuesserReference(ScaledIntegerDecoder):
    """weights: the MATRICES (rows x columns) and NORMS (gains) by name; words: a token id a row of `words`.

    A matrix `middle<n>` adds the state after layer n, at unit RMS, to the inputs. `guess` then takes
    those states by layer.

    Tensors named `ahead.<name>` add the second guesser of ADR-0027, for the token after the guess: the
    same MATRICES, NORMS and inner state, its `token` reading the guess, and `ahead.note`, which reads the
    first guesser's last normalized vector. `lead_scale` turns score differences into natural logarithms.
    """

    def __init__(self, weights, words, epsilon, lead_scale=1.0):
        second = {name[6:]: value for name, value in weights.items() if name.startswith('ahead.')}
        weights = {name: value for name, value in weights.items() if not name.startswith('ahead.')}
        self.middles = sorted(int(name[6:]) for name in weights if name.startswith('middle') and name[6:].isdigit())
        middles = [f'middle{layer}' for layer in self.middles]
        if set(weights) != {*MATRICES, *NORMS, *middles} or 0 in self.middles or second and set(second) != {*weights, 'note'}:
            raise ValueError('a guesser has the matrices and norms of ADR-0023')
        self.second = bool(second)
        self.lead = min(2**31 - 1, max(0, round(LEAD * lead_scale)))
        weights.update({'ahead.' + name: value for name, value in second.items()})
        weights = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        width = len(weights['first'])
        self.words = [int(w) for w in words]
        for name, value in weights.items():
            kind = name.removeprefix('ahead.')
            rows = () if kind in NORMS else (len(self.words) if kind == 'words' else width,)
            if value.shape != (*rows, width) or not np.all(np.isfinite(value)):
                raise ValueError('invalid guesser tensor: ' + name)
        if not self.words or min(self.words) < 0 or len(set(self.words)) != len(self.words):
            raise ValueError('invalid word list')
        self.spec, self.epsilon, self.native_projection = {}, epsilon, None
        norms = [name for name in weights if name.removeprefix('ahead.') in NORMS]
        self.matrices = {name: scaled_rows(weights[name]) for name in weights if name not in norms}
        self.constants = {name: np.rint(weights[name] * Q).astype(np.int32) for name in norms}
        if middles:
            self.constants['unit'] = np.full(width, Q, dtype=np.int32)
        self.exponential = self.gate_table = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)
        self.trace, self.projection_trace = {}, {}

    def scores(self, hidden, embedding, middle=None, prefix='', note=None):
        """The scores of all words, and the last normalized vector."""
        total = self.project(prefix + 'hidden', hidden) + self.project(prefix + 'token', embedding)
        for layer in self.middles:
            total = total + self.project(f'{prefix}middle{layer}', self.norm(middle[layer], 'unit'))
        if note is not None:
            total = total + self.project(prefix + 'note', note)
        x = self.norm(total, prefix + 'first')
        y = x + self.project(prefix + 'down', self.swiglu(self.project(prefix + 'gate', x), self.project(prefix + 'up', x)))
        z = self.norm(y, prefix + 'last')
        return self.project(prefix + 'words', z), z

    def guess(self, hidden, embedding, middle=None):
        """The index of the guessed word. Inputs are Q16 vectors."""
        return int(np.argmax(self.scores(hidden, embedding, middle)[0]))

    def guess_two(self, hidden, embedding, middle, table, sure=False):
        """(guess, second choice, lead of the guess, guess for the token after the guess, with `sure` also that one's lead). `table` holds the
        Q16 embedding of every word of the list."""
        scores, note = self.scores(hidden, embedding, middle)
        order = np.argsort(-scores.astype(np.int64), kind='stable')
        best, other = int(order[0]), int(order[1])
        ahead, _ = self.scores(hidden, table[best], middle, 'ahead.', note)
        found = best, other, min(int(scores[best]) - int(scores[other]), 2**31 - 1), int(np.argmax(ahead))
        if not sure:
            return found
        top = np.partition(ahead.astype(np.int64), -2)[-2:]
        return *found, min(int(top[1] - top[0]), 2**31 - 1)
