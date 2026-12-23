"""The guesser of ADR-0023: exact reference, weights and word list."""
import numpy as np

from .scaled_integer import Q, ScaledIntegerDecoder, scaled_rows

MATRICES = ('hidden', 'token', 'gate', 'up', 'down', 'words')
NORMS = ('first', 'last')


class GuesserReference(ScaledIntegerDecoder):
    """weights: the MATRICES (rows x columns) and NORMS (gains) by name; words: a token id a row of `words`.

    A matrix `middle<n>` adds the state after layer n, at unit RMS, to the inputs. `guess` then takes
    those states by layer.
    """

    def __init__(self, weights, words, epsilon):
        self.middles = sorted(int(name[6:]) for name in weights if name.startswith('middle') and name[6:].isdigit())
        middles = [f'middle{layer}' for layer in self.middles]
        if set(weights) != {*MATRICES, *NORMS, *middles} or 0 in self.middles:
            raise ValueError('a guesser has the matrices and norms of ADR-0023')
        weights = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        width = len(weights['first'])
        self.words = [int(w) for w in words]
        for name, value in weights.items():
            rows = () if name in NORMS else (len(self.words) if name == 'words' else width,)
            if value.shape != (*rows, width) or not np.all(np.isfinite(value)):
                raise ValueError('invalid guesser tensor: ' + name)
        if not self.words or min(self.words) < 0 or len(set(self.words)) != len(self.words):
            raise ValueError('invalid word list')
        self.spec, self.epsilon, self.native_projection = {}, epsilon, None
        self.matrices = {name: scaled_rows(weights[name]) for name in (*MATRICES, *middles)}
        self.constants = {name: np.rint(weights[name] * Q).astype(np.int32) for name in NORMS}
        if middles:
            self.constants['unit'] = np.full(width, Q, dtype=np.int32)
        self.exponential = self.gate_table = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)
        self.trace, self.projection_trace = {}, {}

    def guess(self, hidden, embedding, middle=None):
        """The index of the guessed word. Inputs are Q16 vectors."""
        total = self.project('hidden', hidden) + self.project('token', embedding)
        for layer in self.middles:
            total = total + self.project(f'middle{layer}', self.norm(middle[layer], 'unit'))
        x = self.norm(total, 'first')
        y = x + self.project('down', self.swiglu(self.project('gate', x), self.project('up', x)))
        return int(np.argmax(self.project('words', self.norm(y, 'last'))))
