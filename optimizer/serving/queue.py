"""Request streams and scheduling policies over the queue model in queue.c.

Times are in milliseconds. `COST` holds the time of a turn as a line in the context
length; replace it with a fit to card measurements before drawing conclusions.
"""
import ctypes
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SETTINGS = ('decode', 'decode shared', 'mixed', 'prompt first')
FEATURES = ('decoding', 'prompts', 'outside', 'prompt tokens', 'context', 'oldest wait', 'oldest gap')
SCALE = np.array([4, 4, 4, 100, 500, 500, 50.0])


class Cost(ctypes.Structure):
    _fields_ = [(n, ctypes.c_double) for n in ('single0', 'single1', 'shared0', 'shared1', 'gap', 'late')]


class _Trace(ctypes.Structure):
    _fields_ = [('n', ctypes.c_int), ('arrival', ctypes.c_void_p), ('prompt', ctypes.c_void_p), ('output', ctypes.c_void_p)]


class _Log(ctypes.Structure):
    _fields_ = [('first', ctypes.c_void_p), ('gaps', ctypes.c_void_p), ('ngaps', ctypes.c_int), ('cap', ctypes.c_int)]


def _library():
    source = Path(__file__).with_name('queue.c')
    target = Path(tempfile.mkdtemp()) / 'queue.so'
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', target, source], check=True)
    lib = ctypes.CDLL(str(target))
    lib.run.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
    lib.branch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
    lib.observe.argtypes = [ctypes.c_void_p] * 3
    return lib


LIB = _library()
# Simulated layer cycles at 250 MHz scaled to 28 layers and the output head; not card data.
COST = Cost(single0=5.92, single1=0.0208, shared0=9.24, shared1=0.0208, gap=20.0, late=1.0)


@dataclass
class Trace:
    arrival: np.ndarray
    prompt: np.ndarray
    output: np.ndarray

    def __post_init__(self):
        self.arrival = np.ascontiguousarray(self.arrival, float)
        self.prompt, self.output = (np.ascontiguousarray(a, np.int32) for a in (self.prompt, self.output))
        self.c = _Trace(len(self.arrival), *(a.ctypes.data for a in (self.arrival, self.prompt, self.output)))


def make_trace(seed, *, n=400, load=0.7, burst=1.0, stay=4000.0, prompt=40, output=40):
    """Two-state arrivals: the busy state is `burst` times as fast as the calm one.

    `load` is the offered work over what shared turns can serve; `stay` is the mean
    time in each state. Lengths are geometric-like, capped at 128 tokens each."""
    g = np.random.default_rng(seed)
    lengths = [np.clip(g.lognormal(np.log(m) - 0.25, 0.7, n).round(), 4, 128).astype(int) for m in (prompt, output)]
    service = (COST.shared0 + COST.shared1 * (prompt + output)) / 2
    mean_rate = load / (service * (lengths[0].mean() + lengths[1].mean()))
    rates = 2 * mean_rate * np.array([1, burst]) / (1 + burst)
    now, state, change, arrival = 0.0, int(g.integers(2)), g.exponential(stay), []
    while len(arrival) < n:
        step = g.exponential(1 / rates[state])
        if now + step > change:
            now, state = change, 1 - state
            change = now + g.exponential(stay)
        else:
            now += step
            arrival.append(now)
    return Trace(np.array(arrival), *lengths)


class Queue:
    def __init__(self, trace, cost=COST):
        self.state = ctypes.create_string_buffer(LIB.state_size())
        self.trace, self.cost = trace, cost
        self.first, self.gaps = np.full(len(trace.arrival), np.nan), np.empty(int(trace.output.sum()) + 1)
        self.log = _Log(self.first.ctypes.data, self.gaps.ctypes.data, 0, len(self.gaps))
        self._head = ctypes.cast(self.state, ctypes.POINTER(ctypes.c_double))
        self._counts = ctypes.cast(ctypes.byref(self.state, 24), ctypes.POINTER(ctypes.c_int))

    now = property(lambda self: self._head[0])
    price = property(lambda self: self._head[1])
    finished = property(lambda self: self._counts[2])
    arrived = property(lambda self: self._counts[5])

    def run(self, setting, until):
        LIB.run(self.state, ctypes.byref(self.trace.c), ctypes.byref(self.cost), setting, until, ctypes.byref(self.log))

    def branch(self, settings, epoch, horizon, after):
        settings, price = np.asarray(settings, np.int32), np.empty(len(settings))
        LIB.branch(self.state, ctypes.byref(self.trace.c), ctypes.byref(self.cost), len(price), settings.ctypes.data, epoch, horizon, after, price.ctypes.data)
        return price

    def observe(self):
        x = np.empty(len(FEATURES))
        LIB.observe(self.state, ctypes.byref(self.trace.c), x.ctypes.data)
        return x


def play(trace, policy, *, epoch=50.0, cost=COST):
    """Run a policy over a trace; returns the price per request and latency figures."""
    q, before, history = Queue(trace, cost), 0, []
    while q.finished < len(trace.arrival):
        x = np.r_[q.observe() / SCALE, q.arrived - before]
        before = q.arrived
        setting = policy(q, x)
        history.append(setting)
        q.run(setting, q.now + epoch)
    gaps = q.gaps[:q.log.ngaps]
    return {'price': q.price / len(trace.arrival), 'first_p50': np.median(q.first), 'first_p95': np.percentile(q.first, 95),
            'gap_p50': np.median(gaps), 'gap_p95': np.percentile(gaps, 95), 'makespan': q.now,
            'mix': {int(u): history.count(u) / len(history) for u in sorted(set(history))}}


def fixed(setting):
    return lambda q, x: setting


def clairvoyant(settings, epoch, horizon, after):
    """Picks each epoch with knowledge of the arrivals to come. A reference, not a bound."""
    return lambda q, x: int(settings[np.argmin(q.branch(settings, epoch, horizon, after))])
