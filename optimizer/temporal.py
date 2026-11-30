"""Small host-side predictors for cycle-accurate decoder telemetry."""

from dataclasses import dataclass

import numpy as np


def _ridge(features, targets):
    identity = np.eye(features.shape[1]) * 1e-3
    identity[0, 0] = 0
    return np.linalg.solve(features.T @ features + identity, features.T @ targets)


def _fit_mlp(features, targets, seed):
    rng = np.random.default_rng(seed)
    x = features[:, 1:]
    weights = rng.normal(0, 0.15, (x.shape[1], 8))
    bias = np.zeros(8)
    output = np.zeros(8)
    intercept = targets.mean()
    for _ in range(400):
        hidden = np.tanh(x @ weights + bias)
        difference = (hidden @ output + intercept - targets) / len(targets)
        back = difference[:, None] * output * (1 - hidden**2)
        output -= 0.15 * (hidden.T @ difference)
        intercept -= 0.15 * difference.sum()
        weights -= 0.15 * (x.T @ back)
        bias -= 0.15 * back.sum(axis=0)
    return weights, bias, output, intercept


def _fit_gru(sequences, seed):
    import torch

    rng = np.random.default_rng(seed)
    work = [(
        torch.tensor([observation for observation, _ in sequence], dtype=torch.float64),
        torch.tensor([[static for static, _ in candidates] for _, candidates in sequence],
                     dtype=torch.float64),
        torch.tensor([[measured / 4096 for _, measured in candidates]
                      for _, candidates in sequence], dtype=torch.float64),
    ) for sequence in sequences]
    observations, features, targets = (
        torch.nn.utils.rnn.pad_sequence(block, batch_first=True) for block in zip(*work)
    )
    lengths = torch.tensor([len(observation) for observation, _, _ in work])
    valid = torch.arange(observations.shape[1])[None, :] < lengths[:, None]
    gates = tuple(torch.tensor(rng.normal(0, 0.25, (8, 4)), dtype=torch.float64,
                               requires_grad=True) for _ in range(3))
    readout = torch.zeros(15, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam((*gates, readout), lr=0.025, weight_decay=1e-4)
    update, reset, candidate = gates
    for _ in range(220):
        optimizer.zero_grad()
        hidden = torch.zeros((len(work), 4), dtype=torch.float64)
        predictions = []
        for step in range(observations.shape[1]):
            observation = observations[:, step]
            recurrent = torch.cat((observation, hidden), dim=-1)
            z = torch.sigmoid(recurrent @ update)
            r = torch.sigmoid(recurrent @ reset)
            proposed = torch.tanh(torch.cat((observation, r * hidden), dim=-1) @ candidate)
            hidden = (1 - z) * hidden + z * proposed
            static = features[:, step]
            repeated = torch.cat((observation, hidden), dim=-1)[:, None, :]
            x = torch.cat((torch.ones_like(static[:, :, :1]), static,
                           repeated.expand(-1, static.shape[1], -1)), dim=-1)
            predictions.append(x @ readout)
        loss = (torch.stack(predictions, dim=1) - targets)[valid].square().mean()
        loss.backward()
        optimizer.step()
    return TracePredictor('gru', readout.detach().numpy(),
                          gates=tuple(gate.detach().numpy() for gate in gates))


@dataclass
class TraceState:
    kind: str
    decay: float = 0.0
    gates: tuple = ()
    fixed: bool = False

    def __post_init__(self):
        self.previous = np.zeros(4)
        self.hidden = np.zeros(4)

    def observe(self, observation):
        value = np.asarray(observation, dtype=float)
        self.previous = value
        if self.kind == 'ssm':
            if self.fixed:
                scale = 1024
                decay = round(self.decay * scale)
                previous = np.rint(self.hidden * scale).astype(np.int64)
                input_state = np.clip(np.rint(value * scale), -32768, 32767).astype(np.int64)
                summed = decay * previous + (scale - decay) * input_state
                self.hidden = np.clip((summed + scale // 2) // scale,
                                      -32768, 32767) / scale
            else:
                self.hidden = self.decay * self.hidden + (1 - self.decay) * value
        elif self.kind == 'gru':
            update, reset, candidate = self.gates
            inputs = np.r_[value, self.hidden]
            z = 1 / (1 + np.exp(-inputs @ update))
            r = 1 / (1 + np.exp(-inputs @ reset))
            proposed = np.tanh(np.r_[value, r * self.hidden] @ candidate)
            self.hidden = (1 - z) * self.hidden + z * proposed

    def features(self, static):
        if self.kind == 'analytical':
            width, _, context, prefill, _, intensity = static
            return np.array((1, width**2, intensity, context, prefill))
        if self.kind in ('linear', 'mlp'):
            return np.r_[1, static]
        if self.kind == 'history_mlp':
            return np.r_[1, static, self.previous]
        return np.r_[1, static, self.previous, self.hidden]


@dataclass
class TracePredictor:
    kind: str
    parameters: object
    decay: float = 0.0
    gates: tuple = ()

    def state(self, *, fixed=False):
        return TraceState(self.kind, self.decay, self.gates, fixed)

    def predict(self, state, static):
        x = state.features(static)
        if self.kind in ('mlp', 'history_mlp'):
            weight, bias, out, intercept = self.parameters
            prediction = np.tanh(x[1:] @ weight + bias) @ out + intercept
        else:
            prediction = x @ self.parameters
        cycles = float(prediction) * 4096
        return max(1.0, cycles) if np.isfinite(cycles) else cycles


def fit_trace_model(kind, sequences, *, seed=31):
    """Fit on whole traces of (previous observation, candidate feature/target pairs).

    The diagonal SSM decay is selected by a bounded fit. The GRU uses a
    jointly trained four-state recurrence and readout.
    """
    if kind == 'gru':
        return _fit_gru(sequences, seed)
    decays = (0.25, 0.5, 0.75, 0.875, 0.9375) if kind == 'ssm' else (0.0,)

    best = None
    for decay in decays:
        features, targets = [], []
        for sequence in sequences:
            state = TraceState(kind, decay)
            for observation, candidates in sequence:
                state.observe(observation)
                for static, measured in candidates:
                    features.append(state.features(static))
                    targets.append(measured / 4096)
        x, y = np.array(features), np.array(targets)
        if kind in ('mlp', 'history_mlp'):
            parameters = _fit_mlp(x, y, seed)
            return TracePredictor(kind, parameters)
        parameters = _ridge(x, y)
        error = float(np.mean(np.abs(x @ parameters - y)))
        if best is None or error < best[0]:
            best = error, TracePredictor(kind, parameters, decay)
    return best[1]


def choose_columns(predictor, state, candidates, current, *, hysteresis_cycles=4):
    """Rank caller-validated columns; retain the current setting on weak gains."""
    if current not in candidates or not candidates:
        raise ValueError('current configuration must be a legal candidate')
    try:
        costs = {columns: predictor.predict(state, features)
                 for columns, features in candidates.items()}
    except (ValueError, FloatingPointError, OverflowError):
        return max(candidates)
    if not all(np.isfinite(cost) for cost in costs.values()):
        return max(candidates)
    chosen = min(costs, key=lambda value: (costs[value], -value))
    return current if costs[current] - costs[chosen] <= hysteresis_cycles else chosen
