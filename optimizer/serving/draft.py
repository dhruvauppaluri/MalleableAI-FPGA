"""Small models that guess the token after the newest one.

After position j the accelerator has its final hidden state h[j] and the token it chose,
o[j]. A guesser reads both, keeps a state of its own, and proposes o[j+1], which the next
turn can check. Output words come from the model's own tied head through a low-rank map, for
a short list of tokens seen in training.
"""
import torch
from torch import nn

KINDS = ('head', 'gru', 'ssm')


class Guesser(nn.Module):
    def __init__(self, kind, table, width, states=0):
        super().__init__()
        self.kind = kind
        wide = table.shape[1]
        self.register_buffer('table', table, persistent=False)      # short list x model width
        self.hidden, self.token = nn.Linear(wide, width), nn.Linear(wide, width, bias=False)
        self.norm = nn.LayerNorm(width)
        inner = width
        if kind == 'gru':
            self.memory = nn.GRU(width, states, batch_first=True)
            inner += states
        elif kind == 'ssm':
            self.input = nn.Linear(width, states, bias=False)
            self.pole = nn.Parameter(torch.linspace(-2.0, 5.0, states))
            inner += states
        self.mix = nn.Sequential(nn.Linear(inner, 2 * width), nn.GLU(-1), nn.Dropout(0.1))
        self.last = nn.LayerNorm(width)
        self.out = nn.Linear(width, wide, bias=False)
        self.bias = nn.Parameter(torch.zeros(len(table)))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def recall(self, u):
        """h[t] = a h[t-1] + (1-a) u[t], for a whole text at once."""
        a, length = torch.sigmoid(self.pole), u.shape[1]
        kernel = (1 - a)[:, None] * a[:, None] ** torch.arange(length - 1, -1, -1, device=u.device)
        x = nn.functional.pad(u.transpose(1, 2), (length - 1, 0))
        return nn.functional.conv1d(x, kernel[:, None], groups=len(a)).transpose(1, 2)

    def forward(self, h, e):
        x = self.norm(self.hidden(h) + self.token(e))
        if self.kind == 'gru':
            y = torch.cat((x, self.memory(x)[0]), -1)
        elif self.kind == 'ssm':
            y = torch.cat((x, self.recall(self.input(x))), -1)
        else:
            y = x
        z = self.out(self.last(x + self.mix(y)))
        return self.scale * (z @ self.table.T) + self.bias

    def size(self):
        return sum(p.numel() for p in self.parameters())
