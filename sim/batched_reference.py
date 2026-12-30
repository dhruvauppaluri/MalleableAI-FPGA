"""The scaled integer decoder for many positions at once, equal bit for bit to ScaledIntegerDecoder.

For quality tests on the host. The card runs one weight image (ADR-0020), a byte cache (ADR-0019) and a two-stage head
(ADR-0024); a second weight image and a cache of Q16 words are here to compare with. Matrix products run in float32 over at
most 1,024 columns at a time. Both factors are integers of magnitude at most 127, so every partial sum is an integer
of at most 1024 * 127^2 < 2^24 and is exact.
"""
from ctypes import CDLL, c_int, c_int64, c_void_p
import subprocess
from pathlib import Path

import numpy as np
import torch

from compiler import kv8, two_stage_head
from compiler.scaled_integer import ScaledIntegerDecoder, feed_forward_parts

COLUMNS = 1024
HEAD_ROWS = 32


def library(path):
    """The compiled integer steps, built at the path if they are not there."""
    path, source = Path(path), Path(__file__).with_name('batched.cpp')
    if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC', str(source), '-o', str(path)], check=True)
    lib, p, n, i = CDLL(str(path.resolve())), c_void_p, c_int64, c_int
    for name, kinds, result in (
            ('pack_rows', (p, n, n, i, p, p), None), ('restore_rows', (p, i, i, n, n, p, p, p), i),
            ('norm_rows', (p, n, n, p, n, p), i), ('rope_rows', (p, n, n, n, p, p, p), i),
            ('swiglu_rows', (p, p, n, n, p, p), i), ('store_rows', (p, n, n, n, p, p, p, n, p), None),
            ('attend_rows', (p, n, n, n, n, p, p, p, p, n, p, p, p, p, n, p), i),
            ('attend_wide', (p, n, n, n, n, p, p, n, p, p, p, n, p), i),
            ('pick_rows', (p, p, n, n, n, p, p, p, p), None)):
        getattr(lib, name).argtypes, getattr(lib, name).restype = kinds, result
    return lib


def pointer(array):
    if not array.flags.c_contiguous:
        raise ValueError('contiguous array required')
    return array.ctypes.data


class BatchedReference:
    """Sequences share the weights; each has its own cache of `room` positions."""

    def __init__(self, spec, weights, lib, sequences=1, device='cpu'):
        plain = ScaledIntegerDecoder(spec, weights)
        spec = plain.spec
        if (not spec.get('residual_projection') or not spec.get('qk_norm') or plain.activation != 'swiglu' or any(plain.windows)
                or 'layer_rope_theta' in spec):
            raise ValueError('only two-byte inputs, QK norm, SwiGLU and full attention')
        self.lib, self.spec, self.device = lib, spec, device
        self.constants, self.shifts, self.epsilon = plain.constants, plain.kv_shifts, plain.epsilon
        self.exponential, self.attention_scale = plain.exponential, plain.attention_scale
        self.table, self.cosine, self.sine = plain.gate_table, plain.cosine.copy(), plain.sine.copy()
        self.matrices = {name: ([torch.from_numpy(rows[:, c:c + COLUMNS].astype(np.float32)).to(device).T
                                 for c in range(0, rows.shape[1], COLUMNS)], scales)
                         for name, (rows, scales) in plain.matrices.items()}
        self.quick = None
        if plain.quick is not None:
            self.quick = torch.from_numpy(plain.quick.astype(np.float32)).to(device).T
            self.order = np.ascontiguousarray(plain.order, dtype=np.int64)
        self.coarse, self.fine = kv8.COARSE, kv8.FINE
        self.start(sequences)

    def start(self, sequences, room=None):
        """Empty caches for this many sequences."""
        self.room = room or self.spec['seq']
        if not 0 < self.room <= self.spec['seq']:
            raise ValueError('room outside the model length')
        shape = (self.spec['n_layers'], 2, sequences, self.spec['n_kv_heads'], self.room, self.spec['head_dim'])
        self.cache = np.zeros(shape, dtype=np.int32 if self.shifts is None else np.int8)
        self.lengths = np.zeros(sequences, dtype=np.int64)

    def checked(self, bad):
        if bad:
            raise OverflowError('Q16 activation outside signed INT32')

    def multiply(self, blocks, packed):
        x = torch.from_numpy(packed).to(self.device)
        return np.stack([(x[:, i * COLUMNS:(i + 1) * COLUMNS] @ block).cpu().numpy() for i, block in enumerate(blocks)])

    def project(self, name, value):
        blocks, scales = self.matrices[name]
        rows, width = value.shape
        parts = 2 if name.startswith('model.layers.') else 1
        packed, steps = np.empty((parts * rows, width), np.float32), np.empty(parts * rows, np.int64)
        self.lib.pack_rows(pointer(value), rows, width, parts, pointer(packed), pointer(steps))
        dots = self.multiply(blocks, packed)
        out = np.empty((rows, len(scales)), np.int32)
        self.checked(self.lib.restore_rows(pointer(dots), len(blocks), parts, rows, len(scales), pointer(scales),
                                           pointer(steps), pointer(out)))
        if name + '.low' in self.matrices:
            blocks, scales = self.matrices[name + '.low']
            dots, low = self.multiply(blocks, packed[:rows]), np.empty_like(out)
            self.checked(self.lib.restore_rows(pointer(dots), len(blocks), 1, rows, len(scales), pointer(scales),
                                               pointer(steps), pointer(low)))
            out = self.add(out, low)
        return out

    def norm(self, value, name):
        gains = self.constants[name]
        out = np.empty_like(value)
        self.checked(self.lib.norm_rows(pointer(value), value.size // len(gains), len(gains), pointer(gains),
                                        self.epsilon, pointer(out)))
        return out

    def forward(self, runs):
        """Final states (after the last norm) of new tokens. runs: {sequence: tokens}, in order of the result."""
        sequences = np.concatenate([np.full(len(t), s, np.int64) for s, t in runs.items()])
        positions = np.concatenate([self.lengths[s] + np.arange(len(t)) for s, t in runs.items()]).astype(np.int64)
        tokens = np.concatenate([np.asarray(t, np.int64) for t in runs.values()])
        if positions.max() >= self.room or tokens.min() < 0 or tokens.max() >= self.spec['vocab']:
            raise ValueError('token or position outside model bounds')
        n, heads, kv, hd = len(tokens), self.spec['n_heads'], self.spec['n_kv_heads'], self.spec['head_dim']
        where = pointer(sequences), pointer(positions)
        hidden = self.constants['model.embed_tokens.weight'][tokens]
        for i in range(self.spec['n_layers']):
            prefix, shifts = f'model.layers.{i}.', None if self.shifts is None else self.shifts[i]
            x = self.norm(hidden, prefix + 'input_layernorm.weight')
            query = self.norm(self.project(prefix + 'self_attn.q_proj.weight', x), prefix + 'self_attn.q_norm.weight')
            key = self.norm(self.project(prefix + 'self_attn.k_proj.weight', x), prefix + 'self_attn.k_norm.weight')
            value = self.project(prefix + 'self_attn.v_proj.weight', x)
            for words, count in ((query, heads), (key, kv)):
                self.checked(self.lib.rope_rows(pointer(words), n, count, hd, pointer(self.cosine), pointer(self.sine),
                                                where[1]))
            context = np.empty((n, heads * hd), np.int32)
            if shifts is None:
                for part, words in enumerate((key, value)):
                    self.cache[i, part][sequences, :, positions] = words.reshape(n, kv, hd)
                self.checked(self.lib.attend_wide(
                    pointer(query), n, heads, kv, hd, *where, self.room, pointer(self.cache[i, 0]),
                    pointer(self.cache[i, 1]), pointer(self.exponential), self.attention_scale, pointer(context)))
            else:
                for part, words in enumerate((key, value)):
                    self.lib.store_rows(pointer(words), n, kv, hd, pointer(shifts[part]), *where, self.room,
                                        pointer(self.cache[i, part]))
                self.checked(self.lib.attend_rows(
                    pointer(query), n, heads, kv, hd, pointer(shifts[0]), pointer(shifts[1]), *where, self.room,
                    pointer(self.cache[i, 0]), pointer(self.cache[i, 1]), pointer(self.coarse), pointer(self.fine),
                    kv8.score_factor(hd), pointer(context)))
            hidden = self.add(hidden, self.project(prefix + 'self_attn.o_proj.weight', context))
            x = self.norm(hidden, prefix + 'post_attention_layernorm.weight')
            for block in feed_forward_parts(self.spec):
                gate, up = (self.project(f'{prefix}{block}{kind}_proj.weight', x) for kind in ('gate', 'up'))
                active = np.empty_like(gate)
                self.checked(self.lib.swiglu_rows(pointer(gate), pointer(up), *gate.shape, pointer(self.table), pointer(active)))
                hidden = self.add(hidden, self.project(prefix + block + 'down_proj.weight', active))
        for s, t in runs.items():
            self.lengths[s] += len(t)
        return self.norm(hidden, 'model.norm.weight')

    def add(self, a, b):
        total = a.astype(np.int64) + b
        self.checked(total.min() < -2**31 or total.max() >= 2**31)
        return total.astype(np.int32)

    def head(self, final, targets=None):
        """Picked token, largest logit and, with targets (one or several a state), their losses, for each final state."""
        if targets is not None:
            targets = np.asarray(targets, np.int64)
        picked, largest = (np.empty(len(final), np.int64) for _ in range(2))
        loss = np.empty(len(final) if targets is None else targets.shape)
        for first in range(0, len(final), HEAD_ROWS):
            part = np.ascontiguousarray(final[first:first + HEAD_ROWS])
            span = slice(first, first + len(part))
            logits, scores = self.project('lm_head.weight', part), None
            if self.quick is not None:
                reduced = self.project('head_basis', part)
                packed, steps = np.empty(reduced.shape, np.float32), np.empty(len(part), np.int64)
                self.lib.pack_rows(pointer(reduced), *reduced.shape, 1, pointer(packed), pointer(steps))
                scores = self.multiply([self.quick], packed)[0]
            total = np.empty(len(part))
            a, b = np.empty(len(part), np.int64), np.empty(len(part), np.int64)
            self.lib.pick_rows(pointer(logits), None if scores is None else pointer(scores), *logits.shape,
                               two_stage_head.GROUP, None if scores is None else pointer(self.order), pointer(a),
                               pointer(b), pointer(total))
            picked[span], largest[span] = a, b
            if targets is not None:
                wanted = targets[span].reshape(len(part), -1)
                values = total[:, None] - np.take_along_axis(logits, wanted, axis=1) / 65536
                loss[span] = values.reshape(loss[span].shape)
        return (picked, largest) if targets is None else (picked, largest, loss)
