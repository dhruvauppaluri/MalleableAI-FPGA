"""The user memory (optimizer/serving/user_memory.py): no look ahead, the same in one piece or many, and silent before training."""
import unittest

import torch

from optimizer.serving.stream_train import WIDTH
from optimizer.serving.user_memory import Memory, follow


def inputs(places, seed=0, users=2):
    g = torch.Generator().manual_seed(seed)
    z, y, right = (torch.randn(users, places, WIDTH, generator=g) for _ in range(3))
    return z, y, right, torch.rand(users, places, generator=g) < 0.9


def loud(kind='memory'):
    torch.manual_seed(3)
    memory = Memory(kind)
    torch.nn.init.normal_(memory.add.weight, std=0.1)
    return memory.requires_grad_(False)


class MemoryTests(unittest.TestCase):
    def test_none_adds_nothing(self):
        memory = Memory('none')
        memory.add.weight.data.fill_(1.0)
        memory.ahead.weight.data.fill_(1.0)
        notes, _ = memory(*inputs(9), memory.start(2))
        self.assertEqual(float(memory.add(notes).abs().sum() + memory.ahead(notes).abs().sum()), 0.0)

    def test_silent_before_training(self):
        for kind in ('memory', 'plain'):
            memory = Memory(kind)
            self.assertEqual(float(memory.add(memory(*inputs(9), memory.start(2))[0]).detach().abs().max()), 0.0)

    def test_in_pieces(self):
        memory, (z, y, right, valid) = loud(), inputs(40)
        whole, end = memory(z, y, right, valid, memory.start(2))
        state, parts = memory.start(2), []
        for a, b in ((0, 1), (1, 7), (7, 25), (25, 40)):
            part, state = memory(z[:, a:b], y[:, a:b], right[:, a:b], valid[:, a:b], state)
            parts.append(part)
        torch.testing.assert_close(torch.cat(parts, 1), whole, atol=1e-5, rtol=1e-4)
        for mine, other in zip(state, end):
            torch.testing.assert_close(mine, other, atol=1e-5, rtol=1e-4)

    def test_one_word_at_a_time_is_the_recurrence(self):
        memory, (z, y, right, valid) = loud(), inputs(12, users=1)
        whole, _ = memory(z, y, right, valid, memory.start(1))
        fade, held, seen = torch.exp(-torch.exp(-memory.pole)), torch.zeros(4, 64, 64), torch.zeros(4)
        for t in range(12):
            key = torch.nn.functional.normalize(memory.key(z[0, t]).view(4, 64), dim=-1)
            read = torch.einsum('hk,hkv->hv', key, held) / (seen + torch.nn.functional.softplus(memory.doubt))[:, None]
            torch.testing.assert_close(read.flatten() * torch.sigmoid(memory.gate(z[0, t])), whole[0, t], atol=1e-5, rtol=1e-4)
            value = memory.write(torch.cat([right[0, t], y[0, t]])).view(4, 64)
            held = fade[:, None, None] * (held + valid[0, t] * torch.einsum('hk,hv->hkv', key, value))
            seen = fade * (seen + valid[0, t])

    def test_no_look_ahead(self):
        memory, (z, y, right, valid) = loud(), inputs(20)
        before, _ = memory(z, y, right, valid, memory.start(2))
        right2, z2 = right.clone(), z.clone()
        right2[:, 10:] = 5.0                         # the right word after place 10 is known from place 11 on
        z2[:, 11:] = -1.0
        after, _ = memory(z2, y, right2, valid, memory.start(2))
        torch.testing.assert_close(before[:, :11], after[:, :11])
        self.assertGreater(float((before[:, 11:] - after[:, 11:]).abs().max()), 1e-3)

    def test_list_follows(self):
        ranked = list(range(10000))
        words = follow(ranked[:8192], [9000, 5, 20000, 9000])
        self.assertEqual(len(words), 8192)
        self.assertEqual(len(set(words)), 8192)
        self.assertTrue({9000, 5, 20000} <= set(words))
        self.assertEqual(words[:8000], ranked[:8000])


if __name__ == '__main__':
    unittest.main()
