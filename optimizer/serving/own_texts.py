"""Training texts for a guesser, with the model's states, written fast on one CUDA GPU. No download and few hand-written requests.

  python -m optimizer.serving.own_texts CHECKPOINT OUT_DIR --avoid TEXTS.json... --tests PROMPTS.json... [--tokens 10000000]

The model lists requests of many kinds, fields and languages (sampled), and answers them greedily in the served chat format. The other
requests are the patterns of broad_texts.py, tasks on a passage of an earlier answer, and second turns. A request is dropped if it names
a held-out subject of the --avoid texts (draft_train.is_validation) or shares more than a quarter of its longer words with a test prompt.

Every slot of the batch holds a text of its own and starts the next one when it ends; prompts go through the same step as answers.
Writes OUT_DIR/own-<seed>-<n>.json, .npy and -21.npy: the texts and the states that states.py would make for them. A shard is whole
once its .json exists.
"""
import argparse
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from optimizer.serving.broad_texts import request
from optimizer.serving.draft_train import is_validation


def split(text):
    return [' '.join(part.split()) for part in text.split(';') if part.strip()]


KINDS = split('''practical how-to questions; questions about history; questions about science; questions about health; questions about law or money; questions about travel; requests to write an email or a letter; requests for a story or a scene;
requests for a poem or a song; word problems with numbers; algebra or geometry problems; questions about probability; logic puzzles; requests to write a Python function; requests to write JavaScript or TypeScript; requests to write C, C++, Go or Rust code;
requests for shell commands or scripts; requests for SQL queries; questions about an error in a program; requests for a plan or a schedule; requests for advice about a personal problem; requests to compare two things; requests to argue for and against something;
requests for a list of ideas; requests for a recipe; requests to explain a hard idea simply; questions about business or marketing; requests for a quiz with answers; questions about sport or games; questions about films, books or music; questions about technology;
casual remarks in a chat; requests for a table; requests to write a speech, an advert or a product description; questions about words and grammar; questions about everyday life; requests to design something; requests for step by step instructions''')
FIELDS = split('''farming; astronomy; school; cooking; chemistry; shipping; medicine; family life; architecture; insurance; gardening; photography; banking; wildlife; engineering; fashion; politics; psychology; sailing; carpentry; economics; software; theatre;
energy; religion; sports; painting; philosophy; hotels; aviation; climate; languages; toys; electronics; mining; journalism; pets; construction; tourism; mathematics; the army; dance; biology; shops; crime; festivals; childhood; offices; the sea; mountains;
data analysis; web sites; games; networks; statistics; furniture; clothing; restaurants; hospitals; public transport; housing; volunteering; science fiction; ancient times; the future; animals; weather; space travel; old age; friendship''')
LANGUAGES = {'English': 60, 'German': 5, 'Spanish': 6, 'French': 5, 'Italian': 5, 'Portuguese': 4, 'Chinese': 5, 'Japanese': 5, 'Russian': 5}
TASKS = split('''Summarise this in two sentences; Rewrite this in a friendlier tone; Turn this into a list of key points; Extract every name, number and date from this text as JSON; Correct the mistakes in this text; Continue this text; Make this shorter;
What is the main idea of this text?; Write three questions about this text, with answers; Turn this into a table; Is anything in this text wrong or unclear?; Explain this to a beginner; Write a title and a one-line summary for this;
Translate this into German; Translate this into Spanish; Translate this into French; Translate this into Italian; Translate this into Portuguese; Translate this into Japanese; Translate this into Chinese; Translate this into Russian; Translate this into English;
Give the opposite view of this text; Rewrite this as a dialogue; Rewrite this as an email; Which claims in this text need a source?''')
AGAIN = {'English': split('''Can you make it shorter?; Can you give me an example?; Why is that?; What would you do in my place?; Explain the second point in more detail.; Are you sure? Please check it again.; Now write it more formally.; What are the risks?; How long would that take?;
What does that cost?; Can you put that in a table?; Is there a simpler way?; I did not understand that. Can you say it differently?; What should I do first?; Thanks! What else should I know?; Give me three more.; Turn that into a checklist.; What if that does not work?; Now do the same for a child of ten.'''),
         'German': split('Kannst du das kürzer sagen?; Gib mir bitte ein Beispiel.; Warum ist das so?; Was soll ich zuerst tun?; Was kostet das?; Erkläre den zweiten Punkt genauer.'), 'Spanish': split('¿Puedes resumirlo?; Dame un ejemplo, por favor.; ¿Por qué?; ¿Qué hago primero?; Explica mejor el segundo punto.'),
         'French': split('Peux-tu faire plus court ?; Donne-moi un exemple.; Pourquoi ?; Que dois-je faire en premier ?; Explique mieux le deuxième point.'), 'Italian': split('Puoi essere più breve?; Fammi un esempio.; Perché?; Che cosa devo fare per prima cosa?; Spiega meglio il secondo punto.'),
         'Portuguese': split('Pode resumir?; Dê um exemplo.; Por quê?; O que devo fazer primeiro?'), 'Chinese': split('可以说得更简短一些吗？; 请举一个例子。; 为什么？; 我应该先做什么？'), 'Japanese': split('もっと短くしてください。; 例を一つください。; なぜですか。; 最初に何をすればいいですか。'),
         'Russian': split('Можешь короче?; Приведи пример.; Почему?; Что мне делать сначала?')}


def words(text):
    return {word for word in re.findall(r'\w+', text.lower()) if len(word) >= 5}


class Filter:
    def __init__(self, avoid, tests):
        held = {row['source'] for name in avoid for row in json.load(open(name)) if is_validation(row['source'])}
        plain = sorted(s.lower() for s in held if not s.endswith('.py') and not re.match(r'(table|numbers )\d+$', s))
        wide = [s for s in plain if ord(s[0]) > 0x2e80]
        self.subject = re.compile('|'.join([r'\b(?:' + '|'.join(re.escape(s) for s in plain if s not in wide) + r')\b', *map(re.escape, wide)]))
        self.tests = [words(text) for name in tests for turns in json.load(open(name)).values() for who, text in turns if who == 'user']
        self.seen = set()

    def __call__(self, text):
        key, own = text.lower().strip(), words(text)
        if len(key) < 4 or key in self.seen or self.subject.search(key):
            return False
        if any(len(own & test) >= 2 and len(own & test) > len(own) / 4 for test in self.tests):
            return False
        self.seen.add(key)
        return True


class Engine:
    """Greedy or sampled decoding of ``slots`` texts of at most ``room`` tokens, each at a position of its own."""

    def __init__(self, checkpoint, slots, room, middle=21):
        from safetensors.torch import load_file
        c = json.load(open(checkpoint + '/config.json'))
        self.layers, self.heads, self.kv, self.size, self.eps = c['num_hidden_layers'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'], c['rms_norm_eps']
        self.w = {name: value.to('cuda', torch.float16) for file in sorted(Path(checkpoint).glob('*.safetensors')) for name, value in load_file(file).items()}
        self.slots, self.room, self.middle = slots, room, middle
        angle = torch.arange(room)[:, None] / c['rope_theta'] ** (torch.arange(0, self.size, 2) / self.size)
        self.cos, self.sin = (f(torch.cat([angle, angle], -1)).to('cuda', torch.float16) for f in (torch.cos, torch.sin))
        def zeros(*shape, kind=torch.float16):
            return torch.zeros(shape, dtype=kind, device='cuda')
        self.k, self.v = ([zeros(slots, self.kv, room, self.size) for _ in range(self.layers)] for _ in range(2))
        self.final, self.inner = (zeros(slots, room, c['hidden_size']) for _ in range(2))
        self.text, self.at, self.length, self.heat = zeros(slots, room + 1, kind=torch.long), zeros(slots, kind=torch.long), zeros(slots, kind=torch.long), zeros(slots, 1, kind=torch.float32)
        self.every, self.places = torch.arange(slots, device='cuda'), torch.arange(room, device='cuda')
        for tensor in (*self.w.values(), *self.k, *self.v, self.final, self.inner, self.text, self.at, self.length, self.heat, self.cos, self.sin, self.every, self.places):
            torch._dynamo.mark_static_address(tensor)          # changed in place, always at the same address: the step can be replayed whole
        self.step = torch.compile(self._step, mode='reduce-overhead', fullgraph=True, dynamic=False)

    def norm(self, x, name):
        y = x.float()
        return (y * (y.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt()).half() * self.w[name + '.weight']

    def turn(self, x, cos, sin):
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat([-b, a], -1) * sin

    def _step(self):
        at, w, n = self.at, self.w, self.slots
        x = w['model.embed_tokens.weight'][self.text[self.every, at]]
        cos, sin, mask = self.cos[at][:, None], self.sin[at][:, None], (self.places <= at[:, None])[:, None, None]
        for i in range(self.layers):
            p = f'model.layers.{i}.'
            h = self.norm(x, p + 'input_layernorm')
            q, k, v = (F.linear(h, w[f'{p}self_attn.{name}_proj.weight']).view(n, -1, self.size) for name in 'qkv')
            q, k = self.turn(self.norm(q, p + 'self_attn.q_norm'), cos, sin), self.turn(self.norm(k, p + 'self_attn.k_norm'), cos, sin)
            self.k[i][self.every, :, at], self.v[i][self.every, :, at] = k, v
            y = F.scaled_dot_product_attention(q.view(n, self.kv, -1, self.size), self.k[i], self.v[i], attn_mask=mask)
            x = x + F.linear(y.reshape(n, -1), w[p + 'self_attn.o_proj.weight'])
            h = self.norm(x, p + 'post_attention_layernorm')
            x = x + F.linear(F.silu(F.linear(h, w[p + 'mlp.gate_proj.weight'])) * F.linear(h, w[p + 'mlp.up_proj.weight']), w[p + 'mlp.down_proj.weight'])
            if i == self.middle - 1:
                y = x.float()
                self.inner[self.every, at] = (y * y.pow(2).mean(-1, keepdim=True).clamp(min=1e-12).rsqrt()).half()
        x = self.norm(x, 'model.norm')
        self.final[self.every, at] = x
        score = F.linear(x, w['model.embed_tokens.weight']).float()
        new = (score - self.heat * torch.empty_like(score).exponential_().log()).argmax(-1)
        after = at + 1
        self.text[self.every, after] = torch.where(after < self.length, self.text[self.every, after], new)
        self.at.copy_(after.clamp(max=self.room - 1))

    def run(self, jobs, end, together=12):
        """``jobs`` yields (prompt, most new tokens, temperature, note); yields (note, prompt, new tokens, slot, first state)."""
        held, now = [None] * self.slots, [0] * self.slots
        while True:
            fresh = [i for i in range(self.slots) if held[i] is None]
            if fresh:
                rows = []
                for i in fresh:
                    held[i], now[i] = next(jobs), 0
                    rows.append(held[i][0] + [0] * (self.room + 1 - len(held[i][0])))
                where = torch.tensor(fresh, device='cuda')
                self.text[where], self.at[where] = torch.tensor(rows, device='cuda'), 0
                self.length[where] = torch.tensor([len(held[i][0]) for i in fresh], device='cuda')
                self.heat[where] = torch.tensor([[held[i][2]] for i in fresh], device='cuda', dtype=torch.float32)
            with torch.no_grad():
                for _ in range(together):
                    torch.compiler.cudagraph_mark_step_begin()
                    self.step()
            text = self.text.cpu().numpy()
            for i, (prompt, most, _, note) in enumerate(held):
                now[i] += together
                new = text[i, len(prompt):min(now[i], self.room - 1) + 1][:most].tolist()
                if end in new:
                    new = new[:new.index(end) + 1]
                elif len(new) < most and now[i] < self.room - 1:
                    continue
                held[i] = None
                yield note, prompt, new, i, len(prompt) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('out', type=Path)
    parser.add_argument('--avoid', nargs='*', default=[])
    parser.add_argument('--tests', nargs='*', default=[])
    parser.add_argument('--tokens', type=int, default=10_000_000)
    parser.add_argument('--seconds', type=float, default=1e9)
    parser.add_argument('--shard', type=int, default=250_000, help='tokens a file')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--slots', type=int, default=144)
    parser.add_argument('--room', type=int, default=416)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    end, g, keep = tokenizer.convert_tokens_to_ids('<|im_end|>'), random.Random(args.seed), Filter(args.avoid, args.tests)
    torch.manual_seed(args.seed)
    encode = lambda text: tokenizer(text, add_special_tokens=False).input_ids
    user = lambda text: encode(f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    asked, passages, turns, room = [], [], [], args.room - 1

    def lister():
        kind, field, language = g.choice(KINDS), g.choice(FIELDS), g.choices(list(LANGUAGES), LANGUAGES.values())[0]
        text = f'Write 10 different messages that people might send to a chat assistant. They are {kind}, and have to do with {field}. Write them in {language}, in the words of the person who asks. Make them specific, with names or numbers where they help, and different in length. Number them 1 to 10 and write nothing else.'
        return user(text), 300, 0.9, ('list', language, None)

    def jobs():
        while True:
            pick = g.random()
            if turns and pick < 0.10:
                language, source, before = turns.pop()
                prompt, note = before + encode('\n') + user(g.choice(AGAIN[language])), (language, source)
            elif passages and pick < 0.22:
                text = f'{g.choice(TASKS)}:\n\n{passages.pop(g.randrange(len(passages)))}'
                if not keep(text):
                    continue
                prompt, note = user(text), ('passage', text)
            elif pick < 0.45:
                language, _, text = request(g)
                if not keep(text):
                    continue
                prompt, note = user(text), (language, text)
            elif len(asked) > 50:
                language, text = asked.pop(g.randrange(len(asked)))
                prompt, note = user(text), (language, text)
            else:
                yield lister()
                continue
            if len(prompt) < room - 60:
                yield prompt, min(256, room - len(prompt)), 0.0, ('text', *note)

    engine = Engine(args.checkpoint, args.slots, args.room)
    args.out.mkdir(parents=True, exist_ok=True)
    start, shard, total, lists, rows, final, inner, held = time.time(), 0, 0, 0, [], [], [], 0
    for (what, language, source), prompt, new, slot, first in engine.run(jobs(), end):
        if what == 'list':
            lists += 1
            for line in re.findall(r'^\s*\d+[.)]\s*(.+)$', tokenizer.decode(new), re.M)[:-1 if new[-1] != end else None]:
                line = line.replace('<|im_end|>', '').strip().strip('*"“”「」').strip()
                if len(asked) < 5000 and keep(line):
                    asked.append((language, line))
            continue
        span = slice(first, first + len(new))
        rows.append(dict(task=language, source='own ' + source[:200], prompt=prompt, output=new))
        final.append(engine.final[slot, span].cpu().numpy())
        inner.append(engine.inner[slot, span].cpu().numpy())
        held, total = held + len(new), total + len(new)
        if new[-1] == end and language in AGAIN and len(prompt) + len(new) < 260 and len(turns) < 500:
            turns.append((language, source, prompt[:-4] + new))            # the empty thought is not kept in earlier turns
        if language != 'passage' and len(passages) < 500:
            text = tokenizer.decode(new[g.randrange(0, max(1, len(new) - 100)):][:g.randint(30, 110)]).replace('<|im_end|>', '').strip()
            if len(text) > 60:
                passages.append(text)
        if held >= args.shard:
            name = args.out / f'own-{args.seed}-{shard:03d}'
            np.save(f'{name}.npy', np.concatenate(final))
            np.save(f'{name}-21.npy', np.concatenate(inner))
            Path(f'{name}.tmp').write_text(json.dumps(rows))
            Path(f'{name}.tmp').rename(f'{name}.json')
            shard, rows, final, inner, held = shard + 1, [], [], [], 0
        if len(rows) % 100 == 1:
            print(total, 'tokens', len(rows), 'texts in shard', shard, lists, 'lists', len(asked), 'waiting', round(time.time() - start), 's', round(total / (time.time() - start)), 'tok/s', flush=True)
        if total >= args.tokens or time.time() - start > args.seconds:
            break


if __name__ == '__main__':
    main()
