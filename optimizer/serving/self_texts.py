"""Texts for training a guesser that the model writes itself: first a user's request, then its own greedy answer.

  python -m optimizer.serving.self_texts CHECKPOINT OUT.json [--seconds 2400] [--seed 0] [--threads 6]

A request is sampled after the start of a user's turn. A system line names a subject and a language, so that the requests
spread over both; the answer does not see that line. No text from elsewhere is needed. Requests that repeat
are dropped. ``source`` differs for every request, so draft_train.is_validation holds out a tenth of them.
"""
import argparse
import json
import random
import time

import torch

SUBJECTS = '''mathematics; a word problem; statistics; physics; chemistry; biology; medicine; history; geography; law; economics; philosophy;
psychology; cooking; travel; sport; music; films; books; poetry; a story; a letter; an email; a job application; a speech; a translation; grammar; a summary of a text the
user gives; rewriting a text the user gives; a table of data the user gives; a comparison of two things; a plan or schedule; advice about a personal problem; health and fitness; parenting; gardening; repairs
at home; money; buying a product; business; marketing; a debate; a logic puzzle; a riddle; a game; trivia; definitions; brainstorming; Python; JavaScript; SQL; C++; Java; Rust; Go; shell commands;
a regular expression; HTML and CSS; debugging code the user gives; an algorithm; machine learning; networking; computer hardware; an explanation for a child; a step-by-step guide; small talk'''.replace('\n', ' ')
LANGUAGES = ['English'] * 11 + ['German', 'Spanish', 'French', 'Italian', 'Portuguese', 'Chinese', 'Japanese', 'Russian', 'Arabic']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('out')
    parser.add_argument('--seconds', type=float, default=2400)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--answer', type=int, default=224)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    choice, subjects = random.Random(args.seed), [' '.join(s.split()) for s in SUBJECTS.split(';')]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32).eval()
    end = tokenizer.convert_tokens_to_ids('<|im_end|>')

    def write(texts, count, **how):
        x = tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=count, eos_token_id=end, pad_token_id=tokenizer.pad_token_id, **how)
        for row, mask, new in zip(x.input_ids, x.attention_mask, y[:, x.input_ids.shape[1]:].tolist()):
            yield row[mask.bool()].tolist(), new[:new.index(end) + 1] if end in new else new

    rows, seen, start = [], set(), time.time()
    while time.time() - start < args.seconds:
        kinds = [(choice.choice(subjects), choice.choice(LANGUAGES)) for _ in range(args.batch)]
        asked = write([f'<|im_start|>system\nThe user writes in {language}. The request is about: {subject}.<|im_end|>\n<|im_start|>user\n'
                       for subject, language in kinds], 160, do_sample=True, temperature=1.0, top_p=0.95, top_k=0)
        asks = []
        for kind, (_, new) in zip(kinds, asked):
            text = tokenizer.decode(new[:-1]).strip()
            if new[-1] == end and len(text) > 8 and text not in seen and '<|' not in text and '<think>' not in text:
                seen.add(text)
                asks.append((kind, text))
        if not asks:
            continue
        prompts = [tokenizer.apply_chat_template([dict(role='user', content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, text in asks]
        for ((subject, language), text), (prompt, output) in zip(asks, write(prompts, args.answer, do_sample=False, temperature=None, top_p=None, top_k=None)):
            rows.append(dict(task=f'{subject}, {language}', source=f'self {args.seed} {len(rows)}', prompt=prompt, output=output))
        json.dump(rows, open(args.out, 'w'))
        print(len(rows), 'texts', sum(len(row['output']) for row in rows), 'tokens', round(time.time() - start), 's', flush=True)
    for row in rows[:12]:
        print(row['task'], '|', repr(tokenizer.decode(row['prompt'])[22:170]))


if __name__ == '__main__':
    main()
