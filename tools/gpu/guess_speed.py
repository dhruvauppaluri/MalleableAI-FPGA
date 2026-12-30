"""Decode speed of llama.cpp with and without guessing, on the prompts the card had. Standard library only.

For every setting it starts `llama-server`, sends each prompt as token ids, greedy, one at a time, and reads the
server's own timing: from the first new token to the last, as on the card. Texts: {name: {prompt, spans}} as
`people_run` writes them (a request for every span, which begins where the prompt of that turn ends), or
{name: {prompt, output}} (texts.json).

    python guess_speed.py LLAMA_SERVER MODEL.gguf TEXTS.json OUTPUT.json --setting "plain:" \\
        --setting "copy-3-4:--spec-type ngram-simple ..."
"""
import argparse
import json
import shlex
import subprocess
import time
import urllib.request

PORT = 8089


def requests_of(texts):
    """[(name, turn, prompt ids, tokens to write)] in the order of the texts."""
    out = []
    for name, text in texts.items():
        if 'spans' in text:
            out += [(name, i, text['prompt'][:a], b - a) for i, (a, b) in enumerate(text['spans'])]
        else:
            out.append((name, 0, text['prompt'], len(text['output'])))
    return out


def ask(path, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.loads(answer.read())


def serve(command, log):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError('the server ended at once: see the log')
        try:
            ask('/health', timeout=2)
            return process
        except OSError:
            time.sleep(0.5)
    process.kill()
    raise RuntimeError('the server did not start')


def total_rate(rows):
    return 1000 * sum(r['made'] for r in rows) / sum(r['ms'] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('server', 'model', 'texts', 'output'):
        parser.add_argument(name)
    parser.add_argument('--setting', action='append', required=True, help='NAME:options of llama-server')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='CUDA0', help='the server stops if it is not there')
    args = parser.parse_args()
    with open(args.texts) as file:
        texts = json.load(file)
    wanted = requests_of(texts.get('texts', texts))[:args.limit]
    result = dict(model=args.model, settings={}, runs=[])
    for setting in args.setting:
        name, options = setting.split(':', 1)
        command = [args.server, '-m', args.model, '--device', args.device, '-ngl', '99', '-fa', 'on', '-c', '4096', '-np', '1', '--host',
                   '127.0.0.1', '--port', str(PORT), *shlex.split(options)]
        result['settings'][name] = options
        with open(f'{args.output}.{name}.log', 'w') as log:
            process = serve(command, log)
            try:
                ask('/completion', dict(prompt=wanted[0][2], n_predict=32, temperature=0))      # warm up
                for repeat in range(args.repeats):
                    for text, turn, prompt, count in wanted:
                        answer = ask('/completion', dict(prompt=prompt, n_predict=count, temperature=0, top_k=1,
                                                         return_tokens=True, cache_prompt=True))
                        t = answer['timings']
                        result['runs'].append(dict(
                            setting=name, repeat=repeat, text=text, turn=turn, prompt=len(prompt), made=t['predicted_n'],
                            ms=t['predicted_ms'], first_ms=t['prompt_ms'], drafted=t.get('draft_n', 0),
                            accepted=t.get('draft_n_accepted', 0), tokens=answer.get('tokens', []) if not repeat else None))
            finally:
                process.terminate()
                process.wait(30)
        rows = [r for r in result['runs'] if r['setting'] == name]
        rates = [total_rate([r for r in rows if r['repeat'] == i]) for i in range(args.repeats)]
        print(name, 'tokens/s of each round', [round(x, 1) for x in rates], 'drafted', sum(r['drafted'] for r in rows),
              'accepted', sum(r['accepted'] for r in rows), flush=True)
        with open(args.output, 'w') as file:
            json.dump(result, file)


if __name__ == '__main__':
    main()
