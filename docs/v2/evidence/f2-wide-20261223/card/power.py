"""Sample the card's own core power (Vccint) while a prepared program runs. args: RUN OUT.json SECONDS PCI"""
import gc, json, pickle, re, subprocess, sys, threading, time
from dataclasses import replace
from compiler.f2_card import Card, PciWindows
w = pickle.load(open(sys.argv[1], 'rb')); p = replace(w['program'], memory=memoryview(w['program'].memory).cast('I'))
W = PciWindows(sys.argv[4]); samples, busy, words, stop = [], [], 0, threading.Event()
def sample():
    while not stop.is_set():
        t = time.monotonic(); s = subprocess.run(['fpga-describe-local-image', '-S', '0', '-M'], capture_output=True, text=True).stdout
        samples.append((t, *(int(re.search(k + r': (\d+) watts', s)[1]) for k in ('Last measured', 'Average', 'Max measured')))); stop.wait(0.25)
gc.collect(); gc.freeze(); gc.disable(); T = threading.Thread(target=sample); T.start()
try:
    time.sleep(5)
    with Card(W, timeout=10) as card:
        card.load(p); time.sleep(15); start = time.monotonic(); n = 0      # 15 s of idle card with the model loaded
        while time.monotonic() - start < float(sys.argv[3]):
            if n: card.reset(); card._state = 'loaded'                      # HBM keeps the program and the model: run it again
            a = time.monotonic(); card.execute()
            while not card.poll():
                if time.monotonic() - a > 600: raise TimeoutError
            stamps = [card._start] + card._stamps; busy.append((a, time.monotonic(), (stamps[-1] - stamps[0]) / 250e6)); n += 1
        r = card.collect(); assert all(v == w['expected'][k] for k, v in r.observations.items()); words += sum(map(len, r.observations.values()))
    time.sleep(15)
finally: stop.set(); T.join(); W.close()
t0 = samples[0][0]; json.dump(dict(source=w['source'], checked_words=words, runs=[(round(a - t0, 3), round(b - t0, 3), round(c, 3)) for a, b, c in busy], samples=[(round(s[0] - t0, 3), *s[1:]) for s in samples]), open(sys.argv[2], 'w'))
print(words, 'words of the last run equal;', len(busy), 'runs from %.1f to %.1f s, busy %.1f%%' % (busy[0][0] - t0, busy[-1][1] - t0, 100 * sum(c for *_, c in busy) / (busy[-1][1] - busy[0][0]))); last = None
for s in samples:
    if s[1:] != last: print(round(s[0] - t0, 2), *s[1:]); last = s[1:]
