import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tools.gpu import guess_speed


def test_requests():
    texts = dict(a=dict(prompt=list(range(10)), spans=[[2, 4], [7, 10]]), b=dict(prompt=[1, 2], output=[3, 4, 5]))
    assert guess_speed.requests_of(texts) == [('a', 0, [0, 1], 2), ('a', 1, list(range(7)), 3), ('b', 0, [1, 2], 3)]


def test_rate_is_tokens_over_time():
    assert guess_speed.total_rate([dict(made=10, ms=10), dict(made=10, ms=30)]) == pytest.approx(500)


def test_a_run(tmp_path, monkeypatch, capsys):
    class Server(BaseHTTPRequestHandler):
        def answer(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.answer({})

        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            n = asked['n_predict']
            self.answer(dict(tokens=[1] * n, timings=dict(predicted_n=n, predicted_ms=2 * n, prompt_ms=1)))

        def log_message(self, *_):
            pass

    server = HTTPServer(('127.0.0.1', 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(guess_speed, 'PORT', server.server_port)
    (tmp_path / 'texts.json').write_text(json.dumps(dict(a=dict(prompt=[1, 2, 3], output=[4, 5]))))
    monkeypatch.setattr('sys.argv', ['x', 'sleep', 'm', str(tmp_path / 'texts.json'), str(tmp_path / 'out.json'), '--setting', 'plain:'])
    monkeypatch.setattr(guess_speed, 'serve', lambda command, log: __import__('subprocess').Popen(['sleep', '30']))
    guess_speed.main()
    server.shutdown()
    result = json.loads((tmp_path / 'out.json').read_text())
    assert len(result['runs']) == 3 and '500.0' in capsys.readouterr().out
