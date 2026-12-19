from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from reelforge.engine import network
from reelforge.engine.llm import LLM, LLMError, Provider
from reelforge.engine.tts import TTS, TtsSettings


def test_pinned_strict_offline_blocks_lan_before_connect(monkeypatch):
    monkeypatch.setenv(network.MODE_ENV, 'strict-offline')
    monkeypatch.setattr(network, 'build_opener', lambda *args: pytest.fail('must not open a connection'))
    host = 'http://192.168.20.10:8010'
    llm = LLM(providers=[Provider(name='lan', base_url=host, model='test')])
    with pytest.raises(LLMError, match='service destination not permitted'):
        llm.chat([{'role': 'user', 'content': 'test'}])
    assert not TTS(TtsSettings(base_url=host)).available()


def test_pinned_lan_checks_configured_origin_and_port(monkeypatch):
    monkeypatch.setenv(network.MODE_ENV, 'approved-lan')
    monkeypatch.setattr(network, 'configured_endpoints', lambda: {'llm': 'http://192.168.20.10:8010/v1'})
    network.check_service_url('http://192.168.20.10:8010/v1/models')
    for bad in ('http://192.168.20.10:8011', 'http://192.168.20.11:8010', 'https://example.com'):
        with pytest.raises(network.EndpointPolicyError):
            network.check_service_url(bad)


def test_restricted_transport_does_not_follow_redirects(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(302)
            self.send_header('Location', '/must-not-follow')
            self.end_headers()

    monkeypatch.setenv(network.MODE_ENV, 'strict-offline')
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f'http://localhost:{server.server_port}/start')
            with pytest.raises(HTTPError) as exc:
                network.open_restricted_service(request, timeout=3)
            assert exc.value.code == 302
            assert received == ['/start']
        finally:
            server.shutdown()
            thread.join(timeout=5)
