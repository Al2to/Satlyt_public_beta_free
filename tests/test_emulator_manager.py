from pathlib import Path

import core.emulator_manager as em


class DummyPopen:
    def __init__(self, command, cwd=None, stdout=None, stderr=None, text=None, env=None):
        self.command = command
        self.cwd = cwd
        self.stdout = stdout
        self.stderr = stderr
        self.text = text
        self.env = env
        self.pid = 4321
        self._running = True

    def poll(self):
        return None if self._running else 0

    def terminate(self):
        self._running = False

    def wait(self, timeout=None):
        self._running = False
        return 0

    def kill(self):
        self._running = False


class DummyResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_start_and_stop_cen(monkeypatch, tmp_path):
    monkeypatch.setattr(em, "EMULATOR_DIR", tmp_path)
    (tmp_path / "cen_server.py").write_text("print('cen')", encoding="utf-8")
    monkeypatch.setattr(em.subprocess, "Popen", DummyPopen)

    mgr = em.EmulatorProcessManager()
    ok, msg = mgr.start_cen(port=8000, scenario_path="contacts_test.json")
    assert ok is True
    assert "Started" in msg
    assert len(mgr.process_rows()) == 1

    ok, msg = mgr.stop("cen")
    assert ok is True
    assert "Stopped" in msg
    assert mgr.process_rows() == []


def test_discover_scenarios(monkeypatch, tmp_path):
    monkeypatch.setattr(em, "EMULATOR_DIR", tmp_path)
    (tmp_path / "contacts_a.json").write_text("[]", encoding="utf-8")
    (tmp_path / "contacts_b.json").write_text("[]", encoding="utf-8")
    paths = em.discover_scenarios()
    assert paths == ["contacts_a.json", "contacts_b.json"]


def test_cen_client_handles_success_and_error(monkeypatch):
    responses = [
        DummyResponse(200, {"status": "ok"}),
        DummyResponse(404, {"status": "error", "reason": "missing"}),
    ]

    def fake_request(method, url, json=None, timeout=None):
        return responses.pop(0)

    monkeypatch.setattr(em.requests, "request", fake_request)
    client = em.CenClient("http://127.0.0.1:8000")

    ok, payload = client.health()
    assert ok is True
    assert payload["status"] == "ok"

    ok, payload = client.mission_stats()
    assert ok is False
    assert payload["status_code"] == 404
