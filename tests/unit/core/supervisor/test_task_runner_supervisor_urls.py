from core.runtime.task_runner_supervisor import TaskRunnerSupervisor


def test_task_runner_only_needs_available_urls(monkeypatch):
    for component in ("EMBED", "VECTOR", "RERANK"):
        monkeypatch.delenv(f"ANIMAWORKS_{component}_URL", raising=False)
    monkeypatch.setenv("ANIMAWORKS_SERVER_URL", "http://localhost:12345")
    assert TaskRunnerSupervisor._url_environment()["ANIMAWORKS_SERVER_URL"] == "http://localhost:12345"
