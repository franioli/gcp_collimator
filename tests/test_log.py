import logging

import pytest

from gcp_collimator.log import (
    ENV_LEVEL,
    MEMORY,
    MemoryHandler,
    current_level,
    format_record,
    resolve_level,
    setup_logging,
)
from gcp_collimator.project import Project
from gcp_collimator.server import Session, create_app


def test_level_comes_from_the_argument_then_the_environment_then_info(monkeypatch):
    monkeypatch.delenv(ENV_LEVEL, raising=False)
    assert resolve_level() == logging.INFO
    assert resolve_level("debug") == logging.DEBUG
    monkeypatch.setenv(ENV_LEVEL, "warning")
    assert resolve_level() == logging.WARNING
    assert resolve_level("ERROR") == logging.ERROR  # the argument wins
    with pytest.raises(ValueError, match="log level"):
        resolve_level("verbose")


def test_console_shows_the_chosen_level_and_the_buffer_keeps_everything(capsys):
    setup_logging("INFO")
    log = logging.getLogger("gcp_collimator.test")
    log.debug("a debug line")
    log.info("an info line")
    log.warning("a warning line")
    err = capsys.readouterr().err
    assert "an info line" in err and "a warning line" in err
    assert "a debug line" not in err
    assert "INFO" in err and "gcp_collimator.test" in err
    messages = [r["message"] for r in MEMORY.since(0)[0]]
    assert {"a debug line", "an info line", "a warning line"} <= set(messages)
    assert current_level() == "INFO"


def test_debug_level_and_setup_twice_do_not_duplicate_lines(capsys):
    setup_logging("DEBUG")
    setup_logging("DEBUG")
    logging.getLogger("gcp_collimator.test").debug("once")
    assert capsys.readouterr().err.count("once") == 1


def test_log_file(tmp_path):
    path = tmp_path / "run.log"
    setup_logging("INFO", str(path))
    logging.getLogger("gcp_collimator.test").info("to the file")
    logging.getLogger("gcp_collimator.test").debug("not to the file")
    for handler in logging.getLogger("gcp_collimator").handlers:
        handler.flush()
    text = path.read_text()
    assert "to the file" in text and "not to the file" not in text


def test_memory_handler_ids_since_capacity_and_tracebacks():
    handler = MemoryHandler(capacity=3)
    log = logging.getLogger("test.memory")
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.addHandler(handler)
    try:
        for i in range(5):
            log.info("line %d", i)
        records, last = handler.since(0)
        assert [r["message"] for r in records] == ["line 2", "line 3", "line 4"]
        assert last == 5
        assert [r["message"] for r in handler.since(4)[0]] == ["line 4"]
        try:
            _ = 1 / 0
        except ZeroDivisionError:
            log.exception("failed")
        message = handler.since(5)[0][0]["message"]
        assert (
            message.startswith("failed\nTraceback") and "ZeroDivisionError" in message
        )
        assert "failed" in format_record(handler.since(5)[0][0])
    finally:
        log.removeHandler(handler)


def test_warnings_are_captured_into_the_log():
    import warnings

    setup_logging("INFO")
    # pytest records warnings before they reach the hook, so call the hook itself
    warnings.showwarning("something odd", UserWarning, "somefile.py", 12)
    records = [r for r in MEMORY.since(0)[0] if "something odd" in r["message"]]
    assert records and records[0]["level"] == "WARNING"


def test_log_endpoint_returns_new_records_only(tmp_path):
    setup_logging("INFO")
    client = create_app(Session(Project(), tmp_path / "p.json")).test_client()
    first = client.get("/api/log").get_json()
    assert first["level"] == "INFO" and first["last"] >= 1
    assert any("project" in r["message"] for r in first["records"])
    logging.getLogger("gcp_collimator.test").warning("fresh")
    second = client.get(f"/api/log?after={first['last']}").get_json()
    assert [r["message"] for r in second["records"]] == ["fresh"]
    assert second["records"][0]["level"] == "WARNING"
    assert client.post("/api/log/clear").get_json() == {"ok": True}
    assert client.get("/api/log").get_json()["records"] == []
