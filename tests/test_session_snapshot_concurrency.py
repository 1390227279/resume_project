"""Persisted reset intent must not regress behind a queued upload writer."""
import json
import threading

from src.api import session_store


def test_waiting_writer_snapshots_after_newer_reset_commit(tmp_path, monkeypatch):
    session_id = "SESSION_" + "A" * 32
    sessions = {session_id: {"resetting": False, "pool_generation": 0}}
    owners = {"RESUME_" + "B" * 32 + ".pdf": session_id}
    path = str(tmp_path / "sessions.json")
    lock = threading.RLock()
    waiting = threading.Event()
    errors = []

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == "old-upload-writer":
                waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    monkeypatch.setattr(session_store, "_SAVE_LOCK", ObservedLock())

    def upload_writer():
        try:
            session_store.save_session_state(path, sessions, owners)
        except BaseException as error:
            errors.append(error)

    with lock:
        worker = threading.Thread(target=upload_writer, name="old-upload-writer")
        worker.start()
        assert waiting.wait(2), "writer did not reach persistence lock"
        sessions[session_id].update(resetting=True, pool_generation=1)
        session_store.save_session_state(path, sessions, owners)
        assert json.loads(tmp_path.joinpath("sessions.json").read_text())["sessions"][session_id]["resetting"] is True
    worker.join(2)
    assert not worker.is_alive()
    assert errors == []
    restored, restored_owners = session_store.load_session_state(path)
    assert restored[session_id]["resetting"] is True
    assert restored[session_id]["pool_generation"] == 1
    assert restored_owners == owners
