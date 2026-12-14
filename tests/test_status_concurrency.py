import json
import threading

from google.api_core.exceptions import FailedPrecondition

import modules.case_service as case_service
from modules.case_service import CONFLICT_MESSAGE, change_status

IN_REVIEW = {"case_id": "C001", "status": "in_review", "created_by": "u-reg", "assignee": "u-rev",
             "created_at": "2026-11-23T00:00:00Z"}


def test_local_concurrent_changes_only_one_wins(tmp_path, monkeypatch):
    (tmp_path / "cases_local.json").write_text(json.dumps({"C001": IN_REVIEW}), encoding="utf-8")
    # 두 요청이 케이스를 읽은 직후 서로 엇갈리도록, 첫 읽기에서 잠깐 기다리게 한다
    real_load = case_service._load
    both_started = threading.Barrier(2, timeout=0.5)

    def slow_load(path):
        data = real_load(path)
        if path.name == "cases_local.json":
            try:
                both_started.wait()
            except threading.BrokenBarrierError:
                pass
        return data

    monkeypatch.setattr(case_service, "_load", slow_load)
    results = []

    def run(new_status):
        results.append(change_status(None, "reviewer", "u-rev", "C001", new_status,
                                     reason="흐림", data_dir=tmp_path))

    threads = [threading.Thread(target=run, args=(s,)) for s in ("done", "recheck")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(ok for ok, _ in results) == [False, True]
    logs = json.loads((tmp_path / "status_logs_local.json").read_text(encoding="utf-8"))
    assert [log["from_status"] for log in logs.values()] == ["in_review"]


class FakeFirestore:
    """cases 문서 하나와 batch, write_option(last_update_time)만 흉내 낸다."""

    def __init__(self, case):
        self.case = dict(case)
        self.update_time = 1
        self.logs = []
        self.on_get = None

    def collection(self, name):
        return _Collection(self, name)

    def batch(self):
        return _Batch(self)

    def write_option(self, last_update_time):
        return {"last_update_time": last_update_time}


class _Collection:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def document(self, doc_id=None):
        return _Ref(self.db, self.name)


class _Ref:
    def __init__(self, db, collection):
        self.db, self.collection = db, collection

    def get(self):
        data = dict(self.db.case)
        snap = type("Snap", (), {
            "exists": True, "update_time": self.db.update_time, "to_dict": lambda _: dict(data),
        })()
        if self.db.on_get:
            self.db.on_get()
        return snap


class _Batch:
    def __init__(self, db):
        self.db, self.ops = db, []

    def update(self, ref, updates, option=None):
        self.ops.append(("update", updates, option))

    def set(self, ref, value):
        self.ops.append(("set", value, None))

    def commit(self):
        for kind, _, option in self.ops:
            if kind == "update" and option and option["last_update_time"] != self.db.update_time:
                raise FailedPrecondition("stale")
        for kind, value, _ in self.ops:
            if kind == "update":
                self.db.case.update(value)
                self.db.update_time += 1
            else:
                self.db.logs.append(value)


def test_firestore_change_applies_when_untouched():
    db = FakeFirestore(IN_REVIEW)

    ok, _ = change_status(db, "reviewer", "u-rev", "C001", "done")

    assert ok
    assert db.case["status"] == "done"
    assert [log["to_status"] for log in db.logs] == ["done"]


def test_firestore_change_rejected_if_case_changed_after_read():
    db = FakeFirestore(IN_REVIEW)

    def someone_else_changes():
        db.on_get = None
        db.case["status"] = "recheck"
        db.update_time += 1

    db.on_get = someone_else_changes

    ok, msg = change_status(db, "reviewer", "u-rev", "C001", "done")

    assert (ok, msg) == (False, CONFLICT_MESSAGE)
    assert db.case["status"] == "recheck"
    assert db.logs == []
