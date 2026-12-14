from modules.case_service import list_visible_cases


def _case(case_id, created_by):
    return {"case_id": case_id, "status": "received", "created_by": created_by, "assignee": "",
            "created_at": f"2026-12-0{case_id[-1]}T00:00:00Z"}


class _Doc:
    def __init__(self, data):
        self.id = data["case_id"]
        self._data = data

    def to_dict(self):
        return dict(self._data)


class FakeFirestore:
    """collection("cases")[.where(filter=...)].stream()만 흉내 내고, 읽은 문서 수를 센다."""

    def __init__(self, cases):
        self.cases = cases
        self.filters = []
        self.reads = 0

    def collection(self, name):
        assert name == "cases"
        return _Query(self, None)


class _Query:
    def __init__(self, db, flt):
        self.db, self.flt = db, flt

    def where(self, *, filter):
        self.db.filters.append((filter.field_path, filter.op_string, filter.value))
        return _Query(self.db, filter)

    def stream(self):
        docs = [c for c in self.db.cases if self.flt is None or c.get(self.flt.field_path) == self.flt.value]
        self.db.reads += len(docs)
        return [_Doc(c) for c in docs]


CASES = [_case("C001", "u-reg"), _case("C002", "u-other"), _case("C003", "u-reg"), _case("C004", "u-other")]


def test_register_reads_only_own_cases_from_db():
    db = FakeFirestore(CASES)

    cases = list_visible_cases(db, "register", "u-reg")

    assert sorted(c["case_id"] for c in cases) == ["C001", "C003"]
    assert db.filters == [("created_by", "==", "u-reg")]
    assert db.reads == 2


def test_admin_and_reviewer_still_read_all():
    for role in ("admin", "reviewer"):
        db = FakeFirestore(CASES)

        cases = list_visible_cases(db, role, "u-x")

        assert len(cases) == 4
        assert db.filters == []


def test_register_filter_cannot_be_widened_by_caller():
    db = FakeFirestore(CASES)

    cases = list_visible_cases(db, "register", "u-reg", created_by="u-other")

    assert sorted(c["case_id"] for c in cases) == ["C001", "C003"]
