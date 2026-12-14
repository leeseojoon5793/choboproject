from modules.case_list import count_by_status, filter_cases

CASES = [
    {"case_id": "C002-LOW", "title": "저선량 흉부 CT 시연", "status": "in_review", "assignee": "rev1"},
    {"case_id": "DEMO-002", "title": "샘플 2", "status": "received", "assignee": ""},
    {"case_id": "DEMO-003", "title": "샘플 3", "status": "assigned", "assignee": "rev2"},
    {"case_id": "DEMO-004", "title": "샘플 4", "status": "done", "assignee": "rev1"},
]


def ids(cases):
    return [c["case_id"] for c in cases]


def test_count_by_status():
    counts = count_by_status(CASES)
    assert counts == {"received": 1, "assigned": 1, "in_review": 1, "recheck": 0, "done": 1}


def test_filter_keyword_matches_id_and_title():
    assert ids(filter_cases(CASES, keyword="demo-00")) == ["DEMO-002", "DEMO-003", "DEMO-004"]
    assert ids(filter_cases(CASES, keyword="시연")) == ["C002-LOW"]


def test_filter_waiting_excludes_done():
    assert "DEMO-004" not in ids(filter_cases(CASES, status="waiting"))
    assert ids(filter_cases(CASES, status="done")) == ["DEMO-004"]


def test_filter_assignee():
    assert ids(filter_cases(CASES, assignee="none")) == ["DEMO-002"]
    assert ids(filter_cases(CASES, assignee="rev1")) == ["C002-LOW", "DEMO-004"]


def test_filters_combine():
    assert ids(filter_cases(CASES, status="waiting", assignee="rev1")) == ["C002-LOW"]