from modules.case_selection import pick_case_id


def test_requested_case_is_picked():
    assert pick_case_id(["C001", "C002", "C003"], "C002") == "C002"


def test_no_request_picks_first_case():
    assert pick_case_id(["C001", "C002"], None) == "C001"


def test_unknown_case_falls_back_to_first():
    assert pick_case_id(["C001", "C002"], "C999") == "C001"


def test_empty_request_string_falls_back_to_first():
    assert pick_case_id(["C001", "C002"], "") == "C001"


def test_no_visible_cases_returns_none():
    assert pick_case_id([], None) is None


def test_no_visible_cases_ignores_request():
    assert pick_case_id([], "C002") is None


def test_case_ids_are_not_changed():
    case_ids = ["C001", "C002"]
    pick_case_id(case_ids, "C002")
    assert case_ids == ["C001", "C002"]
