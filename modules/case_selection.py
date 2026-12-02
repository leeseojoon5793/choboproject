"""목록에서 고른 케이스를 영상 판독 화면에서 미리 선택하는 로직 (역할 C)."""


def pick_case_id(case_ids: list[str], requested: str | None) -> str | None:
    """뷰어에서 처음 선택할 케이스 ID를 고른다.

    목록 화면이 넘겨준 requested가 볼 수 있는 케이스 중에 있으면 그것을,
    없거나 None이면 첫 번째 케이스를 고른다. 볼 수 있는 케이스가 없으면 None.
    """
    if not case_ids:
        return None
    if requested in case_ids:
        return requested
    return case_ids[0]
