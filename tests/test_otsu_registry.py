import numpy as np
import pytest

from algorithms.recommend import generate_candidates
from algorithms.registry import ALGORITHMS, run_algorithm, uses_quality_metrics


def two_level_image():
    """왼쪽은 어둡고 오른쪽은 밝은 영상 (Otsu가 가운데에서 나눠야 함)."""
    img = np.full((16, 16), 40, dtype=np.uint8)
    img[:, 8:] = 200
    return img


def test_otsu_has_bool_param():
    spec = ALGORITHMS["otsu"]["params"]["invert"]
    assert spec["default"] is False
    assert spec.get("label")


def test_otsu_gives_only_black_and_white():
    out = run_algorithm("otsu", two_level_image())
    assert set(np.unique(out)) == {0, 255}
    assert out[0, 0] == 0 and out[0, -1] == 255


def test_invert_flips_result():
    img = two_level_image()
    normal = run_algorithm("otsu", img, {"invert": False})
    flipped = run_algorithm("otsu", img, {"invert": True})
    assert np.array_equal(flipped, 255 - normal)


def test_numpy_bool_accepted():
    run_algorithm("otsu", two_level_image(), {"invert": np.bool_(True)})


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 0.5])
def test_invert_must_be_true_or_false(bad):
    with pytest.raises(ValueError, match="참/거짓"):
        run_algorithm("otsu", two_level_image(), {"invert": bad})


def test_number_param_still_rejects_bool():
    with pytest.raises(ValueError, match="숫자"):
        run_algorithm("median", two_level_image(), {"ksize": True})


def test_only_otsu_skips_quality_metrics():
    assert uses_quality_metrics("otsu") is False
    for key in ALGORITHMS:
        if key != "otsu":
            assert uses_quality_metrics(key) is True, key


def test_recommend_candidates_have_no_otsu():
    # 추천 화면은 화질 지표로 점수를 매기므로 이진화(Otsu)가 후보에 들어가면 안 된다
    assert all(c["filter"] != "otsu" for c in generate_candidates())
