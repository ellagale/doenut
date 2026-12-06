import itertools

import numpy as np
import pandas as pd
import pytest

from doenut import design

FACTORS = {
    "Temperature": [20, 80],
    "Time": [10, 30],
    "pH": [4, 8],
}


def _factors(k):
    return {f"x{i}": [0, 10] for i in range(k)}


def _is_orthogonal(coded: pd.DataFrame) -> bool:
    """Every column balanced, and every pair of columns orthogonal."""
    m = coded.to_numpy()
    return np.allclose(m.sum(axis=0), 0) and np.allclose(
        m.T @ m, len(m) * np.eye(m.shape[1])
    )


# --- full factorial ---------------------------------------------------------


def test_full_factorial_standard_order():
    actual = design.full_factorial(FACTORS, randomise=False, coded=True)
    expected = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [-1, 1, -1],
            [1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [-1, 1, 1],
            [1, 1, 1],
        ]
    )
    assert list(actual.columns) == list(FACTORS)
    assert actual.index.name == "std_order"
    assert list(actual.index) == list(range(1, 9))
    np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_full_factorial_real_units():
    actual = design.full_factorial(FACTORS, randomise=False)
    assert set(actual["Temperature"]) == {20, 80}
    assert set(actual["Time"]) == {10, 30}
    assert set(actual["pH"]) == {4, 8}


def test_full_factorial_uses_min_and_max_of_longer_lists():
    actual = design.full_factorial(
        {"a": [3, 1, 2], "b": [0, 5]}, centre_points=1, randomise=False
    )
    assert set(actual["a"]) == {1, 2, 3}
    assert actual.iloc[-1].tolist() == [2, 2.5]


def test_full_factorial_centre_points_and_replicates():
    actual = design.full_factorial(
        FACTORS, centre_points=3, replicates=2, randomise=False
    )
    assert len(actual) == 2 * 8 + 3
    centres = actual.iloc[-3:]
    assert (centres["Temperature"] == 50).all()
    assert (centres["Time"] == 20).all()
    assert (centres["pH"] == 6).all()
    # each factorial run appears exactly twice
    counts = actual.iloc[:-3].value_counts()
    assert (counts == 2).all() and len(counts) == 8


def test_randomise_is_a_reproducible_permutation():
    ordered = design.full_factorial(FACTORS, centre_points=2, randomise=False)
    a = design.full_factorial(FACTORS, centre_points=2, seed=1)
    b = design.full_factorial(FACTORS, centre_points=2, seed=1)
    c = design.full_factorial(FACTORS, centre_points=2, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.index.equals(c.index)
    assert not a.index.equals(ordered.index)
    # same runs, just reordered, and std_order still labels them
    pd.testing.assert_frame_equal(a.sort_index(), ordered)


def test_coded_and_real_round_trip():
    real = design.full_factorial(FACTORS, centre_points=1, seed=0)
    coded = design.real_to_coded(real, FACTORS)
    pd.testing.assert_frame_equal(
        coded, design.full_factorial(FACTORS, centre_points=1, seed=0, coded=True)
    )
    pd.testing.assert_frame_equal(design.coded_to_real(coded, FACTORS), real)


@pytest.mark.parametrize(
    "bad, error",
    [
        ([1, 2], TypeError),
        ({}, ValueError),
        ({"a": 5}, TypeError),
        ({"a": [5]}, ValueError),
        ({"a": [5, 5]}, ValueError),
    ],
)
def test_full_factorial_rejects_bad_factors(bad, error):
    with pytest.raises(error):
        design.full_factorial(bad)


def test_bad_counts_rejected():
    with pytest.raises(ValueError):
        design.full_factorial(FACTORS, replicates=0)
    with pytest.raises(ValueError):
        design.full_factorial(FACTORS, centre_points=-1)


# --- generators and resolution ----------------------------------------------


def test_defining_relation_textbook_example():
    # 2^(5-2) with D=AB, E=AC: I = ABD = ACE = BCDE
    assert design.defining_relation(["D=AB", "E=AC"], 5) == ["ABD", "ACE", "BCDE"]
    assert design.design_resolution(["D=AB", "E=AC"], 5) == 3
    assert design.design_resolution(["ABC"], 4) == 4
    assert design.design_resolution([], 4) is None


def test_generator_parsing_errors():
    with pytest.raises(ValueError):
        design.defining_relation(["E=ABC"], 4)  # wrong target letter
    with pytest.raises(ValueError):
        design.defining_relation(["ABD"], 4)  # uses a generated factor
    with pytest.raises(ValueError):
        design.defining_relation(["AAB"], 4)  # repeated factor
    with pytest.raises(ValueError):
        design.defining_relation(["A1"], 4)


def test_factor_letters_skip_i():
    assert design.factor_letter(7) == "H"
    assert design.factor_letter(8) == "J"


@pytest.mark.parametrize("k", sorted(design._STANDARD_DESIGNS))
def test_standard_table_resolutions_are_correct(k):
    for p, resolution, gens in design._STANDARD_DESIGNS[k]:
        assert design.design_resolution(gens, k) == resolution, (k, p)


@pytest.mark.parametrize(
    "k, resolution, runs",
    [
        (3, 3, 4),
        (4, 3, 8),
        (4, 4, 8),
        (5, 3, 8),
        (5, 4, 16),
        (5, 5, 16),
        (6, 4, 16),
        (7, 3, 8),
        (7, 4, 16),
        (7, 5, 64),
        (8, 4, 16),
        (8, 5, 64),
        (11, 3, 16),
        (11, 4, 32),
        (12, 3, 16),
        (16, 4, 32),
        (15, 3, 16),
    ],
)
def test_smallest_design_for_resolution(k, resolution, runs):
    gens = design.fractional_factorial_generators(k, resolution)
    assert design.design_resolution(gens, k) >= resolution
    actual = design.fractional_factorial(
        _factors(k), resolution=resolution, randomise=False, coded=True
    )
    assert len(actual) == runs
    assert _is_orthogonal(actual)
    # no two runs are the same
    assert not actual.duplicated().any()


def test_no_fraction_falls_back_to_full_factorial():
    assert design.fractional_factorial_generators(4, 5) == []
    actual = design.fractional_factorial(
        _factors(4), resolution=5, randomise=False
    )
    expected = design.full_factorial(_factors(4), randomise=False)
    pd.testing.assert_frame_equal(actual, expected)


def test_resolution_below_three_rejected():
    with pytest.raises(ValueError):
        design.fractional_factorial(_factors(4), resolution=2)


def test_fractional_factorial_from_generators():
    actual = design.fractional_factorial(
        _factors(4), generators=["D=ABC"], randomise=False, coded=True
    )
    assert len(actual) == 8
    m = actual.to_numpy()
    np.testing.assert_array_equal(m[:, 3], m[:, 0] * m[:, 1] * m[:, 2])
    # same thing without the "D=" part
    pd.testing.assert_frame_equal(
        actual,
        design.fractional_factorial(
            _factors(4), generators=["ABC"], randomise=False, coded=True
        ),
    )


def test_fractional_factorial_is_subset_of_full():
    frac = design.fractional_factorial(
        _factors(5), resolution=3, randomise=False, coded=True
    )
    full = design.full_factorial(_factors(5), randomise=False, coded=True)
    full_runs = set(map(tuple, full.to_numpy()))
    assert all(tuple(r) in full_runs for r in frac.to_numpy())


def test_fractional_factorial_needs_one_of_resolution_or_generators():
    with pytest.raises(ValueError):
        design.fractional_factorial(_factors(4))
    with pytest.raises(ValueError):
        design.fractional_factorial(_factors(4), resolution=4, generators=["ABC"])


def test_fractional_factorial_centre_points_replicates():
    actual = design.fractional_factorial(
        _factors(5), resolution=5, centre_points=4, replicates=2, seed=3
    )
    assert len(actual) == 16 * 2 + 4
    assert (actual == 5).all(axis=1).sum() == 4
    assert sorted(actual.index) == list(range(1, 37))


# --- general full factorial -------------------------------------------------


def test_general_full_factorial():
    factors = {"P": [50, 60, 70], "T": [290, 320, 350], "Cat": ["x", "y"]}
    actual = design.general_full_factorial(factors)
    assert actual.shape == (18, 3)
    assert list(map(tuple, actual.to_numpy())) == list(
        itertools.product(*factors.values())
    )
    assert len(design.general_full_factorial(factors, replicates=2)) == 36


def test_negative_generator_gives_other_half():
    plus = design.fractional_factorial(
        _factors(3), generators=["C=AB"], randomise=False, coded=True
    )
    minus = design.fractional_factorial(
        _factors(3), generators=["C=-AB"], randomise=False, coded=True
    )
    m = minus.to_numpy()
    np.testing.assert_array_equal(m[:, 2], -m[:, 0] * m[:, 1])
    together = pd.concat([plus, minus]).to_numpy()
    full = design.full_factorial(_factors(3), randomise=False, coded=True)
    assert set(map(tuple, together)) == set(map(tuple, full.to_numpy()))
    assert design.defining_relation(["C=-AB"], 3) == ["-ABC"]
    assert design.defining_relation(["D=-AB", "E=AC"], 5) == [
        "-ABD", "ACE", "-BCDE"
    ]
    assert design.design_resolution(["C=-AB"], 3) == 3


# --- response surface designs ------------------------------------------------


def _quadratic_model_matrix(coded: pd.DataFrame) -> np.ndarray:
    x = coded.to_numpy()
    k = x.shape[1]
    cols = [np.ones(len(x))]
    cols += [x[:, i] for i in range(k)]
    cols += [x[:, i] * x[:, j] for i, j in itertools.combinations(range(k), 2)]
    cols += [x[:, i] ** 2 for i in range(k)]
    return np.column_stack(cols)


def _supports_quadratic(coded: pd.DataFrame) -> bool:
    m = _quadratic_model_matrix(coded)
    return np.linalg.matrix_rank(m) == m.shape[1]


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("kind", design.CCD_KINDS)
def test_central_composite_shape_and_model(k, kind):
    actual = design.central_composite(
        _factors(k), kind=kind, centre_points=3, randomise=False, coded=True
    )
    assert len(actual) == 2**k + 2 * k + 3
    assert _supports_quadratic(actual)
    m = actual.to_numpy()
    if kind == "faced":
        assert set(np.unique(m)) == {-1.0, 0.0, 1.0}
    elif kind == "circumscribed":
        assert np.isclose(np.abs(m).max(), (2**k) ** 0.25)
    else:
        assert np.isclose(np.abs(m).max(), 1.0)


def test_central_composite_standard_order():
    actual = design.central_composite(
        _factors(2), centre_points=2, randomise=False, coded=True
    )
    a = np.sqrt(2)
    expected = [
        [-1, -1], [1, -1], [-1, 1], [1, 1],
        [-a, 0], [a, 0], [0, -a], [0, a],
        [0, 0], [0, 0],
    ]
    np.testing.assert_allclose(actual.to_numpy(), expected)


def test_central_composite_real_units():
    factors = {"Temperature": [20, 80], "Time": [10, 30]}
    ccc = design.central_composite(factors, randomise=False)
    a = np.sqrt(2)
    assert np.isclose(ccc["Temperature"].min(), 50 - 30 * a)
    cci = design.central_composite(factors, kind="inscribed", randomise=False)
    assert cci["Temperature"].min() == pytest.approx(20)
    assert cci["Temperature"].max() == pytest.approx(80)
    # corners pulled in to 50 +/- 30 / sqrt(2)
    assert np.isclose(cci["Temperature"].iloc[0], 50 - 30 / a)


def test_central_composite_rotatable():
    # rotatable: prediction variance is the same at the same distance
    coded = design.central_composite(
        _factors(3), centre_points=6, randomise=False, coded=True
    )
    m = _quadratic_model_matrix(coded)
    inv = np.linalg.inv(m.T @ m)

    def variance(point):
        x = pd.DataFrame([point], columns=coded.columns)
        f = _quadratic_model_matrix(x)[0]
        return f @ inv @ f

    r = 1.2
    v1 = variance([r, 0, 0])
    v2 = variance([0, 0, r])
    v3 = variance([r / np.sqrt(3)] * 3)
    v4 = variance([r / np.sqrt(2), -r / np.sqrt(2), 0])
    assert np.allclose([v1, v2, v3, v4], v1)


def test_central_composite_orthogonal_alpha():
    # orthogonal: the centred squared columns are uncorrelated
    coded = design.central_composite(
        _factors(3), alpha="orthogonal", centre_points=4,
        randomise=False, coded=True,
    )
    sq = coded.to_numpy() ** 2
    sq = sq - sq.mean(axis=0)
    off_diagonal = (sq.T @ sq)[np.triu_indices(3, 1)]
    np.testing.assert_allclose(off_diagonal, 0, atol=1e-9)


def test_central_composite_alpha_values():
    assert design.central_composite_alpha(2) == pytest.approx(np.sqrt(2))
    assert design.central_composite_alpha(3) == pytest.approx(8**0.25)
    # 2^(5-1) corners: alpha = 16^(1/4)
    assert design.central_composite_alpha(5, resolution=5) == pytest.approx(2)
    assert design.central_composite_alpha(3, alpha=1.5) == 1.5
    with pytest.raises(ValueError):
        design.central_composite_alpha(3, alpha="nonsense")
    with pytest.raises(ValueError):
        design.central_composite_alpha(3, alpha=-1)


def test_central_composite_fractional_corners():
    actual = design.central_composite(
        _factors(5), resolution=5, centre_points=1, randomise=False, coded=True
    )
    assert len(actual) == 16 + 10 + 1
    assert _supports_quadratic(actual)


def test_central_composite_errors():
    with pytest.raises(ValueError):
        design.central_composite(_factors(1))
    with pytest.raises(ValueError):
        design.central_composite(_factors(3), kind="sideways")


@pytest.mark.parametrize(
    "k, runs", [(3, 12), (4, 24), (5, 40), (6, 48), (7, 56)]
)
def test_box_behnken(k, runs):
    actual = design.box_behnken(
        _factors(k), centre_points=3, randomise=False, coded=True
    )
    assert len(actual) == runs + 3
    m = actual.to_numpy()
    assert set(np.unique(m)) == {-1.0, 0.0, 1.0}
    # no run has every factor at an extreme
    assert not (np.abs(m) == 1).all(axis=1).any()
    # balanced: every column sums to zero
    np.testing.assert_allclose(m.sum(axis=0), 0)
    assert _supports_quadratic(actual)
    assert not actual.iloc[:-3].duplicated().any()


def test_box_behnken_three_factors_are_cube_edges():
    actual = design.box_behnken(_factors(3), randomise=False, coded=True)
    # every run has exactly one factor at its centre
    assert ((actual == 0).sum(axis=1) == 1).all()


def test_box_behnken_errors():
    with pytest.raises(ValueError):
        design.box_behnken(_factors(2))
    with pytest.raises(ValueError):
        design.box_behnken(_factors(8))
