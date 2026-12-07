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


# --- screening designs and aliasing ----------------------------------------


@pytest.mark.parametrize("n", [n for n in range(4, 101, 4) if n not in (52, 92, 100)])
def test_hadamard_matrices(n):
    H = design.hadamard_matrix(n)
    assert H is not None
    assert set(np.unique(H)) == {-1.0, 1.0}
    np.testing.assert_allclose(H.T @ H, n * np.eye(n))


def test_hadamard_unavailable():
    assert design.hadamard_matrix(6) is None
    assert design.hadamard_matrix(92) is None


@pytest.mark.parametrize("m", [2, 4, 6, 8, 10, 12, 14, 18, 20, 24, 30, 32])
def test_conference_matrices(m):
    C = design.conference_matrix(m)
    np.testing.assert_allclose(np.diag(C), 0)
    off = C[~np.eye(m, dtype=bool)]
    assert set(np.unique(off)) == {-1.0, 1.0}
    np.testing.assert_allclose(C.T @ C, (m - 1) * np.eye(m))


def test_conference_unavailable():
    assert design.conference_matrix(16) is None


@pytest.mark.parametrize(
    "k, runs", [(3, 4), (4, 8), (7, 8), (8, 12), (11, 12), (12, 16), (19, 20), (23, 24), (27, 28)]
)
def test_plackett_burman(k, runs):
    actual = design.plackett_burman(_factors(k), randomise=False, coded=True)
    assert len(actual) == runs
    assert _is_orthogonal(actual)
    # first run is all low
    assert (actual.iloc[0] == -1).all()


def test_plackett_burman_12_is_the_classic_cyclic_design():
    actual = design.plackett_burman(_factors(11), randomise=False, coded=True)
    first = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]
    m = actual.to_numpy()
    for i in range(11):
        np.testing.assert_array_equal(m[i + 1], np.roll(first, i))


def test_plackett_burman_choose_runs_and_errors():
    assert len(design.plackett_burman(_factors(5), runs=12, randomise=False)) == 12
    with pytest.raises(ValueError):
        design.plackett_burman(_factors(5), runs=4)
    with pytest.raises(ValueError):
        design.plackett_burman(_factors(5), runs=92)


def test_plackett_burman_real_units():
    actual = design.plackett_burman(FACTORS, randomise=False)
    assert set(actual["Temperature"]) == {20, 80}


def test_plackett_burman_12_partial_aliasing():
    pb = design.plackett_burman(_factors(11), randomise=False, coded=True)
    a = design.alias_matrix(pb)
    # every main effect is partly aliased with the 2FIs not involving it
    assert set(np.round(np.abs(a.to_numpy()), 6).ravel()) == {0, round(1 / 3, 6)}
    assert a.loc["A", "AB"] == 0


@pytest.mark.parametrize("k, runs", [(3, 9), (4, 9), (5, 13), (6, 13), (8, 17), (10, 21), (12, 25), (15, 37)])
def test_definitive_screening(k, runs):
    actual = design.definitive_screening(_factors(k), randomise=False, coded=True)
    assert len(actual) == runs
    m = actual.to_numpy()
    assert set(np.unique(m)) == {-1.0, 0.0, 1.0}
    # mirror-image pairs and a centre point
    n = (runs - 1) // 2
    np.testing.assert_array_equal(m[:n], -m[n : 2 * n])
    assert (m[-1] == 0).all()
    # main effects orthogonal to each other
    gram = m.T @ m
    np.testing.assert_allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-9)
    # main effects clear of every 2FI and squared term
    a = design.alias_matrix(actual, quadratic=True)
    assert (a.to_numpy() == 0).all()


def test_definitive_screening_extra_centres_and_errors():
    actual = design.definitive_screening(
        _factors(6), extra_centre_points=2, randomise=False
    )
    assert len(actual) == 15
    with pytest.raises(ValueError):
        design.definitive_screening(_factors(2))


def test_alias_structure():
    assert design.alias_structure(["D=AB", "E=AC"], 5) == [
        "A = BD = CE", "B = AD", "C = AE", "D = AB", "E = AC",
        "BC = DE", "BE = CD",
    ]
    assert design.alias_structure(["C=-AB"], 3) == ["A = -BC", "B = -AC", "C = -AB"]
    assert design.alias_structure(["D=ABC"], 4, max_order=1) == ["A", "B", "C", "D"]
    assert design.alias_structure([], 3) == [
        "A", "B", "C", "AB", "AC", "BC",
    ]


def test_alias_matrix_matches_alias_structure():
    frac = design.fractional_factorial(
        _factors(5), generators=["D=AB", "E=AC"], randomise=False, coded=True
    )
    a = design.alias_matrix(frac)
    # sign of the alias follows the sign in the design (all + here)
    assert a.loc["A", "BD"] == 1 and a.loc["A", "CE"] == 1
    assert a.loc["D", "AB"] == 1
    assert a.loc["A", "BC"] == 0


def test_alias_matrix_real_units_and_names():
    runs = design.fractional_factorial(FACTORS, generators=["C=AB"], randomise=False)
    a = design.alias_matrix(runs, FACTORS, labels="names")
    assert a.loc["pH", "Temperature × Time"] == 1
    with pytest.raises(ValueError):
        design.alias_matrix(runs, FACTORS, labels="emoji")


@pytest.mark.parametrize("k, resolution", [(19, 4), (23, 4), (25, 3), (13, 5)])
def test_generator_search_large_designs(k, resolution):
    import time

    start = time.time()
    gens = design.fractional_factorial_generators(k, resolution)
    assert design.design_resolution(gens, k) >= resolution
    assert time.time() - start < 20


# --- categorical factors, blocking and crossing -----------------------------

MIXED = {"Temperature": [20, 80], "Time": [10, 30], "Solvent": ["water", "ethanol"]}


def test_is_categorical():
    assert design.is_categorical(["water", "ethanol"])
    assert design.is_categorical(design.Categorical([1, 2, 3]))
    assert not design.is_categorical([20, 80])
    assert "Solvent" not in design.factor_ranges(MIXED)


def test_full_factorial_two_level_categorical():
    actual = design.full_factorial(MIXED, centre_points=2, randomise=False)
    assert len(actual) == 8 + 2 * 2
    assert set(actual["Solvent"]) == {"water", "ethanol"}
    corners = actual.iloc[:8]
    assert (corners.groupby("Solvent").size() == 4).all()
    centres = actual.iloc[8:]
    assert (centres["Temperature"] == 50).all()
    assert sorted(centres["Solvent"]) == ["ethanol", "ethanol", "water", "water"]
    coded = design.full_factorial(MIXED, randomise=False, coded=True)
    assert set(coded["Temperature"]) == {-1.0, 1.0}
    assert set(coded["Solvent"]) == {"water", "ethanol"}


def test_full_factorial_many_level_categorical():
    factors = {
        "Temperature": [20, 80],
        "Time": [10, 30],
        "Solvent": design.Categorical(["water", "ethanol", "toluene"]),
    }
    actual = design.full_factorial(factors, centre_points=1, replicates=2, randomise=False)
    assert len(actual) == 2 * 4 * 3 + 3
    # every solvent gets the whole 2^2 design
    for solvent, part in actual.iloc[:12].groupby("Solvent"):
        assert len(part) == 4
        assert len(part[["Temperature", "Time"]].drop_duplicates()) == 4
    assert list(actual.iloc[-3:]["Solvent"]) == ["water", "ethanol", "toluene"]
    with pytest.raises(ValueError):
        design.full_factorial(factors, blocks=2)


def test_categorical_repeated_level_rejected():
    with pytest.raises(ValueError):
        design.full_factorial({"A": [0, 1], "S": ["x", "x"]})


def test_fractional_and_pb_with_two_level_categorical():
    factors = {**MIXED, "pH": [4, 8]}
    frac = design.fractional_factorial(factors, resolution=4, randomise=False)
    assert len(frac) == 8
    pb = design.plackett_burman(factors, runs=8, randomise=False)
    assert set(pb["Solvent"]) == {"water", "ethanol"}
    three = {**factors, "Solvent": ["a", "b", "c"]}
    with pytest.raises(ValueError):
        design.fractional_factorial(three, resolution=3)
    with pytest.raises(ValueError):
        design.plackett_burman(three)


@pytest.mark.parametrize(
    "builder",
    [
        lambda f: design.central_composite(f),
        lambda f: design.box_behnken(f),
        lambda f: design.definitive_screening(f),
    ],
)
def test_response_surface_designs_reject_categoricals(builder):
    with pytest.raises(ValueError, match="cross"):
        builder({**MIXED, "pH": [4, 8]})


def test_cross():
    ccd = design.central_composite(
        {"T": [20, 80], "t": [10, 30]}, centre_points=2, seed=3
    )
    actual = design.cross(ccd, {"Solvent": ["water", "ethanol"]}, randomise=False)
    assert len(actual) == 2 * len(ccd)
    assert list(actual.index) == list(range(1, 2 * len(ccd) + 1))
    water = actual[actual["Solvent"] == "water"][["T", "t"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(water, ccd.sort_index()[["T", "t"]].reset_index(drop=True))
    with pytest.raises(ValueError):
        design.cross(actual, {"Solvent": ["x", "y"]})
    with pytest.raises(ValueError):
        design.cross(ccd, {})


@pytest.mark.parametrize(
    "k, n_blocks, expected",
    [
        (3, 2, ["ABC"]),
        (4, 2, ["ABCD"]),
        (5, 2, ["ABCDE"]),
        (6, 8, ["ABCD", "ABEF", "ACE"]),
    ],
)
def test_block_generators(k, n_blocks, expected):
    assert design.block_generators(k, n_blocks) == expected


def test_block_generators_four_blocks_keep_main_effects_and_2fis_clear():
    for k in (4, 5, 6):
        words = design.block_generators(k, 4)
        a, b = (design._word_to_mask(w) for w in words)
        for w in (a, b, a ^ b):
            assert bin(w).count("1") >= 2
        if k >= 5:
            assert min(bin(w).count("1") for w in (a, b, a ^ b)) >= 3


def test_block_generators_errors():
    with pytest.raises(ValueError):
        design.block_generators(3, 3)
    with pytest.raises(ValueError):
        design.block_generators(3, 8)
    assert design.block_generators(3, 1) == []


def test_full_factorial_blocks():
    actual = design.full_factorial(
        _factors(3), blocks=2, centre_points=2, randomise=False, coded=True
    )
    assert list(actual.columns) == ["x0", "x1", "x2", "Block"]
    assert len(actual) == 8 + 2 * 2
    for block, part in actual.groupby("Block"):
        corners = part[(part[["x0", "x1", "x2"]] != 0).any(axis=1)]
        assert len(corners) == 4
        # block 1 holds the runs where ABC = -1
        abc = corners.prod(axis=1, numeric_only=True) / block
        assert len(set(np.sign(corners["x0"] * corners["x1"] * corners["x2"]))) == 1
        assert ((part[["x0", "x1", "x2"]] == 0).all(axis=1)).sum() == 2
    # blocks stay together when randomised
    shuffled = design.full_factorial(_factors(3), blocks=2, seed=4)
    assert list(shuffled["Block"]) == sorted(shuffled["Block"])


def test_blocks_orthogonal_to_main_effects_and_2fis():
    actual = design.full_factorial(_factors(5), blocks=4, randomise=False, coded=True)
    x = actual[[f"x{i}" for i in range(5)]].to_numpy()
    blocks = pd.get_dummies(actual["Block"]).to_numpy(dtype=float)
    blocks -= blocks.mean(axis=0)
    cols = [x[:, i] for i in range(5)] + [
        x[:, i] * x[:, j] for i, j in itertools.combinations(range(5), 2)
    ]
    for col in cols:
        np.testing.assert_allclose(blocks.T @ col, 0, atol=1e-9)


def test_fractional_blocks_and_chosen_words():
    actual = design.fractional_factorial(
        _factors(6), resolution=4, blocks=2, randomise=False, coded=True
    )
    assert set(actual["Block"]) == {1, 2}
    chosen = design.full_factorial(
        _factors(3), block_words=["AB"], randomise=False, coded=True
    )
    signs = chosen["x0"] * chosen["x1"]
    assert (chosen.loc[signs > 0, "Block"] == 2).all()
    with pytest.raises(ValueError):
        design.full_factorial(_factors(3), blocks=4, block_words=["AB"])
    with pytest.raises(ValueError):
        design.full_factorial(_factors(3), block_words=["AD"])


def test_blocks_with_replicates():
    actual = design.full_factorial(
        _factors(3), blocks=2, replicates=2, centre_points=1, randomise=False
    )
    assert sorted(set(actual["Block"])) == [1, 2, 3, 4]
    assert (actual.groupby("Block").size() == 5).all()


# ---------------------------------------------------------------------------
# Mixture designs
# ---------------------------------------------------------------------------

THREE_COMPONENTS = ["A", "B", "C"]


@pytest.mark.parametrize("q, m, n", [(3, 2, 6), (3, 3, 10), (4, 2, 10), (4, 3, 20)])
def test_simplex_lattice_size_and_sums(q, m, n):
    names = [f"x{i}" for i in range(q)]
    runs = design.simplex_lattice(names, degree=m, randomise=False)
    assert len(runs) == n
    np.testing.assert_allclose(runs.sum(axis=1), 1)
    # every proportion is a multiple of 1/m
    np.testing.assert_allclose((runs * m).round(), runs * m, atol=1e-9)
    # pure components first
    np.testing.assert_allclose(runs.iloc[:q].to_numpy(), np.eye(q))


def test_simplex_centroid_and_extras():
    runs = design.simplex_centroid(THREE_COMPONENTS, randomise=False)
    assert len(runs) == 7
    np.testing.assert_allclose(runs.iloc[-1], [1 / 3] * 3)
    more = design.simplex_centroid(
        THREE_COMPONENTS, axial=True, centre_points=2, randomise=False
    )
    assert len(more) == 7 + 3 + 2
    np.testing.assert_allclose(more.iloc[7], [2 / 3, 1 / 6, 1 / 6])
    assert len(design.simplex_centroid(["a", "b", "c", "d"], randomise=False)) == 15
    pct = design.simplex_lattice(THREE_COMPONENTS, total=100, randomise=False)
    np.testing.assert_allclose(pct.sum(axis=1), 100)
    shuffled = design.simplex_lattice(THREE_COMPONENTS, seed=3, replicates=2)
    assert len(shuffled) == 12
    assert sorted(shuffled.index) == list(range(1, 13))


def test_lattice_with_lower_bounds_uses_pseudo_components():
    comps = {"A": [0.2, 1], "B": [0.1, 1], "C": [0, 1]}
    runs = design.simplex_lattice(comps, randomise=False)
    np.testing.assert_allclose(runs.iloc[0], [0.9, 0.1, 0.0])
    np.testing.assert_allclose(runs.sum(axis=1), 1)
    pseudo = design.to_pseudo_components(runs, comps)
    np.testing.assert_allclose(pseudo.iloc[:3].to_numpy(), np.eye(3))
    with pytest.raises(ValueError, match="extreme_vertices"):
        design.simplex_lattice({"A": [0, 0.5], "B": [0, 1], "C": [0, 1]})


@pytest.mark.parametrize(
    "bad",
    [
        ["A"],
        ["A", "A"],
        {"A": [0.6, 1], "B": [0.6, 1]},
        {"A": [0, 0.3], "B": [0, 0.3]},
        {"A": [0.5, 0.2], "B": [0, 1]},
    ],
)
def test_mixture_bad_components(bad):
    with pytest.raises(ValueError):
        design.simplex_lattice(bad)


def test_extreme_vertices():
    comps = {"Water": [0.1, 0.6], "Ethanol": [0.1, 0.5], "Acetone": [0.2, 0.7]}
    corners = design.mixture_vertices(comps)
    assert len(corners) == 6
    for name, (lo, hi) in comps.items():
        assert corners[name].between(lo - 1e-9, hi + 1e-9).all()
    np.testing.assert_allclose(corners.sum(axis=1), 1)
    runs = design.extreme_vertices(comps, randomise=False)
    # 6 corners, 6 edge midpoints (a hexagon) and the centroid
    assert len(runs) == 13
    np.testing.assert_allclose(runs.iloc[-1], corners.mean())
    np.testing.assert_allclose(runs.sum(axis=1), 1)
    bare = design.extreme_vertices(
        comps, edge_centroids=False, centroid=False, randomise=False
    )
    assert len(bare) == 6
    with pytest.raises(ValueError):
        design.extreme_vertices(comps, centroid=False, centre_points=1)


def test_extreme_vertices_unconstrained_is_simplex_centroid_part():
    comps = {c: [0, 1] for c in THREE_COMPONENTS}
    runs = design.extreme_vertices(comps, randomise=False)
    lattice = design.simplex_centroid(THREE_COMPONENTS, randomise=False)
    assert sorted(map(tuple, runs.round(6).to_numpy())) == sorted(
        map(tuple, lattice.round(6).to_numpy())
    )


def test_extreme_vertices_four_components():
    comps = {"A": [0.1, 0.5], "B": [0.1, 0.5], "C": [0.1, 0.5], "D": [0.1, 0.5]}
    corners = design.mixture_vertices(comps)
    np.testing.assert_allclose(corners.sum(axis=1), 1)
    runs = design.extreme_vertices(comps, randomise=False)
    np.testing.assert_allclose(runs.sum(axis=1), 1)
    assert len(runs) > len(corners)


# ---------------------------------------------------------------------------
# D-optimal designs
# ---------------------------------------------------------------------------


def test_model_matrix_terms():
    pts = pd.DataFrame({"x": [0, 5, 10], "S": ["a", "b", "a"]})
    X = design.model_matrix(pts, "quadratic")
    assert list(X.columns) == ["1", "x", "S[a]", "x*S[a]", "x**2"]
    np.testing.assert_allclose(X["x"], [-1, 0, 1])
    X = design.model_matrix(pts, "linear", ranges={"x": (0, 20)})
    np.testing.assert_allclose(X["x"], [-1, -0.5, 0])
    with pytest.raises(ValueError):
        design.model_matrix(pts, "cubic")
    with pytest.raises(ValueError):
        design.model_matrix(pd.DataFrame({"x": [1, 1]}))


def test_d_efficiency_of_factorials():
    ff = design.full_factorial(
        {"a": [-1, 1], "b": [-1, 1], "c": [-1, 1]}, randomise=False
    )
    assert design.d_efficiency(ff, "linear") == pytest.approx(100)
    assert design.d_efficiency(ff, "interaction") == pytest.approx(100)
    half = design.fractional_factorial(
        {"a": [-1, 1], "b": [-1, 1], "c": [-1, 1]}, resolution=3, randomise=False
    )
    assert design.d_efficiency(half, "linear") == pytest.approx(100)
    assert design.d_efficiency(half, "interaction") == 0


def test_d_optimal_finds_the_factorial():
    grid = design.general_full_factorial({k: [-1, 0, 1] for k in "abc"})
    runs = design.d_optimal(grid, 8, "linear", seed=0)
    assert runs.attrs["d_efficiency"] == pytest.approx(100)
    assert set(runs[["a", "b", "c"]].abs().to_numpy().ravel()) == {1}
    assert sorted(runs.index) == list(range(1, 9))
    assert runs["candidate"].is_unique


def test_d_optimal_quadratic_on_constrained_region():
    grid = design.general_full_factorial(
        {"x1": np.linspace(-1, 1, 5), "x2": np.linspace(-1, 1, 5)}
    )
    grid = grid[grid.x1 + grid.x2 <= 1]
    runs = design.d_optimal(grid, 9, "quadratic", seed=1, randomise=False)
    assert (runs.x1 + runs.x2 <= 1).all()
    # better than a random choice of the same size
    rng = np.random.default_rng(0)
    random_runs = grid.iloc[rng.choice(len(grid), 9, replace=False)]
    assert design.d_efficiency(runs, "quadratic", ranges={"x1": (-1, 1), "x2": (-1, 1)}) > (
        design.d_efficiency(random_runs, "quadratic", ranges={"x1": (-1, 1), "x2": (-1, 1)})
    )


def test_d_optimal_include_repeats_and_labels():
    solvents = pd.DataFrame(
        {"t1": [-2.8, -2.1, -1.2, -0.5, 0.0, 0.6, 1.3, 1.3, 3.2],
         "t2": [0.6, 0.5, -0.3, 0.1, -0.8, 0.6, 0.8, -1.2, 1.3]},
        index=["hexane", "toluene", "EtOAc", "DCM", "acetone", "EtOH", "MeOH",
               "MeCN", "water"],
    )
    runs = design.d_optimal(solvents, 4, "linear", include=["acetone"], seed=2,
                            randomise=False)
    assert runs["candidate"].iloc[0] == "acetone"
    assert set(runs["candidate"]) <= set(solvents.index)
    rep = design.d_optimal(solvents.iloc[:4], 6, "linear", allow_repeats=True, seed=0)
    assert len(rep) == 6
    with pytest.raises(ValueError):
        design.d_optimal(solvents, 2, "linear")  # fewer runs than terms
    with pytest.raises(ValueError):
        design.d_optimal(solvents.iloc[:3], 4, "linear")  # no repeats allowed
    with pytest.raises(ValueError):
        design.d_optimal(solvents, 4, include=["benzene"])
    with pytest.raises(ValueError):
        design.d_optimal(solvents.iloc[:3], 3, "quadratic")  # cannot support


def test_d_optimal_with_categorical_and_mixture():
    cands = design.general_full_factorial({"T": [20, 50, 80], "S": ["w", "e", "m"]})
    runs = design.d_optimal(cands, 6, "linear", seed=0, randomise=False)
    assert set(runs["S"]) == {"w", "e", "m"}
    assert set(runs["T"]) == {20, 80}
    comps = {"Water": [0.1, 0.6], "Ethanol": [0.1, 0.5], "Acetone": [0.2, 0.7]}
    ev = design.extreme_vertices(comps, randomise=False)
    mix = design.d_optimal(ev, 7, "scheffe_quadratic", seed=0)
    np.testing.assert_allclose(mix[list(comps)].sum(axis=1), 1)
    assert mix.attrs["d_efficiency"] > 0


def test_d_optimal_matches_brute_force():
    comps = {"Water": [0.1, 0.6], "Ethanol": [0.1, 0.5], "Acetone": [0.2, 0.7]}
    ev = design.extreme_vertices(comps, randomise=False)
    F = design.model_matrix(ev, "scheffe_quadratic").to_numpy()

    def logdet(rows):
        return np.linalg.slogdet(F[list(rows)].T @ F[list(rows)])[1]

    best = max(itertools.combinations(range(len(ev)), 7), key=logdet)
    runs = design.d_optimal(ev, 7, "scheffe_quadratic", seed=0)
    chosen = [ev.index.get_loc(c) for c in runs["candidate"]]
    assert logdet(chosen) == pytest.approx(logdet(best))
