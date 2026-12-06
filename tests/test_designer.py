import pytest

import doenut

inputs = {
    "Pressure": [50, 60, 70],
    "Temperature": [290, 320, 350],
    "Flow rate": [0.9, 1.0],
}


def test_full_fact():
    """Test full factorial output"""
    actual = doenut.designer.full_fact(inputs)
    # TODO:: validate this properly
    assert actual is not None
    assert actual.size == 54


def test_fract_fact():
    # 2^(3-1) resolution III design: 4 runs of 3 factors
    actual = doenut.designer.frac_fact(inputs, 3)
    assert actual.shape == (4, 3)
    assert set(actual["Pressure"]) == {50, 70}


def test_fract_fact_rejects_resolution_two():
    # resolution II aliases main effects with each other, so is not allowed
    with pytest.raises(ValueError):
        doenut.designer.frac_fact(inputs, 2)


def test_fact_designer():
    levels = {
        "Pressure": [550, 850],
        "Temperature": [325, 450],
        "Flow": [12000, 16000],
    }
    factory_design_full_fact = doenut.designer.fact_designer(
        levels, do_midpoints=True, shuffle=False, repeats=1, num_midpoints=1
    )
    assert factory_design_full_fact is not None
    assert factory_design_full_fact.size == 27


two_level = {
    "Pressure": [550, 850],
    "Temperature": [325, 450],
    "Flow": [12000, 16000],
    "Time": [1, 3],
}


@pytest.mark.parametrize(
    "designer",
    [doenut.designer.experiment_designer, doenut.designer.frac_fact_res_designer],
)
def test_frac_fact_designers(designer):
    # used to fail on pandas 2 (DataFrame.append was removed)
    actual = designer(two_level, 4, num_midpoints=3)
    assert actual.shape == (8 + 3, 4)
    assert (actual["Pressure"] == 700).sum() == 3


@pytest.mark.parametrize(
    "designer",
    [doenut.designer.experiment_designer, doenut.designer.frac_fact_res_designer],
)
def test_frac_fact_designers_repeats(designer):
    # repeats used to crash (it appended the midpoints before they existed)
    actual = designer(two_level, 4, repeats=2, num_midpoints=2, shuffle=False)
    assert actual.shape == (2 * 8 + 2, 4)
    counts = actual.iloc[:-2].value_counts()
    assert (counts == 2).all() and len(counts) == 8


def test_frac_fact_designer_no_midpoints_still_shuffles():
    ordered = doenut.designer.experiment_designer(
        two_level, 3, do_midpoints=False, shuffle=False
    )
    assert len(ordered) == 8
    shuffled = [
        doenut.designer.experiment_designer(two_level, 3, do_midpoints=False)
        for _ in range(5)
    ]
    assert any(not s.equals(ordered) for s in shuffled)


def test_fact_designer_repeats():
    actual = doenut.designer.fact_designer(
        inputs, shuffle=False, repeats=2, num_midpoints=2
    )
    assert actual.shape == (2 * 18 + 2, 3)
    assert actual.iloc[-1].tolist() == [60, 320, 0.95]


def test_plot_design_cube():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    factors = {"a": [0, 10], "b": [1, 2], "c": [5, 7]}
    runs = doenut.design.fractional_factorial(
        factors, resolution=3, centre_points=2, randomise=False
    )
    ax = doenut.plot.plot_design_cube(runs, factors, title="test")
    assert ax.get_title() == "test"
    coded = doenut.design.fractional_factorial(
        factors, resolution=3, randomise=False, coded=True
    )
    doenut.plot.plot_design_cube(coded, factors, coded=True)
    with pytest.raises(ValueError):
        doenut.plot.plot_design_cube(runs, {"a": [0, 1], "b": [0, 1]})
    plt.close("all")


def test_plot_design_square_and_ccd_cube():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    two = {"a": [0, 10], "b": [1, 2]}
    runs = doenut.design.central_composite(two, centre_points=3, randomise=False)
    ax = doenut.plot.plot_design_square(runs, two, title="ccd")
    assert ax.get_title() == "ccd"
    # axial runs fall outside the square, so the limits widen
    assert ax.get_xlim()[1] > 1.41
    with pytest.raises(ValueError):
        doenut.plot.plot_design_square(runs, {"a": [0, 1]})
    three = {"a": [0, 10], "b": [1, 2], "c": [5, 7]}
    doenut.plot.plot_design_cube(
        doenut.design.box_behnken(three, centre_points=1, randomise=False),
        three,
        show_unused_corners=False,
    )
    plt.close("all")


def test_plot_alias_matrix():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    pb = doenut.design.plackett_burman(
        {f"x{i}": [0, 1] for i in range(6)}, runs=12, randomise=False, coded=True
    )
    ax = doenut.plot.plot_alias_matrix(doenut.design.alias_matrix(pb), title="pb")
    assert ax.get_title() == "pb"
    plt.close("all")
