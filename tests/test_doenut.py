import pandas as pd
import doenut
import doenut.models
import pytest
import os

from doenut.data import ModifiableDataSet

# since pytest runs from an arbitrary location, fix that.
os.chdir(os.path.dirname(__file__))
df = pd.read_csv("solar_cells_1.csv")
inputs = pd.DataFrame(
    {
        "Donor %": [float(x) for x in df.iloc[1:-1, 1]],
        "Conc.": [float(x) for x in df.iloc[1:-1, 2]],
        "Spin": [float(x) for x in df.iloc[1:-1, 3]],
        "Add.": [float(x) for x in df.iloc[1:-1, 4]],
    }
)

responses = pd.DataFrame({"PCE": [float(x) for x in df["PCE"][1:-1]]})


df2 = pd.read_csv("solar_cells_2.csv")

inputs_2 = pd.DataFrame(
    {
        "Donor %": [float(x) for x in df2.iloc[1:-1, 1]],
        "Conc.": [float(x) for x in df2.iloc[1:-1, 2]],
        "Spin": [float(x) for x in df2.iloc[1:-1, 3]],
    }
)

responses_2 = pd.DataFrame({"PCE": [float(x) for x in df2["PCE"][1:-1]]})

new_inputs = pd.concat(
    [inputs[["Donor %", "Conc.", "Spin"]], inputs_2], axis=0, ignore_index=True
)
new_responses = pd.concat([responses, responses_2], axis=0, ignore_index=True)


def _get_column_names_by_number(inputs, numbers):
    return [inputs.columns[x] for x in numbers]


def pytest_namespace():
    """
    Helper function to store calculated values that are passed from one test
    to another for consecutive steps.
    """
    return {
        "sat_inputs_orig": None,
        "sat_inputs_orig_source_list": None,
        "sat_inputs_2": None,
        "sat_inputs_2_source_list": None,
        "scaled_model": None,
        "scaled_model_2": None,
    }


def test_averaged_model():
    data = ModifiableDataSet(inputs, responses)
    model = doenut.models.AveragedModel(data)
    assert round(model.r2, 3) == 0.604
    assert round(model.q2, 3) == 0.170


def test_averaged_model_set():
    modelset = doenut.models.AveragedModelSet.multiple_response_columns(
        inputs, responses
    )
    model = modelset.models[0]
    assert round(model.r2, 3) == 0.604
    assert round(model.q2, 3) == 0.170


def test_add_higher_order_terms():
    sat_inputs_orig, sat_source_list = doenut.add_higher_order_terms(
        inputs, add_squares=True, add_interactions=True, column_list=[]
    )
    assert sat_inputs_orig.size == 210
    assert len(sat_source_list) == 14
    pytest.sat_inputs_orig = sat_inputs_orig
    pytest.sat_inputs_orig_source_list = sat_source_list


def test_hand_tune_fully_quad():
    input_selector = _get_column_names_by_number(
        pytest.sat_inputs_orig, range(8)
    )
    data = (
        ModifiableDataSet(pytest.sat_inputs_orig, responses)
        .filter(input_selector)
        .scale()
    )
    model = doenut.models.AveragedModel(
        data, scale_run_data=True, drop_duplicates="no"
    )
    assert round(model.r2, 3) == 0.815
    assert round(model.q2, 3) == -0.176


def test_hand_tune_parsnip():
    input_selector = _get_column_names_by_number(
        pytest.sat_inputs_orig, [0, 1, 2, 4, 5, 6]
    )
    data = ModifiableDataSet(pytest.sat_inputs_orig, responses).filter(
        input_selector
    )
    model = doenut.models.AveragedModel(
        data, scale_run_data=True, drop_duplicates="no"
    )
    assert round(model.r2, 3) == 0.813
    assert round(model.q2, 3) == 0.332


def test_saturated_models():
    sat_inputs_2, sat_source_list = doenut.add_higher_order_terms(
        new_inputs, add_squares=True, add_interactions=True, column_list=[]
    )
    assert sat_inputs_2.size == 243
    assert len(sat_source_list) == 9
    pytest.sat_inputs_2 = sat_inputs_2
    pytest.sat_inputs_2_source_list = sat_source_list


def test_saturated_9_terms_2():
    input_selector = _get_column_names_by_number(pytest.sat_inputs_2, range(9))
    data = ModifiableDataSet(pytest.sat_inputs_2, new_responses).filter(
        input_selector
    )
    model = doenut.models.AveragedModel(data, drop_duplicates="no")
    assert round(model.r2, 3) == 0.895
    assert round(model.q2, 3) == -0.203


def test_saturated_parsnip_terms_2():
    input_selector = _get_column_names_by_number(
        pytest.sat_inputs_2, [0, 1, 2, 3, 4, 5]
    )
    data = ModifiableDataSet(pytest.sat_inputs_2, new_responses).filter(
        input_selector
    )
    model = doenut.models.AveragedModel(data, drop_duplicates="no")
    assert round(model.r2, 3) == 0.871
    assert round(model.q2, 3) == 0.716

    pytest.scaled_model_2 = model


def test_tune():
    input_selector = _get_column_names_by_number(
        pytest.sat_inputs_2, [0, 1, 2, 3, 4, 5]
    )
    data = ModifiableDataSet(pytest.sat_inputs_2, new_responses).filter(
        input_selector
    )
    scaled_model, unscaled_model = doenut.models.AveragedModel.tune_model(
        data, drop_duplicates="no"
    )
    assert round(scaled_model.r2, 3) == 0.871
    assert round(scaled_model.q2, 3) == 0.716
    # use round on these as the scaling will introduce floating point variance at deep SF.
    assert round(scaled_model.r2, 5) == round(unscaled_model.r2, 5)
    assert round(scaled_model.q2, 5) == round(unscaled_model.q2, 5)
    assert (
        scaled_model.averaged_coeffs != unscaled_model.averaged_coeffs
    ).any()


def test_run_model():
    runs = pd.DataFrame(
        {
            "A": {"Donor %": 20, "Conc.": 12, "Spin": 500},
            "B": {"Donor %": 40, "Conc.": 16, "Spin": 1500},
            "C": {"Donor %": 35, "Conc.": 22, "Spin": 1500},
            "D": {"Donor %": 45, "Conc.": 18, "Spin": 2500},
            "E": {"Donor %": 20, "Conc.": 17, "Spin": 2500},
        }
    ).T
    sat_inputs, sat_sources = doenut.add_higher_order_terms(
        runs,
        add_squares=True,
        add_interactions=True,
        column_list=[],
    )
    expected_results = [2.10, 6.11, 7.61, 4.65, 3.97]
    input_selector = [0, 1, 2, 3, 4, 5]
    term_list = _get_column_names_by_number(sat_inputs, input_selector)
    filtered_inputs = sat_inputs[term_list]
    results2 = pytest.scaled_model_2.get_predictions_for(
        filtered_inputs
    ).reshape(
        -1,
    )
    actual_results_2 = [round(x, 2) for x in results2]

    assert expected_results == actual_results_2


def test_autotune():
    (
        output_indices,
        new_model,
    ) = doenut.autotune_model(
        pytest.sat_inputs_2,
        new_responses,
        pytest.sat_inputs_2_source_list,
    )

    assert round(new_model.r2, 3) == 0.886
    assert round(new_model.q2, 3) == 0.486


def test_encode_categoricals_and_combined_model():
    import itertools
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    runs = doenut.design.full_factorial(
        {"T": [-1, 1], "t": [-1, 1], "Solvent": ["water", "ethanol"]},
        centre_points=2,
        randomise=False,
    )
    y = (
        3 + 2 * runs["T"] - runs["t"]
        + np.where(runs["Solvent"] == "water", 1.5, -1.5) * (1 + 0.5 * runs["T"])
        + rng.normal(0, 0.1, len(runs))
    )
    encoded, groups = doenut.encode_categoricals(runs.reset_index(drop=True))
    assert groups == {"Solvent": ["Solvent[water]"]}
    assert set(encoded["Solvent[water]"]) == {-1.0, 1.0}
    terms, sources = doenut.add_higher_order_terms(
        encoded, add_squares=False, categorical_groups=groups
    )
    assert "Solvent[water]**2" not in terms.columns
    assert "T*Solvent[water]" in terms.columns
    # the three-way term completes the set of solvent interactions
    terms["T*t*Solvent[water]"] = terms["T*t"] * terms["Solvent[water]"]
    combined = LinearRegression().fit(terms, y.to_numpy())
    # a model with every solvent interaction is the same as separate fits
    for solvent in ("water", "ethanol"):
        mask = (runs["Solvent"] == solvent).to_numpy()
        sub = runs.loc[mask, ["T", "t"]]
        sub_terms = sub.assign(**{"T*t": sub["T"] * sub["t"]})
        separate = LinearRegression().fit(sub_terms, y.to_numpy()[mask])
        np.testing.assert_allclose(
            combined.predict(terms[mask]), separate.predict(sub_terms), atol=1e-9
        )
    # Solvent x T interaction recovered
    coef = dict(zip(terms.columns, combined.coef_))
    assert abs(coef["T*Solvent[water]"] - 0.75) < 0.1


def test_encode_categoricals_three_levels():
    import pandas as pd

    df = pd.DataFrame({"T": [1, -1, 1], "S": ["a", "b", "c"]})
    effects, groups = doenut.encode_categoricals(df)
    assert list(effects.columns) == ["T", "S[a]", "S[b]"]
    assert effects.loc[2, ["S[a]", "S[b]"]].tolist() == [-1, -1]
    dummy, _ = doenut.encode_categoricals(df, coding="dummy")
    assert list(dummy.columns) == ["T", "S[b]", "S[c]"]
    ref, _ = doenut.encode_categoricals(df, coding="dummy", reference={"S": "b"})
    assert list(ref.columns) == ["T", "S[a]", "S[c]"]
    terms, _ = doenut.add_higher_order_terms(effects, categorical_groups=groups)
    assert "S[a]*S[b]" not in terms.columns
    assert "T*S[a]" in terms.columns and "T**2" in terms.columns
    import pytest

    with pytest.raises(ValueError):
        doenut.encode_categoricals(df, coding="onehot")
    with pytest.raises(ValueError):
        doenut.encode_categoricals(df, reference={"S": "z"})
    with pytest.raises(ValueError):
        doenut.encode_categoricals(df.iloc[:1])


def test_scheffe_terms_and_fit():
    import numpy as np
    from sklearn.linear_model import LinearRegression

    runs = doenut.design.simplex_lattice(["A", "B", "C"], 2, randomise=False)
    terms = doenut.scheffe_terms(runs)
    assert list(terms.columns) == ["A", "B", "C", "A*B", "A*C", "B*C"]
    # pure blends give the linear coefficients; synergy shows in A*B
    y = 10 * runs.A + 20 * runs.B + 30 * runs.C + 8 * runs.A * runs.B
    model = LinearRegression(fit_intercept=False).fit(terms, y)
    np.testing.assert_allclose(model.coef_, [10, 20, 30, 8, 0, 0], atol=1e-9)
    cubic = doenut.scheffe_terms(runs.assign(other=1), ["A", "B", "C"], "cubic")
    assert "other" not in cubic.columns
    assert {"A*B*C", "A*B*(A-B)"} <= set(cubic.columns)
    sc = doenut.scheffe_terms(runs, order="special cubic")
    assert list(sc.columns)[-1] == "A*B*C"
    import pytest

    with pytest.raises(ValueError):
        doenut.scheffe_terms(runs, order="quartic")
    with pytest.raises(ValueError):
        doenut.scheffe_terms(runs, ["A", "Z"])
