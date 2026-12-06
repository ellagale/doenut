############################################################################################################
#
#              DoENUT Designer
#
############################################################################################################
"""
DoENUT.designer

The original DoENUT design functions. These are kept so existing code keeps
working, and are now built on :mod:`doenut.design`, which has the full set
of options (coded units, seeds, chosen generators). New code should use
:mod:`doenut.design` directly.
"""
from typing import Dict, Any, Iterable, List, Optional

import numpy as np
import pandas as pd
import doenut.design
import doenut.utils
import logging


logger = doenut.utils.initialise_log(__name__, logging.DEBUG)


def _check_is_input_dict(data: Dict[Any, Iterable]) -> None:
    """ Validate an input dictionary's type.
    Most of these functions require a dictionary of lists as their input data
    This is a helper function that will throw an appropriate assert if needed.

    Parameters
    ----------
    data : Dict[Any, Iterable]
        The data dictionary to validate

    Raises
    ------
    TypeError
        If the data is of the wrong type, or if any of the values in the
        dictionary are not iterable

    """
    if not isinstance(data, dict):
        raise TypeError("Input data must be a dictionary")
    for key, value in data.items():
        try:
            _ = iter(value)
        except TypeError as e:
            print(f"Parameter {key} is not iterable")
            raise e


def get_ranges(data: Dict[Any, Iterable[float]]) -> Dict[Any, List[float]]:
    """ Find the ranges of data in an input dictionary

    Go through a dictionary of value lists, and return the same, but with
    only the min / max value from each in each.

    Parameters
    ----------
    data: Dict[Any, Iterable[float]]
        The input dictionary to parse

    Returns
    -------
    Dict[Any, List[float]]
        A dictionary of the same keys, but each value has now been replaced
        with a list of min and max of that value list

    """
    # first check we are being passed something sane
    _check_is_input_dict(data)

    result = {}
    for key, value in data.items():
        result[key] = [min(value), max(value)]
        logger.debug(f"Result range for {key}: {result[key]}")
    return result


def full_fact(data: Dict[Any, List[float]]) -> pd.DataFrame:
    """Generate a full factorial model from the supplied parameters

    Every combination of every level is included. See
    :func:`doenut.design.general_full_factorial`.

    Parameters
    ----------
    data : Dict[Any, List[float]]
        dict of lists of allowed values for each parameter

    Returns
    -------
    pd.DataFrame
        A dataframe of all the generated experiments

    """
    _check_is_input_dict(data)
    return doenut.design.general_full_factorial(data).reset_index(drop=True)


def frac_fact(
    data: Dict[Any, List[float]], resolution: Optional[int] = None
) -> pd.DataFrame:
    """build a 2-level fractional factorial design

    See :func:`doenut.design.fractional_factorial`.

    Parameters
    ----------
    data : Dict[Any, List[float]]
        dictionary to design from. Only the min and max of each are used.
    resolution : int, optional
        The minimum resolution of the design (3 or more). Default is
        param_count/2 + 1, and at least 3.

    Returns
    -------
    pd.DataFrame
        A dataframe of all the experiments, in standard order.
    """
    _check_is_input_dict(data)
    if resolution is None:
        resolution = max(3, int(len(data.keys()) / 2) + 1)
    if resolution < 3:
        raise ValueError(
            "Resolution must be at least 3; below that, main effects are "
            "aliased with each other"
        )
    return doenut.design.fractional_factorial(
        data, resolution=resolution, randomise=False
    ).reset_index(drop=True)


def _two_level_designer(
    levels, res, do_midpoints, shuffle, repeats, num_midpoints
) -> pd.DataFrame:
    _check_is_input_dict(levels)
    return doenut.design.fractional_factorial(
        levels,
        resolution=res,
        centre_points=num_midpoints if do_midpoints else 0,
        replicates=repeats,
        randomise=shuffle,
    ).reset_index(drop=True)


def experiment_designer(
    levels, res, do_midpoints=True, shuffle=True, repeats=1, num_midpoints=3
):
    """Build a 2-level fractional factorial design with centre points.

    See :func:`doenut.design.fractional_factorial` for more options.

    Parameters
    ----------
    levels : Dict[Any, List[float]]
        dictionary of factor name and levels. Only the min and max are used.
    res : int
        the minimum resolution of the fractional factorial (3 or more)
    do_midpoints : bool
        whether to add in the mid points (Default value = True)
    shuffle : bool
        whether to shuffle into a random run order (Default value = True)
    repeats : int
        how many times to run the NON-MIDPOINT experiments (Default value = 1)
    num_midpoints : int
        how many midpoints to do (Default value = 3)

    Returns
    -------
    pd.DataFrame
        The design, one experiment per row.
    """
    return _two_level_designer(
        levels, res, do_midpoints, shuffle, repeats, num_midpoints
    )


def frac_fact_res_designer(
    levels, res, do_midpoints=True, shuffle=True, repeats=1, num_midpoints=3
):
    """Build a 2-level fractional factorial design with centre points.

    The same as :func:`experiment_designer`.
    """
    return _two_level_designer(
        levels, res, do_midpoints, shuffle, repeats, num_midpoints
    )


def fact_designer(
    levels, do_midpoints=True, shuffle=True, repeats=1, num_midpoints=3
):
    """Build a full factorial over all the given levels, with centre points.

    Parameters
    ----------
    levels : Dict[Any, List[float]]
        dictionary of factor name and all the levels to use
    do_midpoints : bool
        whether to add in the mid points (Default value = True). The mid
        point is the median of the levels.
    shuffle : bool
        whether to shuffle into a random run order (Default value = True)
    repeats : int
        how many times to run the NON-MIDPOINT experiments (Default value = 1)
    num_midpoints : int
        how many midpoints to do (Default value = 3)

    Returns
    -------
    pd.DataFrame
        The design, one experiment per row.
    """
    _check_is_input_dict(levels)
    design = doenut.design.general_full_factorial(levels, replicates=repeats)
    if do_midpoints and num_midpoints > 0:
        midpoints = pd.DataFrame(
            {
                factor: [np.median(list(values))] * num_midpoints
                for factor, values in levels.items()
            }
        )
        design = pd.concat([design, midpoints], ignore_index=True)
    if shuffle:
        design = design.sample(frac=1)
    return design.reset_index(drop=True)
