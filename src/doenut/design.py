"""
DoENUT.design

DoENUT's own experimental design generators.

Every generator takes a dictionary of factor names to their levels, and
returns a ``pandas.DataFrame`` with one column per factor and one row per
experiment, so it can be passed straight on to the rest of DoENUT.

For two-level designs, each factor is given as ``[low, high]``. If a list
with more than two values is given, its minimum and maximum are used, and
the centre point is halfway between them.

Conventions used throughout:

* Factors are labelled ``A, B, C, ...`` in the order they appear in the
  dictionary. ``I`` is skipped, as it is reserved for the identity in a
  defining relation (so the ninth factor is ``J``).
* The rows are labelled by their *standard order* (``std_order``, counting
  from 1). Replicates and centre points follow the base design in standard
  order. When the design is randomised, the rows are shuffled into *run
  order*, and ``std_order`` still tells you which run is which.
* ``coded=True`` returns the design in coded units (-1, 0, +1) rather
  than the real factor values.

Quick start::

    factors = {"Temperature": [20, 80], "Time": [10, 30], "pH": [4, 8]}
    doenut.design.full_factorial(factors, centre_points=3, seed=42)
    doenut.design.fractional_factorial(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1], "D": [0, 1]},
        resolution=4,
    )
"""
from __future__ import annotations

import itertools
import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import doenut.utils

logger = doenut.utils.initialise_log(__name__, logging.INFO)

#: Letters used to label factors. ``I`` is skipped, as is standard.
FACTOR_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"

Factors = Mapping[Any, Sequence[float]]

# Minimum aberration 2-level fractional factorial designs, as tabulated in
# the NIST/SEMATECH e-Handbook of Statistical Methods, section 5.3.3.4.7
# (also Montgomery, "Design and Analysis of Experiments", table 8.14).
# Keyed by number of factors; each entry is (p, resolution, generators),
# where the generators define the last p factors in terms of the first k-p.
_STANDARD_DESIGNS: Dict[int, List[Tuple[int, int, Tuple[str, ...]]]] = {
    3: [(1, 3, ("AB",))],
    4: [(1, 4, ("ABC",))],
    5: [
        (1, 5, ("ABCD",)),
        (2, 3, ("AB", "AC")),
    ],
    6: [
        (1, 6, ("ABCDE",)),
        (2, 4, ("ABC", "BCD")),
        (3, 3, ("AB", "AC", "BC")),
    ],
    7: [
        (1, 7, ("ABCDEF",)),
        (2, 4, ("ABCD", "ABDE")),
        (3, 4, ("ABC", "BCD", "ACD")),
        (4, 3, ("AB", "AC", "BC", "ABC")),
    ],
    8: [
        (2, 5, ("ABCD", "ABEF")),
        (3, 4, ("ABC", "ABD", "BCDE")),
        (4, 4, ("BCD", "ACD", "ABC", "ABD")),
    ],
    9: [
        (2, 6, ("ACDFG", "BCEFG")),
        (3, 4, ("ABCD", "ACEF", "CDEF")),
        (4, 4, ("BCDE", "ACDE", "ABDE", "ABCE")),
        (5, 3, ("ABC", "BCD", "ACD", "ABD", "ABCD")),
    ],
    10: [
        (3, 5, ("ABCG", "BCDE", "ACDF")),
        (4, 4, ("BCDF", "ACDF", "ABDE", "ABCE")),
        (5, 4, ("ABCD", "ABCE", "ABDE", "ACDE", "BCDE")),
        (6, 3, ("ABC", "BCD", "ACD", "ABD", "ABCD", "AB")),
    ],
    11: [
        (4, 5, ("ABCG", "BCDE", "ACDF", "ABCDEFG")),
        (5, 4, ("CDE", "ABCD", "ABF", "BDEF", "ADEF")),
        (6, 4, ("ABC", "BCD", "CDE", "ACD", "ADE", "BDE")),
        (7, 3, ("ABC", "BCD", "ACD", "ABD", "ABCD", "AB", "AC")),
    ],
}

# How many candidate generator sets to try before giving up on a search.
_SEARCH_BUDGET = 200_000


# ---------------------------------------------------------------------------
# Factor handling
# ---------------------------------------------------------------------------


def factor_letter(index: int) -> str:
    """Return the standard letter for the factor at ``index`` (0 is A).

    Parameters
    ----------
    index : int
        Zero-based position of the factor.

    Returns
    -------
    str
        The factor's letter. ``I`` is skipped.
    """
    if not 0 <= index < len(FACTOR_LETTERS):
        raise ValueError(
            f"Can only label up to {len(FACTOR_LETTERS)} factors with letters"
        )
    return FACTOR_LETTERS[index]


def _check_factors(factors: Factors) -> None:
    if not isinstance(factors, Mapping):
        raise TypeError("factors must be a dictionary of name: [low, high]")
    if len(factors) == 0:
        raise ValueError("At least one factor is needed")
    for name, levels in factors.items():
        try:
            values = list(levels)
        except TypeError as e:
            raise TypeError(
                f"Levels for factor {name!r} must be a list, e.g. [low, high]"
            ) from e
        if len(values) < 2:
            raise ValueError(
                f"Factor {name!r} needs at least two levels, got {values}"
            )


def factor_ranges(factors: Factors) -> Dict[Any, Tuple[float, float]]:
    """Return the (low, high) range of each factor.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to their levels.

    Returns
    -------
    Dict[Any, Tuple[float, float]]
        Factor names mapped to their (min, max).
    """
    _check_factors(factors)
    result = {}
    for name, levels in factors.items():
        low, high = min(levels), max(levels)
        if low == high:
            raise ValueError(f"Factor {name!r} has the same low and high level")
        result[name] = (low, high)
    return result


def coded_to_real(design: pd.DataFrame, factors: Factors) -> pd.DataFrame:
    """Convert a design from coded units (-1 to +1) into real units.

    Parameters
    ----------
    design : pd.DataFrame
        Design in coded units. Columns not named in ``factors`` are left as
        they are.
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to their levels (the min and max are used).

    Returns
    -------
    pd.DataFrame
        A copy of the design in real units.
    """
    result = design.copy()
    for name, (low, high) in factor_ranges(factors).items():
        centre = (low + high) / 2
        half_range = (high - low) / 2
        result[name] = centre + result[name].astype(float) * half_range
    return result


def real_to_coded(design: pd.DataFrame, factors: Factors) -> pd.DataFrame:
    """Convert a design from real units into coded units (-1 to +1).

    Parameters
    ----------
    design : pd.DataFrame
        Design in real units. Columns not named in ``factors`` are left as
        they are.
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to their levels (the min and max are used).

    Returns
    -------
    pd.DataFrame
        A copy of the design in coded units.
    """
    result = design.copy()
    for name, (low, high) in factor_ranges(factors).items():
        centre = (low + high) / 2
        half_range = (high - low) / 2
        result[name] = (result[name].astype(float) - centre) / half_range
    return result


# ---------------------------------------------------------------------------
# Generators and defining relations
# ---------------------------------------------------------------------------
#
# Internally a "word" (a product of factors such as ABD) is held as a bitmask,
# with bit i set if factor i is in the word. Multiplying two words is then a
# XOR, since any factor squared is the identity.


def _word_to_mask(word: str) -> int:
    mask = 0
    for letter in word.upper():
        if letter not in FACTOR_LETTERS:
            raise ValueError(f"{letter!r} in {word!r} is not a factor letter")
        bit = 1 << FACTOR_LETTERS.index(letter)
        if mask & bit:
            raise ValueError(f"Factor {letter} appears twice in {word!r}")
        mask |= bit
    return mask


def _mask_to_word(mask: int) -> str:
    return "".join(
        letter for i, letter in enumerate(FACTOR_LETTERS) if mask >> i & 1
    )


def _parse_generators(
    generators: Sequence[str], n_factors: int
) -> List[int]:
    """Turn generator strings into bitmasks over the base factors.

    Accepts either ``"D=ABC"`` or just ``"ABC"``; the generated factors
    are always the last ``len(generators)`` factors, in order.
    """
    p = len(generators)
    n_base = n_factors - p
    if n_base < 1:
        raise ValueError("Need at least one base factor")
    masks = []
    for i, generator in enumerate(generators):
        target = factor_letter(n_base + i)
        text = generator.replace(" ", "").upper()
        if "=" in text:
            left, right = text.split("=", 1)
            if left != target:
                raise ValueError(
                    f"Generator {generator!r} should define factor {target}: "
                    f"the generated factors are the last {p}, in order"
                )
            text = right
        mask = _word_to_mask(text)
        if mask == 0:
            raise ValueError(f"Generator {generator!r} is empty")
        if mask >> n_base:
            raise ValueError(
                f"Generator {generator!r} may only use the base factors "
                f"{_mask_to_word((1 << n_base) - 1)}"
            )
        masks.append(mask)
    return masks


def defining_relation(generators: Sequence[str], n_factors: int) -> List[str]:
    """List every word in the defining relation of a fractional factorial.

    Parameters
    ----------
    generators : Sequence[str]
        The design generators, e.g. ``["D=ABC"]`` or ``["ABC"]``.
    n_factors : int
        Total number of factors, including the generated ones.

    Returns
    -------
    List[str]
        The words of the defining relation (excluding ``I``), shortest first.
        For example ``["ABCD"]`` for a 2^(4-1) design with D=ABC.
    """
    masks = _parse_generators(generators, n_factors)
    words = _defining_words(masks, n_factors - len(masks))
    return [_mask_to_word(w) for w in sorted(words, key=lambda w: (bin(w).count("1"), w))]


def _defining_words(masks: Sequence[int], n_base: int) -> List[int]:
    """All words in the defining relation, as bitmasks."""
    # Each generator gives a word: its base factors times the generated one.
    basic = [mask | (1 << (n_base + i)) for i, mask in enumerate(masks)]
    words = []
    for r in range(1, len(basic) + 1):
        for subset in itertools.combinations(basic, r):
            word = 0
            for w in subset:
                word ^= w
            words.append(word)
    return words


def design_resolution(generators: Sequence[str], n_factors: int) -> Optional[int]:
    """Work out the resolution of a fractional factorial design.

    The resolution is the length of the shortest word in the defining
    relation.

    Parameters
    ----------
    generators : Sequence[str]
        The design generators, e.g. ``["D=ABC"]``.
    n_factors : int
        Total number of factors, including the generated ones.

    Returns
    -------
    int or None
        The resolution, or None for a full factorial (no generators).
    """
    if not generators:
        return None
    return min(len(w) for w in defining_relation(generators, n_factors))


def _min_word_length(masks: Sequence[int], n_base: int) -> int:
    return min(bin(w).count("1") for w in _defining_words(masks, n_base))


def _search_generators(n_factors: int, p: int, resolution: int) -> Optional[List[int]]:
    """Look for p generators giving at least the requested resolution.

    A depth-first search over words of the base factors, longest words
    first. This does not guarantee minimum aberration, only resolution.
    """
    n_base = n_factors - p
    # A generator word must have at least resolution - 1 base factors, so
    # that its word in the defining relation is long enough.
    min_size = max(resolution - 1, 2)
    candidates = [
        sum(1 << i for i in combo)
        for size in range(n_base, min_size - 1, -1)
        for combo in itertools.combinations(range(n_base), size)
    ]
    budget = [_SEARCH_BUDGET]

    def extend(chosen: List[int], start: int) -> Optional[List[int]]:
        if len(chosen) == p:
            return chosen
        for idx in range(start, len(candidates)):
            budget[0] -= 1
            if budget[0] < 0:
                return None
            trial = chosen + [candidates[idx]]
            if _min_word_length(trial, n_base) >= resolution:
                found = extend(trial, idx + 1)
                if found is not None:
                    return found
        return None

    return extend([], 0)


def fractional_factorial_generators(n_factors: int, resolution: int) -> List[str]:
    """Choose generators for the smallest design of a given resolution.

    Standard minimum aberration designs are used for up to 11 factors.
    Beyond that, a search finds a design with at least the requested
    resolution.

    Parameters
    ----------
    n_factors : int
        Number of factors.
    resolution : int
        The minimum resolution wanted: 3 (III), 4 (IV), 5 (V) and so on.

    Returns
    -------
    List[str]
        Generators in the form ``"D=ABC"``. An empty list means no fraction
        reaches that resolution, so the full factorial is needed.
    """
    if resolution < 3:
        raise ValueError(
            "Resolution must be at least 3 (III); below that, main effects "
            "are aliased with each other"
        )
    if n_factors < 1:
        raise ValueError("Need at least one factor")

    def label(gens: Sequence[str], n_base: int) -> List[str]:
        return [f"{factor_letter(n_base + i)}={g}" for i, g in enumerate(gens)]

    if n_factors in _STANDARD_DESIGNS:
        for p, res, gens in sorted(_STANDARD_DESIGNS[n_factors], reverse=True):
            if res >= resolution:
                return label(gens, n_factors - p)
        return []
    if n_factors < 3:
        return []

    # Largest fraction first (fewest runs).
    for p in range(n_factors - 1, 0, -1):
        n_base = n_factors - p
        # A resolution III design needs at least k+1 runs.
        if 2**n_base < n_factors + 1:
            continue
        masks = _search_generators(n_factors, p, resolution)
        if masks is not None:
            return label([_mask_to_word(m) for m in masks], n_base)
    return []


# ---------------------------------------------------------------------------
# Design builders
# ---------------------------------------------------------------------------


def _two_level_matrix(n_factors: int) -> np.ndarray:
    """Coded 2^k full factorial in standard (Yates) order: A changes fastest."""
    runs = 2**n_factors
    rows = np.arange(runs)[:, None]
    bits = (rows >> np.arange(n_factors)[None, :]) & 1
    return (bits * 2 - 1).astype(float)


def _finish_design(
    coded: np.ndarray,
    factors: Factors,
    centre_points: int,
    replicates: int,
    randomise: bool,
    seed: Optional[int],
    coded_units: bool,
) -> pd.DataFrame:
    """Add replicates and centre points, randomise, and convert units."""
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    if centre_points < 0:
        raise ValueError("centre_points cannot be negative")
    names = list(factors.keys())
    matrix = np.tile(coded, (replicates, 1))
    if centre_points:
        matrix = np.vstack([matrix, np.zeros((centre_points, len(names)))])
    design = pd.DataFrame(matrix, columns=names)
    design.index = pd.RangeIndex(1, len(design) + 1, name="std_order")
    if randomise:
        rng = np.random.default_rng(seed)
        design = design.iloc[rng.permutation(len(design))]
    if not coded_units:
        design = coded_to_real(design, factors)
    return design


def full_factorial(
    factors: Factors,
    centre_points: int = 0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a two-level full factorial design (2^k runs).

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``.
    centre_points : int, optional
        How many centre points to add, by default 0.
    replicates : int, optional
        How many times to run the whole factorial part, by default 1.
        Centre points are not replicated: set ``centre_points`` to the total
        number you want.
    randomise : bool, optional
        Whether to shuffle the runs into a random run order, by default True.
    seed : int, optional
        Seed for the random run order, so it can be reproduced.
    coded : bool, optional
        Return coded units (-1, 0, +1) rather than real values, by default
        False.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order.
    """
    _check_factors(factors)
    coded_matrix = _two_level_matrix(len(factors))
    return _finish_design(
        coded_matrix, factors, centre_points, replicates, randomise, seed, coded
    )


def fractional_factorial(
    factors: Factors,
    resolution: Optional[int] = None,
    generators: Optional[Sequence[str]] = None,
    centre_points: int = 0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a two-level fractional factorial design (2^(k-p) runs).

    Give either ``resolution``, to get the smallest standard design with at
    least that resolution, or ``generators``, to say exactly how the extra
    factors are made.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``. They are labelled A, B, C...
        in order; the generated factors are the last ones.
    resolution : int, optional
        Minimum resolution: 3 (III), 4 (IV), 5 (V)... If no fraction
        reaches it, the full factorial is returned.
    generators : Sequence[str], optional
        Generators such as ``["D=AB", "E=AC"]`` (or just ``["AB", "AC"]``),
        defining the last factors in terms of the first ones.
    centre_points : int, optional
        How many centre points to add, by default 0.
    replicates : int, optional
        How many times to run the factorial part, by default 1.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default True.
    seed : int, optional
        Seed for the random run order.
    coded : bool, optional
        Return coded units (-1, 0, +1) rather than real values.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order.
    """
    _check_factors(factors)
    n_factors = len(factors)
    if (resolution is None) == (generators is None):
        raise ValueError("Give exactly one of resolution or generators")
    if generators is None:
        generators = fractional_factorial_generators(n_factors, resolution)
        if not generators:
            logger.info(
                f"No fraction of a {n_factors}-factor design reaches "
                f"resolution {resolution}; using the full factorial"
            )
        else:
            logger.info(
                f"Using generators {', '.join(generators)} "
                f"(resolution {design_resolution(generators, n_factors)})"
            )
    masks = _parse_generators(generators, n_factors) if generators else []
    n_base = n_factors - len(masks)
    base = _two_level_matrix(n_base)
    columns = [base]
    for mask in masks:
        product = np.ones(len(base))
        for i in range(n_base):
            if mask >> i & 1:
                product = product * base[:, i]
        columns.append(product[:, None])
    coded_matrix = np.hstack(columns)
    return _finish_design(
        coded_matrix, factors, centre_points, replicates, randomise, seed, coded
    )


def general_full_factorial(
    factors: Mapping[Any, Iterable[Any]],
    replicates: int = 1,
    randomise: bool = False,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Build a full factorial over any number of levels per factor.

    Every combination of every level is run. Levels are used exactly as
    given, so they can be numbers or labels.

    Parameters
    ----------
    factors : Mapping[Any, Iterable[Any]]
        Factor names mapped to all the levels to use.
    replicates : int, optional
        How many times to run the whole design, by default 1.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default False.
    seed : int, optional
        Seed for the random run order.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order. The first factor
        changes slowest.
    """
    _check_factors(factors)
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    names = list(factors.keys())
    rows = list(itertools.product(*(list(v) for v in factors.values()))) * replicates
    design = pd.DataFrame(rows, columns=names)
    design.index = pd.RangeIndex(1, len(design) + 1, name="std_order")
    if randomise:
        rng = np.random.default_rng(seed)
        design = design.iloc[rng.permutation(len(design))]
    return design
