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
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

import doenut.utils

logger = doenut.utils.initialise_log(__name__, logging.INFO)

#: Letters used to label factors. ``I`` is skipped, as is standard.
FACTOR_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"

Factors = Mapping[Any, Sequence[Any]]


class Categorical(tuple):
    """The levels of a categorical (qualitative) factor.

    Use it in a factors dictionary for a factor whose levels are names, not
    numbers, such as a solvent or a supplier::

        factors = {
            "Temperature": [20, 80],
            "Solvent": Categorical(["water", "ethanol"]),
        }

    A list of strings is also treated as categorical, so
    ``"Solvent": ["water", "ethanol"]`` works too. ``Categorical`` is needed
    for levels that are numbers but have no order, such as batch 1, 2, 3.
    """

    def __new__(cls, levels: Iterable[Any]):
        return super().__new__(cls, levels)

    def __repr__(self) -> str:
        return f"Categorical({list(self)!r})"


def is_categorical(levels: Iterable[Any]) -> bool:
    """Whether a factor's levels are categorical (names rather than numbers)."""
    if isinstance(levels, Categorical):
        return True
    return any(isinstance(v, str) for v in levels)


def _categorical_factors(factors: Factors) -> Dict[Any, List[Any]]:
    """The categorical factors, mapped to their distinct levels in order."""
    result = {}
    for name, levels in factors.items():
        if is_categorical(levels):
            result[name] = list(dict.fromkeys(levels))
    return result


def _require_two_level_categoricals(factors: Factors, what: str) -> None:
    for name, levels in _categorical_factors(factors).items():
        if len(levels) != 2:
            raise ValueError(
                f"{what} can only use categorical factors with two levels, "
                f"but {name!r} has {len(levels)}. Use full_factorial, or build "
                "the design without it and use cross() to repeat it for each "
                "level."
            )


def _forbid_categoricals(factors: Factors, what: str) -> None:
    if _categorical_factors(factors):
        raise ValueError(
            f"{what} needs every factor to be numeric. Build the design for "
            "the numeric factors and use cross() to repeat it for each level "
            "of the categorical factors."
        )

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
_SEARCH_BUDGET = 20_000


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
        if is_categorical(values) and len(set(values)) < len(values):
            raise ValueError(f"Categorical factor {name!r} repeats a level")


def factor_ranges(factors: Factors) -> Dict[Any, Tuple[float, float]]:
    """Return the (low, high) range of each factor.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to their levels.

    Returns
    -------
    Dict[Any, Tuple[float, float]]
        Numeric factor names mapped to their (min, max). Categorical factors
        are left out.
    """
    _check_factors(factors)
    result = {}
    for name, levels in factors.items():
        if is_categorical(levels):
            continue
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
        Design in coded units. Columns not named in ``factors``, and
        categorical factors, are left as they are.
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
        Design in real units. Columns not named in ``factors``, and
        categorical factors, are left as they are.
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
    """Turn generator strings into bitmasks over the base factors."""
    return [mask for mask, _ in _parse_signed_generators(generators, n_factors)]


def _parse_signed_generators(
    generators: Sequence[str], n_factors: int
) -> List[Tuple[int, int]]:
    """Turn generator strings into (bitmask, sign) pairs.

    Accepts ``"D=ABC"``, ``"D=-ABC"``, ``"ABC"`` or ``"-ABC"``; the generated
    factors are always the last ``len(generators)`` factors, in order. A
    minus sign picks the other fraction: the runs where the generated factor
    is the negative of the product.
    """
    p = len(generators)
    n_base = n_factors - p
    if n_base < 1:
        raise ValueError("Need at least one base factor")
    result = []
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
        sign = 1
        if text and text[0] in "+-":
            sign = -1 if text[0] == "-" else 1
            text = text[1:]
        mask = _word_to_mask(text)
        if mask == 0:
            raise ValueError(f"Generator {generator!r} is empty")
        if mask >> n_base:
            raise ValueError(
                f"Generator {generator!r} may only use the base factors "
                f"{_mask_to_word((1 << n_base) - 1)}"
            )
        result.append((mask, sign))
    return result


def defining_relation(generators: Sequence[str], n_factors: int) -> List[str]:
    """List every word in the defining relation of a fractional factorial.

    Parameters
    ----------
    generators : Sequence[str]
        The design generators, e.g. ``["D=ABC"]``, ``["ABC"]`` or
        ``["D=-ABC"]``.
    n_factors : int
        Total number of factors, including the generated ones.

    Returns
    -------
    List[str]
        The words of the defining relation (excluding ``I``), shortest first.
        For example ``["ABCD"]`` for a 2^(4-1) design with D=ABC, or
        ``["-ABCD"]`` for D=-ABC.
    """
    signed = _parse_signed_generators(generators, n_factors)
    n_base = n_factors - len(signed)
    basic = [
        (mask | (1 << (n_base + i)), sign)
        for i, (mask, sign) in enumerate(signed)
    ]
    words = []
    for r in range(1, len(basic) + 1):
        for subset in itertools.combinations(basic, r):
            word, sign = 0, 1
            for w, s in subset:
                word ^= w
                sign *= s
            words.append((word, sign))
    words.sort(key=lambda ws: (bin(ws[0]).count("1"), ws[0]))
    return [("-" if sign < 0 else "") + _mask_to_word(w) for w, sign in words]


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
    return min(len(w.lstrip("-")) for w in defining_relation(generators, n_factors))


def _min_word_length(masks: Sequence[int], n_base: int) -> int:
    return min(bin(w).count("1") for w in _defining_words(masks, n_base))


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits in each element of an integer array."""
    x = x.astype(np.uint64)
    count = np.zeros(x.shape, dtype=np.int64)
    while x.any():
        count += (x & np.uint64(1)).astype(np.int64)
        x = x >> np.uint64(1)
    return count


def _search_generators(n_factors: int, p: int, resolution: int) -> Optional[List[int]]:
    """Find p generators giving at least the requested resolution.

    Resolution III and IV have direct constructions: any distinct words of
    two or more base factors give resolution III, and any distinct words of
    an odd number (three or more) of base factors give resolution IV. Higher
    resolutions use a depth-first search over words of the base factors,
    longest first, keeping the defining relation as it grows. None of this
    guarantees minimum aberration, only the resolution.
    """
    n_base = n_factors - p
    # A generator word must have at least resolution - 1 base factors, so
    # that its word in the defining relation is long enough.
    min_size = max(resolution - 1, 2)
    candidates = [
        sum(1 << i for i in combo)
        for size in range(n_base, min_size - 1, -1)
        if resolution != 4 or size % 2 == 1
        for combo in itertools.combinations(range(n_base), size)
    ]
    if resolution <= 4:
        return candidates[:p] if len(candidates) >= p else None
    budget = [_SEARCH_BUDGET]

    def extend(chosen: List[int], words: np.ndarray, start: int) -> Optional[List[int]]:
        if len(chosen) == p:
            return chosen
        new_bit = 1 << (n_base + len(chosen))
        for idx in range(start, len(candidates)):
            budget[0] -= 1
            if budget[0] < 0:
                return None
            word = candidates[idx] | new_bit
            new_words = np.concatenate([[word], words ^ word]).astype(np.int64)
            if _popcount(new_words).min() >= resolution:
                found = extend(
                    chosen + [candidates[idx]],
                    np.concatenate([words, new_words]),
                    idx + 1,
                )
                if found is not None:
                    return found
        return None

    return extend([], np.zeros(0, dtype=np.int64), 0)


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
    categorical_as_signs: bool = True,
    blocks: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Add replicates, centre points and blocks, randomise, and convert units.

    ``coded`` has one column per factor. Numeric factors are in coded units.
    Categorical factors hold -1/+1 when ``categorical_as_signs`` (two-level
    designs), otherwise the index of their level. ``blocks``, if given,
    holds a block index (from 0) for each row of ``coded``.
    """
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    if centre_points < 0:
        raise ValueError("centre_points cannot be negative")
    names = list(factors.keys())
    categorical = _categorical_factors(factors)
    cat_cols = [names.index(n) for n in categorical]
    matrix = np.array(coded, dtype=float)
    if categorical_as_signs and cat_cols:
        matrix[:, cat_cols] = (matrix[:, cat_cols] + 1) / 2

    n_blocks = 1 if blocks is None else int(blocks.max()) + 1
    block_ids = np.zeros(len(matrix), dtype=int) if blocks is None else blocks
    parts, part_blocks = [], []
    for r in range(replicates):
        parts.append(matrix)
        part_blocks.append(block_ids + r * n_blocks)
    # centre points: numeric factors at 0, for every combination of the
    # categorical levels, in every block
    if centre_points:
        combos = list(
            itertools.product(*(range(len(v)) for v in categorical.values()))
        )
        for r in range(replicates if blocks is not None else 1):
            for b in range(n_blocks):
                for combo in combos:
                    row = np.zeros(len(names))
                    row[cat_cols] = combo
                    parts.append(np.tile(row, (centre_points, 1)))
                    part_blocks.append(np.full(centre_points, b + r * n_blocks))
    matrix = np.vstack(parts)
    block_col = np.concatenate(part_blocks)
    if blocks is not None:
        # keep each block together, in order
        order = np.argsort(block_col, kind="stable")
        matrix, block_col = matrix[order], block_col[order]
    design = pd.DataFrame(matrix, columns=names)
    design.index = pd.RangeIndex(1, len(design) + 1, name="std_order")
    if blocks is not None:
        design["Block"] = block_col + 1
    if randomise:
        rng = np.random.default_rng(seed)
        if blocks is None:
            design = design.iloc[rng.permutation(len(design))]
        else:
            # randomise within each block; blocks stay in order
            positions = np.arange(len(design))
            shuffled = np.concatenate(
                [rng.permutation(positions[block_col == b]) for b in np.unique(block_col)]
            )
            design = design.iloc[shuffled]
    if not coded_units:
        design = coded_to_real(design, factors)
    for name, levels in categorical.items():
        design[name] = [levels[int(round(i))] for i in design[name]]
    return design


def full_factorial(
    factors: Factors,
    centre_points: int = 0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
    blocks: int = 1,
    block_words: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build a two-level full factorial design (2^k runs).

    Categorical factors may have any number of levels: the two-level design
    in the other factors is run at every combination of their levels.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``, or to a list of level names
        for a categorical factor (see :class:`Categorical`).
    centre_points : int, optional
        How many centre points to add, by default 0. With categorical
        factors, or blocks, this many are added at every combination of
        categorical levels and in every block.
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
        False. Categorical factors always show their level names.
    blocks : int, optional
        Split the runs into this many blocks (1, 2, 4, 8...), each run in
        one block, e.g. one per day. Blocks are confounded with high-order
        interactions, chosen by :func:`block_generators`, and a ``Block``
        column is added. Runs are randomised within each block.
    block_words : Sequence[str], optional
        Choose the interactions to confound with blocks yourself, e.g.
        ``["ABC"]`` for two blocks.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order.
    """
    _check_factors(factors)
    names = list(factors.keys())
    categorical = _categorical_factors(factors)
    multi = {n: v for n, v in categorical.items() if len(v) > 2}
    two_level = [n for n in names if n not in multi]
    corners = _two_level_matrix(len(two_level))
    if multi:
        if blocks > 1:
            raise ValueError(
                "Blocking is only available when every categorical factor has "
                "two levels"
            )
        # cross the two-level part with every combination of the
        # many-level categorical factors (which change slowest)
        combos = np.array(
            list(itertools.product(*(range(len(v)) for v in multi.values())))
        )
        rows = []
        for combo in combos:
            part = np.zeros((len(corners), len(names)))
            for j, n in enumerate(two_level):
                col = corners[:, j]
                part[:, names.index(n)] = (col + 1) / 2 if n in categorical else col
            for j, n in enumerate(multi):
                part[:, names.index(n)] = combo[j]
            rows.append(part)
        return _finish_design(
            np.vstack(rows), factors, centre_points, replicates, randomise,
            seed, coded, categorical_as_signs=False,
        )
    block_ids = _block_ids(corners, len(names), blocks, [], block_words)
    return _finish_design(
        corners, factors, centre_points, replicates, randomise, seed, coded,
        blocks=block_ids,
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
    blocks: int = 1,
    block_words: Optional[Sequence[str]] = None,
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
        defining the last factors in terms of the first ones. Use a minus
        sign, e.g. ``"D=-AB"``, for the other fraction.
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
    blocks : int, optional
        Split the runs into this many blocks (1, 2, 4...), as in
        :func:`full_factorial`. The blocks are confounded with effects
        chosen to keep main effects and two-factor interactions clear where
        possible.
    block_words : Sequence[str], optional
        Choose the interactions to confound with blocks yourself.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order.

    Notes
    -----
    Categorical factors with two levels can be used; their levels take the
    place of low and high.
    """
    _check_factors(factors)
    _require_two_level_categoricals(factors, "A fractional factorial")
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
    coded_matrix = _fractional_matrix(n_factors, generators)
    block_ids = _block_ids(coded_matrix, n_factors, blocks, generators, block_words)
    return _finish_design(
        coded_matrix, factors, centre_points, replicates, randomise, seed, coded,
        blocks=block_ids,
    )


def _fractional_matrix(n_factors: int, generators: Sequence[str]) -> np.ndarray:
    """Coded 2^(k-p) design in standard order (full factorial if no generators)."""
    signed = _parse_signed_generators(generators, n_factors) if generators else []
    n_base = n_factors - len(signed)
    base = _two_level_matrix(n_base)
    columns = [base]
    for mask, sign in signed:
        product = np.full(len(base), float(sign))
        for i in range(n_base):
            if mask >> i & 1:
                product = product * base[:, i]
        columns.append(product[:, None])
    return np.hstack(columns)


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


# ---------------------------------------------------------------------------
# Response surface designs
# ---------------------------------------------------------------------------

#: The three kinds of central composite design.
CCD_KINDS = ("circumscribed", "inscribed", "faced")


def central_composite_alpha(
    n_factors: int,
    alpha: Union[str, float] = "rotatable",
    resolution: Optional[int] = None,
    centre_points: int = 0,
) -> float:
    """Work out the axial distance (alpha) of a central composite design.

    Parameters
    ----------
    n_factors : int
        Number of factors.
    alpha : "rotatable", "orthogonal" or float, optional
        ``"rotatable"`` (the default) gives alpha = F^(1/4), where F is the
        number of factorial runs, so the prediction variance depends only on
        the distance from the centre. ``"orthogonal"`` makes the quadratic
        terms uncorrelated with each other, and depends on the number of
        centre points. A number is used as it is.
    resolution : int, optional
        Resolution of the factorial part, if it is a fraction.
    centre_points : int, optional
        Number of centre points (only used for ``"orthogonal"``).

    Returns
    -------
    float
        The axial distance in coded units.
    """
    if not isinstance(alpha, str):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        return float(alpha)
    generators = (
        fractional_factorial_generators(n_factors, resolution)
        if resolution is not None
        else []
    )
    n_factorial = 2 ** (n_factors - len(generators))
    if alpha == "rotatable":
        return n_factorial**0.25
    if alpha == "orthogonal":
        n_total = n_factorial + 2 * n_factors + centre_points
        q = (np.sqrt(n_total) - np.sqrt(n_factorial)) ** 2
        return float((q * n_factorial / 4) ** 0.25)
    raise ValueError('alpha must be "rotatable", "orthogonal" or a number')


def central_composite(
    factors: Factors,
    kind: str = "circumscribed",
    alpha: Union[str, float] = "rotatable",
    centre_points: int = 0,
    resolution: Optional[int] = None,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a central composite design (CCD) for a quadratic model.

    A CCD is a two-level factorial (the corners), plus two axial or "star"
    runs per factor (that factor at -alpha and +alpha, the others at their
    centre), plus centre points. It supports a full quadratic model: main
    effects, two-factor interactions and squared terms.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``. What low and high mean
        depends on ``kind``.
    kind : str, optional
        ``"circumscribed"`` (CCC, the default): the corners are at low and
        high, and the axial runs go *beyond* them, to +/- alpha. Check that
        those settings are possible.
        ``"inscribed"`` (CCI): the axial runs are at low and high, and the
        corners are pulled in to +/- 1/alpha. Use this when low and high are
        hard limits.
        ``"faced"`` (CCF): the axial runs are on the faces of the cube, at
        low and high, so every factor has only three levels. ``alpha`` is
        ignored (it is 1).
    alpha : "rotatable", "orthogonal" or float, optional
        The axial distance, see :func:`central_composite_alpha`.
    centre_points : int, optional
        How many centre points to add, by default 0. Most CCDs use 3 to 6,
        which give an estimate of pure error.
    resolution : int, optional
        Use a fractional factorial of at least this resolution for the
        corners, instead of the full factorial. Use 5 or more, so the
        two-factor interactions can still be estimated.
    replicates : int, optional
        How many times to run the corner and axial runs, by default 1.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default True.
    seed : int, optional
        Seed for the random run order.
    coded : bool, optional
        Return coded units rather than real values. In coded units, the
        corners are at +/- 1 (CCC, CCF) or +/- 1/alpha (CCI).

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order: the factorial runs,
        then the axial runs (-alpha then +alpha for each factor in turn),
        then the centre points.
    """
    _check_factors(factors)
    _forbid_categoricals(factors, "A central composite design")
    n_factors = len(factors)
    if n_factors < 2:
        raise ValueError("A central composite design needs at least two factors")
    if kind not in CCD_KINDS:
        raise ValueError(f"kind must be one of {', '.join(CCD_KINDS)}")
    if resolution is not None and resolution < 5:
        logger.warning(
            f"A resolution {resolution} factorial part aliases two-factor "
            "interactions; use 5 or more for a full quadratic model"
        )
    generators = (
        fractional_factorial_generators(n_factors, resolution)
        if resolution is not None
        else []
    )
    corners = _fractional_matrix(n_factors, generators)
    if kind == "faced":
        a = 1.0
    else:
        a = central_composite_alpha(n_factors, alpha, resolution, centre_points)
    axial = np.zeros((2 * n_factors, n_factors))
    for i in range(n_factors):
        axial[2 * i, i] = -a
        axial[2 * i + 1, i] = a
    if kind == "inscribed":
        corners = corners / a
        axial = axial / a
    matrix = np.vstack([corners, axial])
    return _finish_design(
        matrix, factors, centre_points, replicates, randomise, seed, coded
    )


# Box & Behnken (1960): which factors vary together in each block. For 3 to
# 5 factors every pair of factors forms a block; for 6 and 7 the blocks are
# the balanced incomplete block designs from the original paper.
_BOX_BEHNKEN_BLOCKS: Dict[int, List[Tuple[int, ...]]] = {
    6: [(0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5)],
    7: [
        (3, 4, 5),
        (0, 5, 6),
        (1, 4, 6),
        (0, 1, 3),
        (2, 3, 6),
        (0, 2, 4),
        (1, 2, 5),
    ],
}


def box_behnken(
    factors: Factors,
    centre_points: int = 0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a Box-Behnken design for a quadratic model.

    Every factor has three levels (low, centre, high), and no run has all
    factors at an extreme: the runs sit at the middle of the cube's edges
    (for three factors) rather than at its corners. This is useful when
    the corners are expensive, unsafe or impossible.

    Supported for 3 to 7 factors, following Box and Behnken (1960).

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``.
    centre_points : int, optional
        How many centre points to add, by default 0. Box-Behnken designs
        need centre points to estimate the squared terms well; 3 to 5 is
        usual.
    replicates : int, optional
        How many times to run the non-centre runs, by default 1.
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
    _forbid_categoricals(factors, "A Box-Behnken design")
    n_factors = len(factors)
    if not 3 <= n_factors <= 7:
        raise ValueError("Box-Behnken designs are available for 3 to 7 factors")
    blocks = _BOX_BEHNKEN_BLOCKS.get(
        n_factors, list(itertools.combinations(range(n_factors), 2))
    )
    rows = []
    for block in blocks:
        square = _two_level_matrix(len(block))
        part = np.zeros((len(square), n_factors))
        part[:, list(block)] = square
        rows.append(part)
    matrix = np.vstack(rows)
    return _finish_design(
        matrix, factors, centre_points, replicates, randomise, seed, coded
    )


# ---------------------------------------------------------------------------
# Screening designs
# ---------------------------------------------------------------------------
#
# Plackett-Burman designs are built from Hadamard matrices, and definitive
# screening designs from conference matrices. Both are built here from
# Paley's constructions (quadratic residues modulo a prime), Sylvester's
# doubling, and, for conference matrices of order 10, the field GF(9).


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d for d in range(2, int(n**0.5) + 1))


def _jacobsthal(q: int) -> np.ndarray:
    """Jacobsthal matrix for a prime q: Q[i, j] = chi(j - i)."""
    squares = {(x * x) % q for x in range(1, q)}
    chi = np.array([0] + [1 if x in squares else -1 for x in range(1, q)])
    idx = (np.arange(q)[None, :] - np.arange(q)[:, None]) % q
    return chi[idx].astype(float)


def _gf9_jacobsthal() -> np.ndarray:
    """Jacobsthal matrix over GF(9) = GF(3)[i] with i^2 = -1."""
    elements = [(a, b) for a in range(3) for b in range(3)]

    def mul(x, y):
        return ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)

    squares = {mul(x, x) for x in elements if x != (0, 0)}

    def chi(x):
        if x == (0, 0):
            return 0
        return 1 if x in squares else -1

    return np.array(
        [
            [chi(((y[0] - x[0]) % 3, (y[1] - x[1]) % 3)) for y in elements]
            for x in elements
        ],
        dtype=float,
    )


def _conference_from_jacobsthal(Q: np.ndarray) -> np.ndarray:
    q = len(Q)
    sign = 1.0 if q % 4 == 1 else -1.0  # symmetric or antisymmetric
    C = np.zeros((q + 1, q + 1))
    C[0, 1:] = 1
    C[1:, 0] = sign
    C[1:, 1:] = Q
    return C


def conference_matrix(m: int) -> Optional[np.ndarray]:
    """A conference matrix of order m, or None if DoENUT cannot build one.

    A conference matrix C has zeros on its diagonal, +/-1 everywhere else,
    and C^T C = (m - 1) I. DoENUT builds them for m = q + 1 where q is a
    prime, or 9.
    """
    if m == 2:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])
    q = m - 1
    if _is_prime(q) and q > 2:
        return _conference_from_jacobsthal(_jacobsthal(q))
    if q == 9:
        return _conference_from_jacobsthal(_gf9_jacobsthal())
    return None


def hadamard_matrix(n: int) -> Optional[np.ndarray]:
    """A Hadamard matrix of order n, or None if DoENUT cannot build one.

    A Hadamard matrix H has entries +/-1 and H^T H = n I. DoENUT builds
    them by Paley's two constructions and by doubling, which covers every
    multiple of 4 up to 100 except 52, 92 and 100.
    """
    if n == 1:
        return np.ones((1, 1))
    if n == 2:
        return np.array([[1.0, 1.0], [1.0, -1.0]])
    if n % 4:
        return None
    q = n - 1
    if _is_prime(q) and q % 4 == 3:
        # Paley I: H = I + C for the antisymmetric conference matrix C
        return np.eye(n) + _conference_from_jacobsthal(_jacobsthal(q))
    q = n // 2 - 1
    if q > 2 and (q % 4 == 1) and (_is_prime(q) or q == 9):
        # Paley II from a symmetric conference matrix of order n/2
        C = conference_matrix(n // 2)
        return np.kron(C, np.array([[1.0, 1.0], [1.0, -1.0]])) + np.kron(
            np.eye(n // 2), np.array([[1.0, -1.0], [-1.0, -1.0]])
        )
    half = hadamard_matrix(n // 2)
    if half is not None:
        return np.kron(np.array([[1.0, 1.0], [1.0, -1.0]]), half)
    return None


def plackett_burman_runs(n_factors: int) -> int:
    """The smallest Plackett-Burman run count for this many factors.

    That is the smallest multiple of 4 above the number of factors that
    DoENUT can build.
    """
    if n_factors < 1:
        raise ValueError("Need at least one factor")
    n = 4 * (n_factors // 4 + 1)
    while hadamard_matrix(n) is None:
        n += 4
    return n


def plackett_burman(
    factors: Factors,
    runs: Optional[int] = None,
    centre_points: int = 0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a Plackett-Burman screening design.

    A two-level design for up to N - 1 factors in N runs, where N is a
    multiple of 4. Every column is balanced and orthogonal to every other,
    so all main effects are estimated independently. When N is not a power
    of two (12, 20, 24...), each two-factor interaction is partly aliased
    with many main effects, rather than fully aliased with one: see
    :func:`alias_matrix`.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``.
    runs : int, optional
        Number of runs (a multiple of 4, more than the number of factors).
        By default the smallest that fits.
    centre_points : int, optional
        How many centre points to add, by default 0.
    replicates : int, optional
        How many times to run the design, by default 1.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default True.
    seed : int, optional
        Seed for the random run order.
    coded : bool, optional
        Return coded units (-1, +1) rather than real values.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order.
    """
    _check_factors(factors)
    _require_two_level_categoricals(factors, "A Plackett-Burman design")
    k = len(factors)
    if runs is None:
        runs = plackett_burman_runs(k)
    if runs <= k:
        raise ValueError(f"{runs} runs can hold at most {runs - 1} factors")
    H = hadamard_matrix(runs)
    if H is None:
        raise ValueError(
            f"DoENUT cannot build a {runs}-run Plackett-Burman design; "
            f"try {plackett_burman_runs(runs - 1)}"
        )
    # make the first row and column all +1; the column is the intercept and
    # is dropped, and the row becomes the all-low run, as in the usual tables
    H = H * H[:1, :]
    H = H * H[:, :1]
    matrix = -H[:, 1 : k + 1]
    return _finish_design(
        matrix, factors, centre_points, replicates, randomise, seed, coded
    )


def definitive_screening(
    factors: Factors,
    extra_centre_points: int = 0,
    randomise: bool = True,
    seed: Optional[int] = None,
    coded: bool = False,
) -> pd.DataFrame:
    """Build a definitive screening design (Jones and Nachtsheim, 2011).

    Each factor has three levels. Runs come in mirror-image pairs, plus a
    centre point, so for m factors (m even) there are 2m + 1 runs. Main
    effects are not aliased with any two-factor interaction or squared
    term, and squared terms can be estimated, so curvature is found during
    screening.

    For an odd number of factors, or when no conference matrix of the
    right size is available, the design is built for more factors and the
    extra columns are dropped (as Jones and Nachtsheim recommend), which
    adds a few runs.

    Parameters
    ----------
    factors : Mapping[Any, Sequence[float]]
        Factor names mapped to ``[low, high]``. Needs at least 3 factors.
    extra_centre_points : int, optional
        Centre points to add beyond the one built in, by default 0.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default True.
    seed : int, optional
        Seed for the random run order.
    coded : bool, optional
        Return coded units (-1, 0, +1) rather than real values.

    Returns
    -------
    pd.DataFrame
        One row per run, indexed by standard order: the conference matrix
        runs, their mirror images, then the centre points.
    """
    _check_factors(factors)
    _forbid_categoricals(factors, "A definitive screening design")
    k = len(factors)
    if k < 3:
        raise ValueError("A definitive screening design needs at least 3 factors")
    m = k + (k % 2)
    C = conference_matrix(m)
    while C is None:
        m += 2
        C = conference_matrix(m)
    C = C[:, :k]
    matrix = np.vstack([C, -C])
    return _finish_design(
        matrix, factors, 1 + extra_centre_points, 1, randomise, seed, coded
    )


# ---------------------------------------------------------------------------
# Aliasing
# ---------------------------------------------------------------------------


def alias_structure(
    generators: Sequence[str], n_factors: int, max_order: int = 2
) -> List[str]:
    """List what is aliased with what in a regular fractional factorial.

    Parameters
    ----------
    generators : Sequence[str]
        The design generators, e.g. ``["D=AB", "E=AC"]``.
    n_factors : int
        Total number of factors.
    max_order : int, optional
        Show effects up to this many factors (2 = main effects and
        two-factor interactions, the default).

    Returns
    -------
    List[str]
        One line per group of aliased effects, e.g. ``"A = BD = CE"``. Only
        groups holding an effect of order ``max_order`` or less are listed,
        and only those effects are shown in each line.
    """
    relation = defining_relation(generators, n_factors) if generators else []
    words = [
        (_word_to_mask(w.lstrip("-")), -1 if w.startswith("-") else 1)
        for w in relation
    ]

    def name(mask, sign):
        return ("-" if sign < 0 else "") + _mask_to_word(mask)

    seen = set()
    lines = []
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(range(n_factors), order):
            mask = sum(1 << i for i in combo)
            if mask in seen:
                continue
            group = [(mask, 1)] + [(mask ^ w, s) for w, s in words]
            seen.update(g for g, _ in group)
            shown = [
                name(g, s)
                for g, s in group[1:]
                if 0 < bin(g).count("1") <= max_order
            ]
            lines.append(" = ".join([name(mask, 1)] + shown))
    return lines


def _effect_columns(
    coded: pd.DataFrame, labels: Sequence[str], joiner: str, quadratic: bool
) -> Tuple[List[str], np.ndarray]:
    x = coded.to_numpy(dtype=float)
    names, cols = [], []
    for i, j in itertools.combinations(range(x.shape[1]), 2):
        names.append(f"{labels[i]}{joiner}{labels[j]}")
        cols.append(x[:, i] * x[:, j])
    if quadratic:
        for i in range(x.shape[1]):
            names.append(f"{labels[i]}²")
            cols.append(x[:, i] ** 2)
    return names, np.column_stack(cols)


def alias_matrix(
    design: pd.DataFrame,
    factors: Optional[Factors] = None,
    quadratic: bool = False,
    labels: str = "letters",
) -> pd.DataFrame:
    """How much each main effect is biased by each two-factor interaction.

    If you fit a main-effects model and the true model also has the
    two-factor interactions (and, with ``quadratic=True``, squared terms),
    each estimated main effect picks up these multiples of the terms left
    out. 0 means clear, +/-1 means fully aliased, anything between means
    partly aliased.

    This is the matrix A = (X1'X1)^-1 X1'X2, where X1 holds the intercept
    and main effects and X2 the terms left out.

    Parameters
    ----------
    design : pd.DataFrame
        The design. In real units, give ``factors`` too; in coded units,
        leave it out.
    factors : Mapping[Any, Sequence[float]], optional
        Factor ranges, used to convert a real-unit design to coded units.
    quadratic : bool, optional
        Also include squared terms, by default False.
    labels : str, optional
        ``"letters"`` (A, B, C...) or ``"names"`` (the column names).

    Returns
    -------
    pd.DataFrame
        One row per main effect, one column per term left out.
    """
    if factors is not None:
        coded_design = real_to_coded(design[list(factors)], factors)
    else:
        coded_design = design
    columns = list(coded_design.columns)
    if labels == "letters":
        main_names, joiner = [factor_letter(i) for i in range(len(columns))], ""
    elif labels == "names":
        main_names, joiner = [str(c) for c in columns], " × "
    else:
        raise ValueError('labels must be "letters" or "names"')
    x = coded_design.to_numpy(dtype=float)
    X1 = np.column_stack([np.ones(len(x)), x])
    names, X2 = _effect_columns(coded_design, main_names, joiner, quadratic)
    A = np.linalg.pinv(X1.T @ X1) @ X1.T @ X2
    A[np.abs(A) < 1e-10] = 0.0
    return pd.DataFrame(A[1:], index=main_names, columns=names)


# ---------------------------------------------------------------------------
# Blocking and crossing
# ---------------------------------------------------------------------------

# How many sets of block words to try before taking the best found so far.
_BLOCK_SEARCH_BUDGET = 20_000


def _alias_group_length(word: int, defining: Sequence[int]) -> int:
    """Length of the shortest effect aliased with this word."""
    return min(bin(word ^ d).count("1") for d in [0, *defining])


def block_generators(
    n_factors: int,
    n_blocks: int,
    generators: Optional[Sequence[str]] = None,
) -> List[str]:
    """Choose which interactions to confound with blocks.

    Blocking a two-level design into 2^q blocks needs q block words; the
    blocks are then confounded with those words and every product of them.
    This picks words so that the shortest effect confounded with blocks is
    as long as possible (so main effects and two-factor interactions stay
    clear where they can), and then so that as few effects as possible are
    that short.

    Parameters
    ----------
    n_factors : int
        Total number of factors.
    n_blocks : int
        Number of blocks: a power of two.
    generators : Sequence[str], optional
        The generators of a fractional factorial, if the design is one.

    Returns
    -------
    List[str]
        The block words, e.g. ``["ABC"]`` for two blocks of a 2^3 design.
    """
    if n_blocks < 1 or n_blocks & (n_blocks - 1):
        raise ValueError("The number of blocks must be a power of two")
    q = n_blocks.bit_length() - 1
    if q == 0:
        return []
    generators = list(generators or [])
    p = len(generators)
    n_base = n_factors - p
    if q >= n_base:
        raise ValueError(
            f"A design with {2 ** n_base} runs cannot be split into "
            f"{n_blocks} blocks"
        )
    defining = [
        _word_to_mask(w.lstrip("-"))
        for w in (defining_relation(generators, n_factors) if generators else [])
    ]
    # every effect is aliased with a word of the base factors, so search those
    candidates = [
        sum(1 << i for i in combo)
        for size in range(n_base, 0, -1)
        for combo in itertools.combinations(range(n_base), size)
    ]
    best, best_score = None, None
    for tried, combo in enumerate(itertools.combinations(candidates, q)):
        if tried >= _BLOCK_SEARCH_BUDGET:
            break
        lengths = []
        for r in range(1, q + 1):
            for subset in itertools.combinations(combo, r):
                word = 0
                for w in subset:
                    word ^= w
                lengths.append(_alias_group_length(word, defining) if word else 0)
        shortest = min(lengths)
        score = (shortest, -lengths.count(shortest))
        if best_score is None or score > best_score:
            best, best_score = combo, score
    return [_mask_to_word(w) for w in best]


def _block_ids(
    coded: np.ndarray,
    n_factors: int,
    n_blocks: int,
    generators: Sequence[str],
    block_words: Optional[Sequence[str]],
) -> Optional[np.ndarray]:
    """Block index (from 0) for each run of a two-level design."""
    if block_words is None:
        if n_blocks == 1:
            return None
        block_words = block_generators(n_factors, n_blocks, generators)
    elif len(block_words) and 2 ** len(block_words) != n_blocks and n_blocks != 1:
        raise ValueError(
            f"{len(block_words)} block words make {2 ** len(block_words)} "
            f"blocks, not {n_blocks}"
        )
    if not block_words:
        return None
    ids = np.zeros(len(coded), dtype=int)
    for bit, word in enumerate(block_words):
        mask = _word_to_mask(word)
        if mask >> n_factors:
            raise ValueError(f"Block word {word!r} uses a factor not in the design")
        sign = np.ones(len(coded))
        for i in range(n_factors):
            if mask >> i & 1:
                sign = sign * coded[:, i]
        ids += (sign > 0).astype(int) << bit
    words_all = []
    for r in range(1, len(block_words) + 1):
        for subset in itertools.combinations(block_words, r):
            word = 0
            for w in subset:
                word ^= _word_to_mask(w)
            words_all.append(_mask_to_word(word))
    logger.info(f"Blocks are confounded with {', '.join(words_all)}")
    return ids


def cross(
    design: pd.DataFrame,
    factors: Mapping[Any, Iterable[Any]],
    randomise: bool = True,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Repeat a design at every combination of some extra factors' levels.

    Use this to add categorical factors to designs that cannot hold them
    directly, such as a central composite or Box-Behnken design: the whole
    design is run once for each solvent, catalyst, and so on.

    Parameters
    ----------
    design : pd.DataFrame
        The design to repeat, e.g. from :func:`central_composite`. Its rows
        are put back into standard order first.
    factors : Mapping[Any, Iterable[Any]]
        The extra factors and their levels, e.g.
        ``{"Solvent": ["water", "ethanol"]}``.
    randomise : bool, optional
        Whether to shuffle the combined design into a random run order, by
        default True.
    seed : int, optional
        Seed for the random run order.

    Returns
    -------
    pd.DataFrame
        The combined design, with the extra factors as new columns (they
        change slowest in standard order), indexed by a new standard order.
    """
    if not isinstance(factors, Mapping) or not factors:
        raise ValueError("Give the extra factors as a dictionary of levels")
    clash = [n for n in factors if n in design.columns]
    if clash:
        raise ValueError(f"The design already has columns {clash}")
    base = design.sort_index()
    parts = []
    for combo in itertools.product(*(list(v) for v in factors.values())):
        part = base.copy()
        for name, level in zip(factors, combo):
            part[name] = level
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result.index = pd.RangeIndex(1, len(result) + 1, name="std_order")
    if randomise:
        rng = np.random.default_rng(seed)
        result = result.iloc[rng.permutation(len(result))]
    return result


# ---------------------------------------------------------------------------
# Mixture designs
# ---------------------------------------------------------------------------

Components = Union[Sequence[Any], Mapping[Any, Sequence[float]]]


def _mixture_bounds(
    components: Components, total: float
) -> Tuple[List[Any], np.ndarray, np.ndarray]:
    """Names, lower and upper bounds (as proportions of ``total``)."""
    if isinstance(components, Mapping):
        names = list(components.keys())
        lower, upper = [], []
        for name, bounds in components.items():
            bounds = list(bounds)
            if len(bounds) != 2:
                raise ValueError(f"Give {name!r} as [lower, upper]")
            lower.append(float(bounds[0]))
            upper.append(float(bounds[1]))
        lower, upper = np.array(lower), np.array(upper)
    else:
        names = list(components)
        lower = np.zeros(len(names))
        upper = np.full(len(names), float(total))
    if len(names) < 2:
        raise ValueError("A mixture needs at least two components")
    if len(set(names)) != len(names):
        raise ValueError("Component names must be different")
    if total <= 0:
        raise ValueError("total must be positive")
    if np.any(lower < 0) or np.any(upper < lower):
        raise ValueError("Each component needs 0 <= lower <= upper")
    if lower.sum() > total + 1e-9 or upper.sum() < total - 1e-9:
        raise ValueError(
            "No mixture fits these bounds: the lower bounds add up to more "
            "than the total, or the upper bounds to less"
        )
    return names, lower, upper


def _mixture_frame(
    points: np.ndarray,
    names: List[Any],
    replicates: int,
    randomise: bool,
    seed: Optional[int],
    decimals: int = 10,
) -> pd.DataFrame:
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    points = np.round(np.tile(points, (replicates, 1)), decimals) + 0.0
    design = pd.DataFrame(points, columns=names)
    design.index = pd.RangeIndex(1, len(design) + 1, name="std_order")
    if randomise:
        rng = np.random.default_rng(seed)
        design = design.iloc[rng.permutation(len(design))]
    return design


def _axial_blends(q: int) -> np.ndarray:
    """Points halfway between the centroid and each vertex of the simplex."""
    points = np.full((q, q), 1 / (2 * q))
    np.fill_diagonal(points, (q + 1) / (2 * q))
    return points


def _from_pseudo(
    pseudo: np.ndarray, lower: np.ndarray, upper: np.ndarray, total: float
) -> np.ndarray:
    """Turn L-pseudo-component points (summing to 1) into real amounts."""
    real = lower + pseudo * (total - lower.sum())
    if np.any(real > upper + 1e-9):
        raise ValueError(
            "The upper bounds cut off part of the simplex, so this design "
            "does not fit. Use extreme_vertices() for designs with upper "
            "bounds."
        )
    return real


def _with_centroid(points: np.ndarray, q: int, centre_points: int) -> np.ndarray:
    if centre_points < 0:
        raise ValueError("centre_points cannot be negative")
    if centre_points:
        points = np.vstack([points, np.full((centre_points, q), 1 / q)])
    return points


def simplex_lattice(
    components: Components,
    degree: int = 2,
    centre_points: int = 0,
    axial: bool = False,
    total: float = 1.0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Build a {q, m} simplex lattice mixture design.

    Every blend whose proportions are multiples of ``1/degree`` and add up
    to one. For three components and ``degree=2`` that is the three pure
    components and the three 50:50 blends. A degree-m lattice supports a
    Scheffé polynomial of order m.

    Parameters
    ----------
    components : list or dict
        The component names, e.g. ``["Water", "Ethanol", "Acetone"]``. Give
        a dict of ``{name: [lower, upper]}`` to set lower bounds: the
        lattice is then built in L-pseudo-components (the smaller simplex
        left over once every lower bound is met).
    degree : int, optional
        The lattice degree m, by default 2.
    centre_points : int, optional
        How many runs of the overall centroid (equal parts of every
        component) to add, by default 0. They are useful as replicates
        and as a check of the model.
    axial : bool, optional
        Whether to add the axial check blends, halfway between the
        centroid and each pure component, by default False.
    total : float, optional
        What the components add up to, by default 1 (proportions). Use,
        for example, 100 for percentages or 10 for millilitres.
    replicates, randomise, seed :
        As for the other designs.

    Returns
    -------
    pd.DataFrame
        One column per component, each row adding up to ``total``.
    """
    names, lower, upper = _mixture_bounds(components, total)
    if degree < 1:
        raise ValueError("degree must be at least 1")
    q = len(names)
    points = [
        np.array(c) / degree
        for c in itertools.product(range(degree + 1), repeat=q)
        if sum(c) == degree
    ]
    # pure components first, then by how many components are present
    points.sort(key=lambda p: (np.count_nonzero(p), tuple(-p)))
    pseudo = np.array(points)
    if axial:
        pseudo = np.vstack([pseudo, _axial_blends(q)])
    pseudo = _with_centroid(pseudo, q, centre_points)
    real = _from_pseudo(pseudo, lower, upper, total)
    return _mixture_frame(real, names, replicates, randomise, seed)


def simplex_centroid(
    components: Components,
    centre_points: int = 0,
    axial: bool = False,
    total: float = 1.0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Build a simplex centroid mixture design.

    The pure components, every 50:50 binary blend, every equal three-part
    blend, and so on up to the overall centroid: 2^q - 1 runs for q
    components. It supports the Scheffé special cubic model (and its
    higher-order analogues).

    Parameters
    ----------
    components : list or dict
        The component names, or ``{name: [lower, upper]}`` to build the
        design in L-pseudo-components (see :func:`simplex_lattice`).
    centre_points : int, optional
        Extra runs of the overall centroid, on top of the one the design
        already has, by default 0.
    axial : bool, optional
        Whether to add the axial check blends, by default False.
    total, replicates, randomise, seed :
        As for :func:`simplex_lattice`.

    Returns
    -------
    pd.DataFrame
        One column per component, each row adding up to ``total``.
    """
    names, lower, upper = _mixture_bounds(components, total)
    q = len(names)
    points = []
    for size in range(1, q + 1):
        for subset in itertools.combinations(range(q), size):
            p = np.zeros(q)
            p[list(subset)] = 1 / size
            points.append(p)
    pseudo = np.array(points)
    if axial:
        pseudo = np.vstack([pseudo, _axial_blends(q)])
    pseudo = _with_centroid(pseudo, q, centre_points)
    real = _from_pseudo(pseudo, lower, upper, total)
    return _mixture_frame(real, names, replicates, randomise, seed)


def mixture_vertices(
    components: Mapping[Any, Sequence[float]], total: float = 1.0
) -> pd.DataFrame:
    """Find the corners of a mixture region with lower and upper bounds.

    The region is every blend with each component between its bounds and
    all of them adding up to ``total``. Its corners are found by the
    McLean and Anderson method: set all but one component to a bound and
    let the last one make up the total.

    Parameters
    ----------
    components : dict
        ``{name: [lower, upper]}`` for every component.
    total : float, optional
        What the components add up to, by default 1.

    Returns
    -------
    pd.DataFrame
        One row per corner.
    """
    names, lower, upper = _mixture_bounds(components, total)
    q = len(names)
    found = []
    tol = 1e-9 * max(1.0, total)
    for free in range(q):
        others = [i for i in range(q) if i != free]
        for choice in itertools.product((0, 1), repeat=q - 1):
            p = np.empty(q)
            for i, c in zip(others, choice):
                p[i] = upper[i] if c else lower[i]
            p[free] = total - p[others].sum()
            if lower[free] - tol <= p[free] <= upper[free] + tol:
                p[free] = min(max(p[free], lower[free]), upper[free])
                if not any(np.allclose(p, f, atol=tol * 10) for f in found):
                    found.append(p)
    vertices = np.array(found)
    vertices = vertices[np.lexsort(vertices.T[::-1])[::-1]]
    result = pd.DataFrame(np.round(vertices, 10) + 0.0, columns=names)
    result.index = pd.RangeIndex(1, len(result) + 1, name="vertex")
    return result


def _active_bounds(p: np.ndarray, lower: np.ndarray, upper: np.ndarray, tol: float):
    """Set of (component, side) bounds that point ``p`` sits on."""
    return {(i, 0) for i in np.flatnonzero(np.abs(p - lower) <= tol)} | {
        (i, 1) for i in np.flatnonzero(np.abs(p - upper) <= tol)
    }


def extreme_vertices(
    components: Mapping[Any, Sequence[float]],
    edge_centroids: bool = True,
    centroid: bool = True,
    centre_points: int = 0,
    total: float = 1.0,
    replicates: int = 1,
    randomise: bool = True,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Build an extreme vertices design for a constrained mixture.

    Use this when the components have upper bounds as well as lower
    bounds, so the region of allowed blends is no longer a simplex. The
    design is the region's corners, optionally the midpoints of its edges,
    and its overall centroid.

    Parameters
    ----------
    components : dict
        ``{name: [lower, upper]}`` for every component, in the same units
        as ``total``.
    edge_centroids : bool, optional
        Whether to add the midpoint of each edge of the region, by default
        True. These help to fit a quadratic Scheffé model.
    centroid : bool, optional
        Whether to add the overall centroid (the average of the corners),
        by default True.
    centre_points : int, optional
        Extra runs of the overall centroid, by default 0.
    total, replicates, randomise, seed :
        As for :func:`simplex_lattice`.

    Returns
    -------
    pd.DataFrame
        One column per component, each row adding up to ``total``.

    Notes
    -----
    Extreme vertices designs grow quickly with more components. To pick a
    smaller set of runs for a particular model, pass this design to
    :func:`d_optimal` as the candidate list.
    """
    names, lower, upper = _mixture_bounds(components, total)
    q = len(names)
    tol = 1e-7 * max(1.0, total)
    vertices = mixture_vertices(components, total).to_numpy()
    points = [v for v in vertices]
    if edge_centroids and q > 2:
        active = [_active_bounds(v, lower, upper, tol) for v in vertices]
        for i, j in itertools.combinations(range(len(vertices)), 2):
            shared = active[i] & active[j]
            if len({c for c, _ in shared}) >= q - 2:
                points.append((vertices[i] + vertices[j]) / 2)
    if centroid:
        centre = vertices.mean(axis=0)
        points.append(centre)
        if centre_points < 0:
            raise ValueError("centre_points cannot be negative")
        points.extend([centre] * centre_points)
    elif centre_points:
        raise ValueError("centre_points needs centroid=True")
    return _mixture_frame(np.array(points), names, replicates, randomise, seed)


def to_pseudo_components(
    design: pd.DataFrame,
    components: Mapping[Any, Sequence[float]],
    total: float = 1.0,
) -> pd.DataFrame:
    """Rescale a constrained mixture into L-pseudo-components.

    ``z_i = (x_i - L_i) / (total - sum(L))``, so the smaller simplex left
    once every lower bound is met is stretched back to a full simplex with
    proportions from 0 to 1. Fitting the Scheffé model in pseudo-components
    gives better conditioned, easier to read coefficients when the lower
    bounds are large.
    """
    names, lower, _ = _mixture_bounds(components, total)
    span = total - lower.sum()
    if span <= 0:
        raise ValueError("The lower bounds leave no room to vary the mixture")
    result = design.copy()
    result[names] = (design[names].to_numpy(dtype=float) - lower) / span
    return result


# ---------------------------------------------------------------------------
# D-optimal designs
# ---------------------------------------------------------------------------

#: Model names understood by :func:`d_optimal` and :func:`model_matrix`.
MODELS = (
    "linear",
    "interaction",
    "quadratic",
    "scheffe_linear",
    "scheffe_quadratic",
    "scheffe_special_cubic",
)


def model_matrix(
    points: pd.DataFrame,
    model: Union[str, Any] = "linear",
    ranges: Optional[Mapping[Any, Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Build the model matrix X used to judge a design.

    Numeric columns are scaled to -1..+1 (using ``ranges``, or the
    columns' own minimum and maximum). Text columns are categorical
    factors, coded with ``encode_categoricals`` (effects coding).

    Parameters
    ----------
    points : pd.DataFrame
        The runs (or candidate runs).
    model : str or callable, optional
        ``"linear"`` (intercept and main effects, the default),
        ``"interaction"`` (adds two-factor interactions), ``"quadratic"``
        (adds squares of the numeric factors too), or one of
        ``"scheffe_linear"``, ``"scheffe_quadratic"`` and
        ``"scheffe_special_cubic"`` for mixtures (all columns are
        components, used unscaled, with no intercept). A callable is given
        the DataFrame and must return the model matrix itself.
    ranges : dict, optional
        ``{column: (min, max)}`` used to scale the numeric columns.

    Returns
    -------
    pd.DataFrame
        One column per model term.
    """
    if callable(model):
        return pd.DataFrame(model(points)).astype(float)
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS} or a function")
    if model.startswith("scheffe_"):
        from doenut.doenut import scheffe_terms

        return scheffe_terms(points, list(points.columns), model[len("scheffe_"):])
    from doenut.doenut import encode_categoricals

    numeric = [c for c in points.columns if pd.api.types.is_numeric_dtype(points[c])]
    scaled = points.copy()
    for c in numeric:
        lo, hi = ranges[c] if ranges and c in ranges else (points[c].min(), points[c].max())
        if hi == lo:
            raise ValueError(f"Column {c!r} does not vary")
        scaled[c] = (points[c].astype(float) - (lo + hi) / 2) / ((hi - lo) / 2)
    groups: Dict[Any, List[Any]] = {}
    if len(numeric) < len(points.columns):
        scaled, groups = encode_categoricals(scaled)
    group_of = {col: g for g, cols in groups.items() for col in cols}
    columns = list(scaled.columns)
    X = pd.DataFrame({"1": np.ones(len(scaled))}, index=scaled.index)
    for c in columns:
        X[str(c)] = scaled[c].to_numpy(dtype=float)
    if model in ("interaction", "quadratic"):
        for a, b in itertools.combinations(columns, 2):
            if a in group_of and group_of.get(a) == group_of.get(b):
                continue
            X[f"{a}*{b}"] = scaled[a].to_numpy(dtype=float) * scaled[b].to_numpy(dtype=float)
    if model == "quadratic":
        for c in columns:
            if c not in group_of:
                X[f"{c}**2"] = scaled[c].to_numpy(dtype=float) ** 2
    return X


def _logdet(X: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(X.T @ X)
    return value if sign > 0 else -np.inf


def _fedorov(
    F: np.ndarray,
    n_runs: int,
    fixed: List[int],
    allow_repeats: bool,
    rng: np.random.Generator,
    max_iter: int = 1000,
) -> Tuple[List[int], float]:
    """One Fedorov exchange run from a random start. Returns rows and log det."""
    N, p = F.shape
    pool = [i for i in range(N) if i not in fixed]
    n_free = n_runs - len(fixed)
    if allow_repeats:
        start = list(rng.choice(pool, size=n_free, replace=True))
    else:
        start = list(rng.choice(pool, size=n_free, replace=False))
    chosen = fixed + start
    ridge = 1e-8 * np.eye(p)
    for _ in range(max_iter):
        X = F[chosen]
        Minv = np.linalg.inv(X.T @ X + ridge)
        V = F @ Minv  # N x p
        d = np.einsum("ij,ij->i", V, F)  # variance function of every candidate
        free_pos = np.arange(len(fixed), n_runs)
        rows = np.array(chosen)[free_pos]
        d_i = d[rows]
        d_ij = V[rows] @ F.T  # n_free x N
        delta = d[None, :] - d_i[:, None] - d_i[:, None] * d[None, :] + d_ij**2
        if not allow_repeats:
            delta[:, chosen] = -np.inf
        k, j = np.unravel_index(np.argmax(delta), delta.shape)
        if delta[k, j] <= 1e-9:
            break
        chosen[free_pos[k]] = int(j)
    return chosen, _logdet(F[chosen])


def d_optimal(
    candidates: pd.DataFrame,
    n_runs: int,
    model: Union[str, Any] = "linear",
    include: Optional[Sequence[Any]] = None,
    allow_repeats: bool = False,
    n_starts: int = 20,
    ranges: Optional[Mapping[Any, Tuple[float, float]]] = None,
    randomise: bool = True,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Pick the runs from a candidate list that best support a model.

    A D-optimal design maximises det(X'X), where X is the model matrix of
    the chosen runs. That makes the model's coefficients as precise as
    possible (their joint confidence region as small as possible) for the
    number of runs. Use it when no standard design fits: odd run budgets,
    awkward constraints on the factors, a constrained mixture, or picking
    a few real solvents from a table of their properties.

    The search is Fedorov's exchange algorithm: start from a random set of
    runs, then keep swapping the run and candidate that most increase
    det(X'X) until no swap helps. This is repeated from ``n_starts``
    random starts and the best result is kept.

    Parameters
    ----------
    candidates : pd.DataFrame
        Every run you could do, one per row: for example a grid from
        :func:`general_full_factorial` with impossible combinations
        removed, the corners and edges from :func:`extreme_vertices`, or a
        table of solvents and their descriptors (indexed by name). Text
        columns are treated as categorical factors.
    n_runs : int
        How many runs to choose. It must be at least the number of model
        terms.
    model : str or callable, optional
        The model the design must support, by default ``"linear"``. See
        :func:`model_matrix`.
    include : sequence, optional
        Index labels of candidates that must be in the design, such as
        runs already done (to augment an earlier design) or a reference
        solvent.
    allow_repeats : bool, optional
        Whether the same candidate may be chosen more than once (as a
        replicate), by default False.
    n_starts : int, optional
        How many random starts to try, by default 20.
    ranges : dict, optional
        Ranges used to scale numeric columns, see :func:`model_matrix`.
    randomise : bool, optional
        Whether to shuffle into a random run order, by default True.
    seed : int, optional
        Seed for both the search and the run order.

    Returns
    -------
    pd.DataFrame
        The chosen rows of ``candidates``, with a ``candidate`` column
        holding each one's index label, indexed by standard order. The
        design's D-efficiency is in ``result.attrs["d_efficiency"]``.
    """
    if len(candidates) == 0:
        raise ValueError("There are no candidates")
    if not candidates.index.is_unique:
        raise ValueError("The candidates' index labels must be unique")
    F_frame = model_matrix(candidates, model, ranges)
    F = F_frame.to_numpy(dtype=float)
    p = F.shape[1]
    if np.linalg.matrix_rank(F) < p:
        raise ValueError(
            "The candidates cannot support this model: some of its terms "
            "cannot be told apart with any choice of runs"
        )
    if n_runs < p:
        raise ValueError(f"The model has {p} terms, so it needs at least {p} runs")
    labels = list(candidates.index)
    fixed = []
    for label in include or []:
        if label not in labels:
            raise ValueError(f"{label!r} is not one of the candidates")
        fixed.append(labels.index(label))
    if len(fixed) > n_runs:
        raise ValueError("More runs are included than n_runs allows")
    if not allow_repeats and n_runs > len(candidates):
        raise ValueError(
            "There are fewer candidates than runs; use allow_repeats=True"
        )
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    rng = np.random.default_rng(seed)
    best, best_value = None, -np.inf
    for _ in range(n_starts):
        chosen, value = _fedorov(F, n_runs, fixed, allow_repeats, rng)
        if value > best_value + 1e-9:
            best, best_value = chosen, value
    if best is None or not np.isfinite(best_value):
        raise ValueError("Could not find a design that supports the model")
    # keep included runs first, then the rest in candidate order
    best = best[: len(fixed)] + sorted(best[len(fixed):])
    design = candidates.iloc[best].copy()
    design.insert(0, "candidate", [labels[i] for i in best])
    design.index = pd.RangeIndex(1, len(design) + 1, name="std_order")
    design.attrs["d_efficiency"] = _d_efficiency_value(F[best])
    logger.info(
        f"D-optimal design: {n_runs} runs for {p} model terms, "
        f"D-efficiency {design.attrs['d_efficiency']:.1f}%"
    )
    if randomise:
        design = design.iloc[rng.permutation(len(design))]
    return design


def _d_efficiency_value(X: np.ndarray) -> float:
    n, p = X.shape
    value = _logdet(X)
    if not np.isfinite(value):
        return 0.0
    return float(100 * np.exp(value / p) / n)


def d_efficiency(
    design: pd.DataFrame,
    model: Union[str, Any] = "linear",
    ranges: Optional[Mapping[Any, Tuple[float, float]]] = None,
) -> float:
    """D-efficiency of a design for a model, as a percentage.

    ``100 * det(X'X)^(1/p) / n`` for n runs and p model terms, with numeric
    factors scaled to -1..+1. A two-level orthogonal design (such as a full
    factorial) scores 100% for a linear model. Use it to compare designs
    with the same factors and model; the number has no absolute meaning
    for quadratic or mixture models. A ``candidate`` column, as added by
    :func:`d_optimal`, is ignored.

    ``ranges`` sets the scaling of the numeric factors (by default each
    column's own minimum and maximum): give the full factor ranges when
    the design does not reach them.
    """
    points = design.drop(columns=["candidate"], errors="ignore")
    X = model_matrix(points, model, ranges).to_numpy(dtype=float)
    return _d_efficiency_value(X)
