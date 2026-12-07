"""
doenut.plot

Provides graph plotting functions for DoeNut
"""

from matplotlib import pyplot as plt
import numpy as np
import doenut
import logging

logger = doenut.utils.initialise_log(__name__, logging.DEBUG)


def clear_figure():
    """Wrapper for matplotlib clear figure to avoid imports elsewhere"""
    plt.clf()


def replicate_plot(inputs, responses, key):
    """Plots a replicate plot which shows all experiments
    and identifies the replicates
    inputs:
    responses:
    key: column in responses that you wish to plot

    Parameters
    ----------
    inputs :

    responses :

    key :


    Returns
    -------

    """
    plt.title(key)
    replicate_row_list = doenut.find_replicates(inputs)
    non_replicate_row_list = [
        x for x in range(len(responses)) if x not in replicate_row_list
    ]
    col = responses[key]
    x_data = [x for x in range(len(non_replicate_row_list))]
    y_data = [col.loc[x] for x in non_replicate_row_list]
    plt.plot(x_data, y_data, "o")
    ax = plt.gca()
    ax.set_xticks(x_data)
    ax.set_xticklabels(non_replicate_row_list)
    plt.xlabel("Experiment No.")
    plt.ylabel("Response")

    x_data = [
        len(non_replicate_row_list) for _ in range(len(replicate_row_list))
    ]
    y_data = [col.loc[x] for x in replicate_row_list]
    plt.plot(x_data, y_data, "or")
    return


def plot_observed_vs_predicted(
    responses, predictions, range_x=None, label="", do_axes_equal=True
):
    """plots a graph duh
    range should be in the form [min_x, max_x]
    else it will take from responses

    Parameters
    ----------
    responses :

    predictions :

    range_x :
         (Default value = None)
    label :
         (Default value = "")
    do_axes_equal :
         (Default value = True)

    Returns
    -------

    """
    if range_x is None:
        range_x = []
    plt.plot(responses, predictions, "o")
    min_xy = np.min([np.min(responses), np.min(predictions)])
    max_xy = np.max([np.max(responses), np.max(predictions)])
    if not range_x:
        range_x = [(min_xy // 10) * 10, (max_xy // 10) * 10 + 10]
    plt.plot(range_x, range_x)
    x_label = "Measured " + label
    y_label = "Predicted " + label
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if do_axes_equal:
        plt.gca().set_aspect("equal")
    return


def plot_summary_of_fit_small(R2, Q2):
    """Plots a nice graph of R2 and Q2

    Parameters
    ----------
    R2 :

    Q2 :


    Returns
    -------

    """
    my_colors = [
        "green",
        "blue",
        "pink",
        "cyan",
        "red",
        "green",
        "blue",
        "cyan",
        "orange",
        "purple",
    ]
    plt.bar([1, 2], [R2, Q2], color=my_colors)
    plt.grid(True)
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # plt.ylabel('Average Price')
    plt.xticks([1, 2], labels=["R2", "Q2"])
    plt.ylim((0, 1))
    plt.grid(axis="x")
    return


def coeff_plot(coeffs, labels, errors="std", normalise=False):
    """Coefficient plot
    set error to 'std' for standard deviation
    set error to 'p95' for 95th percentile (
    approximated by 2*std)

    Parameters
    ----------
    coeffs :

    labels :

    errors :
         (Default value = "std")
    normalise :
         (Default value = False)

    Returns
    -------

    """
    # get values
    ave_coeffs, error_bars = doenut.calc_ave_coeffs_and_errors(
        coeffs, labels, errors=errors, normalise=normalise
    )
    # plot values
    x_points = [x for x in range(len(ave_coeffs))]
    f = plt.figure()
    f.set_figwidth(16)
    f.set_figheight(9)
    print(f"Input_selector was: {x_points}")
    print(f"Average coefficients are: {ave_coeffs}")
    print(f"Errors are {error_bars}")
    # print(errors)
    print(f"Coefficient labels are: {labels}")
    plt.bar(x_points, ave_coeffs, yerr=error_bars, capsize=20)
    plt.xticks(x_points, labels)
    return


def four_D_contour_plot(
    unscaled_model,
    x_key,
    y_key,
    c_key,
    x_limits,
    y_limits,
    constants,
    n_points,
    my_function,
    fig_label="",
    input_selector=None,
    x_label="",
    y_label="",
    constant_label="",
    z_label="",
    cmap="jet",
    num_of_z_levels=9,
    z_limits=None,
    tidy_subfig_axes=False,
):
    """This could be improved to take any number of data
    1. unscaled_model: the model you just trained
    2. x_key: name in the dataframe for the input to go on the x-axis
    3. y_key: name in the dataframe for the input to go on the y-axis
    4. c_key: name in the dataframe for the input to be the constant for each plot (i.e. equivalents of pyrollidine)
    5. x_limits: limits of the x-axis: min and max time values
    6. y_limits: limits of the y-axis: min and max temperatures
    7. constants: values of pyrollidine to keep constant for the 3 plots
    8. n_points: how many points in the x and y direction to use to build the map
    9. my_function: a little function to add higher order terms if the model requires it
    10. fig_label: label for the overall figure
    11. x_label: label for x-axes
    12. y_label: label for y-axis
    13. constant_label: label for top of subplots
    14: z_label: label for the heatbar
    15: cmap: colourmap for the plot (yes you can change it, do not spend hours playing around with the colourscheme!)
    16: num_of_z_levels: number of levels for the contours. You will want one more than you think you do
    17: z_limits: limits for the yield, i.e. minimum and maximum.

    Parameters
    ----------
    unscaled_model :

    x_key :

    y_key :

    c_key :

    x_limits :

    y_limits :

    constants :

    n_points :

    my_function :

    fig_label :
         (Default value = "")
    input_selector :
         (Default value = None)
    x_label :
         (Default value = "")
    y_label :
         (Default value = "")
    constant_label :
         (Default value = "")
    z_label :
         (Default value = "")
    cmap :
         (Default value = "jet")
    num_of_z_levels :
         (Default value = 9)
    z_limits :
         (Default value = None)
    tidy_subfig_axes :
         (Default value = False)

    Returns
    -------

    """

    if input_selector is None:
        input_selector = []
    if z_limits is None:
        z_limits = []
    X_1, Y_1, Z_1 = doenut.map_chemical_space(
        unscaled_model=unscaled_model,
        x_key=x_key,
        y_key=y_key,
        c_key=c_key,
        x_limits=x_limits,
        y_limits=y_limits,
        constant=constants[0],
        n_points=n_points,
        hook_function=my_function,
    )
    X_2, Y_2, Z_2 = doenut.map_chemical_space(
        unscaled_model=unscaled_model,
        x_key=x_key,
        y_key=y_key,
        c_key=c_key,
        x_limits=x_limits,
        y_limits=y_limits,
        constant=constants[1],
        n_points=n_points,
        hook_function=my_function,
    )
    X_3, Y_3, Z_3 = doenut.map_chemical_space(
        unscaled_model=unscaled_model,
        x_key=x_key,
        y_key=y_key,
        c_key=c_key,
        x_limits=x_limits,
        y_limits=y_limits,
        constant=constants[2],
        n_points=n_points,
        hook_function=my_function,
    )

    if x_label == "":
        x_label = x_key
    if y_label == "":
        y_label = y_key
    if z_label == "":
        z_label = fig_label
    if constant_label == "":
        constant_label = c_key

    if not z_limits:
        z_min = np.min([np.min(Z_1), np.min(Z_2), np.min(Z_3)])
        z_max = np.max([np.max(Z_1), np.max(Z_2), np.max(Z_3)])
    else:
        z_min = z_limits[0]
        z_max = z_limits[1]

    plt.figure(figsize=(20, 12))
    num_of_levels = 9
    levels = np.linspace(z_min, z_max, num_of_z_levels)
    # levels = np.linspace(20, 100, num_of_levels)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    fig.suptitle(fig_label)
    egg = ax1.contourf(X_1, Y_1, Z_1, num_of_levels, levels=levels, cmap=cmap)

    egg1 = ax1.contour(
        X_1, Y_1, Z_1, num_of_levels, levels=levels, colors="black"
    )
    if np.max(levels) > 10:
        plt.clabel(egg1, fontsize=16, inline=1, fmt="%1.0f")
    else:
        plt.clabel(egg1, fontsize=16, inline=1, fmt="%1.2f")
    # egg.xlabel('egg')
    ax2.contourf(X_2, Y_2, Z_2, num_of_levels, levels=levels, cmap=cmap)
    egg2 = ax2.contour(
        X_2, Y_2, Z_2, num_of_levels, levels=levels, colors="black"
    )
    if np.max(levels) > 10:
        plt.clabel(egg2, fontsize=16, inline=1, fmt="%1.0f")
    else:
        plt.clabel(egg2, fontsize=16, inline=1, fmt="%1.2f")
    ax3.contourf(X_3, Y_3, Z_3, num_of_levels, levels=levels, cmap=cmap)
    egg3 = ax3.contour(
        X_3, Y_3, Z_3, num_of_levels, levels=levels, colors="black"
    )
    if np.max(levels) > 10:
        plt.clabel(egg3, fontsize=16, inline=1, fmt="%1.0f")
    else:
        plt.clabel(egg3, fontsize=16, inline=1, fmt="%1.2f")
    # make constant label for subplot title
    ax1.set_title(constant_label + " = " + str(constants[0]))
    ax2.set_title(constant_label + " = " + str(constants[1]))
    ax3.set_title(constant_label + " = " + str(constants[2]))
    # make constant label for subplot title
    ax1.set_xlabel(x_label)
    ax2.set_xlabel(x_label)
    ax3.set_xlabel(x_label)

    ax1.set_ylabel(y_label)

    if tidy_subfig_axes:
        ax2.yaxis.set_visible(False)
        ax3.yaxis.set_visible(False)

        # fig.colorbar()  # ax1.clabel(contours, inline=True, fontsize=12)

    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.95, 0.15, 0.05, 0.7])
    cbar = fig.colorbar(egg, cax=cbar_ax)
    # cbar.set_label(z_label, rotation=270)
    cbar.set_label(z_label, labelpad=0, y=1.10, rotation=0)

    return


def plot_training(R2_over_opt, Q2_over_opt, n_terms_over_opt):
    """Plots optimisation correlation coefficient outcomes
    n_terms_over_opt
    R2_over_opt: list of R2 over optimisation
    Q2_over_opt: list of Q2 over optimisation
    n_terms_over_opt: running number of terms

    Parameters
    ----------
    R2_over_opt :

    Q2_over_opt :

    n_terms_over_opt :


    Returns
    -------

    """
    ax = plt.axes()
    x_data = range(len(R2_over_opt))
    plt.plot(x_data, R2_over_opt)
    plt.plot(x_data, Q2_over_opt)
    # plt.set_xlabels(n_terms_over_opt)
    ax.set_xticks(x_data)
    if not n_terms_over_opt == []:
        ax.set_xticklabels(n_terms_over_opt)
    plt.legend(["R$^2$", "Q$^2$"])
    plt.ylim([0, 1])
    plt.plot([x_data[0], x_data[-1]], [0.5, 0.5], "-.")
    plt.xlabel("Number of terms")
    plt.ylabel("Correlation coefficient")
    return ax


def plot_design_cube(
    design,
    factors,
    ax=None,
    title=None,
    label_runs=True,
    colour="tab:blue",
    coded=False,
    show_unused_corners=True,
):
    """Draw a three-factor design as points on a cube.

    The cube's eight corners are every combination of low and high for the
    three factors. Runs in the design are drawn as filled points; corners
    the design leaves out (as in a fractional factorial) are drawn hollow.
    Centre points are drawn as an orange square in the middle, with how
    many there are. Axial runs (one factor away from its centre, as in a
    central composite design) are purple, joined to the centre by dashed
    lines. Replicated runs show all their run numbers.

    Parameters
    ----------
    design : pd.DataFrame
        The design, e.g. from
        :func:`doenut.design.full_factorial`.
    factors : dict
        The three factors as ``{name: [low, high]}``, the same dictionary
        used to make the design. Their order sets the x, y and z axes.
    ax : matplotlib 3D axes, optional
        Axes to draw on. If not given, a new figure is made.
    title : str, optional
        Title for the plot.
    label_runs : bool, optional
        Whether to label each run with its standard order number, by
        default True.
    colour : str, optional
        Colour of the design points.
    coded : bool, optional
        Set to True if the design is in coded units (-1, 0, +1).
    show_unused_corners : bool, optional
        Whether to draw the corners the design leaves out as hollow points,
        by default True.

    Returns
    -------
    matplotlib 3D axes
        The axes the cube was drawn on.
    """
    import itertools
    import doenut.design

    if len(factors) != 3:
        raise ValueError("A cube plot needs exactly three factors")
    names = list(factors.keys())
    ranges = doenut.design.factor_ranges(factors)
    if coded:
        coded_design = design[names].astype(float)
    else:
        coded_design = doenut.design.real_to_coded(design[names], factors)

    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(projection="3d")

    # cube edges
    for a, b in itertools.combinations(
        itertools.product([-1, 1], repeat=3), 2
    ):
        if sum(x != y for x, y in zip(a, b)) == 1:
            ax.plot(*zip(a, b), color="0.6", linewidth=1, zorder=1)

    corners = np.array(list(itertools.product([-1, 1], repeat=3)), dtype=float)
    rounded = np.round(coded_design.to_numpy(), 9)
    runs = {}
    for idx, row in zip(coded_design.index, rounded):
        runs.setdefault(tuple(row), []).append(idx)

    # axial ("star") runs: dashed line from the centre
    for point in runs:
        if sum(v != 0 for v in point) == 1:
            ax.plot(*zip((0, 0, 0), point), color="0.5", linestyle="--",
                    linewidth=1, zorder=1)

    used = [tuple(c) in runs for c in corners]
    unused = corners[[not u for u in used]]
    if len(unused) and show_unused_corners:
        ax.scatter(
            *unused.T, s=60, facecolors="white", edgecolors="0.5",
            depthshade=False, zorder=2,
        )
    for point, idxs in runs.items():
        is_centre = all(v == 0 for v in point)
        is_axial = sum(v != 0 for v in point) == 1
        ax.scatter(
            *[[v] for v in point],
            s=110 if is_centre else 90,
            marker="s" if is_centre else "o",
            color="tab:orange" if is_centre else (
                "tab:purple" if is_axial else colour),
            edgecolors="black", depthshade=False, zorder=3,
        )
        if label_runs:
            if is_centre:
                # below the centre point, clear of the corner labels
                ax.text(
                    0, 0, -0.15, f"centre ×{len(idxs)}", fontsize=9,
                    ha="center", va="top", zorder=4,
                )
            else:
                # just above the point
                text = ",".join(str(i) for i in sorted(idxs))
                ax.text(
                    point[0], point[1], point[2] + 0.13, text, fontsize=9,
                    ha="center", va="bottom", zorder=4,
                )

    ticks = [-1, 0, 1]
    for name, setter, label_setter in zip(
        names,
        (ax.set_xticks, ax.set_yticks, ax.set_zticks),
        (ax.set_xticklabels, ax.set_yticklabels, ax.set_zticklabels),
    ):
        low, high = ranges[name]
        setter(ticks)
        label_setter([f"{v:g}" for v in (low, (low + high) / 2, high)])
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_zlabel(names[2])
    lim = max(1.3, float(np.abs(rounded).max()) + 0.3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect(None, zoom=0.85)
    if title:
        ax.set_title(title)
    return ax


def plot_design_square(
    design,
    factors,
    ax=None,
    title=None,
    label_runs=True,
    colour="tab:blue",
    coded=False,
):
    """Draw a two-factor design as points on a square.

    The square marks the low and high of each factor. Runs outside it (such
    as the axial runs of a circumscribed central composite design) are
    drawn where they fall, in purple, joined to the centre by dashed lines.
    Centre points are an orange square with how many there are.

    Parameters
    ----------
    design : pd.DataFrame
        The design, e.g. from :func:`doenut.design.central_composite`.
    factors : dict
        The two factors as ``{name: [low, high]}``. Their order sets the x
        and y axes.
    ax : matplotlib axes, optional
        Axes to draw on. If not given, a new figure is made.
    title : str, optional
        Title for the plot.
    label_runs : bool, optional
        Whether to label each run with its standard order number.
    colour : str, optional
        Colour of the design points.
    coded : bool, optional
        Set to True if the design is in coded units.

    Returns
    -------
    matplotlib axes
        The axes the square was drawn on.
    """
    import doenut.design

    if len(factors) != 2:
        raise ValueError("A square plot needs exactly two factors")
    names = list(factors.keys())
    ranges = doenut.design.factor_ranges(factors)
    if coded:
        coded_design = design[names].astype(float)
    else:
        coded_design = doenut.design.real_to_coded(design[names], factors)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4.5))

    ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color="0.6", zorder=1)
    runs = {}
    rounded = np.round(coded_design.to_numpy(), 9)
    for idx, row in zip(coded_design.index, rounded):
        runs.setdefault(tuple(row), []).append(idx)
    lim = max(1.3, float(np.abs(rounded).max()) + 0.3)
    for point in runs:
        if sum(v != 0 for v in point) == 1:
            ax.plot(*zip((0, 0), point), color="0.5", linestyle="--",
                    linewidth=1, zorder=1)
    for point, idxs in runs.items():
        is_centre = all(v == 0 for v in point)
        is_axial = sum(v != 0 for v in point) == 1
        ax.scatter(
            *point, s=110 if is_centre else 90,
            marker="s" if is_centre else "o",
            color="tab:orange" if is_centre else (
                "tab:purple" if is_axial else colour),
            edgecolors="black", zorder=3,
        )
        if label_runs:
            if is_centre:
                text = f"centre ×{len(idxs)}"
                ax.annotate(text, point, xytext=(0, -14),
                            textcoords="offset points", ha="center",
                            va="top", fontsize=9)
            else:
                text = ",".join(str(i) for i in sorted(idxs))
                ax.annotate(text, point, xytext=(0, 9),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=9)
    ticks = [-1, 0, 1]
    for name, setter, label_setter in zip(
        names, (ax.set_xticks, ax.set_yticks),
        (ax.set_xticklabels, ax.set_yticklabels),
    ):
        low, high = ranges[name]
        setter(ticks)
        label_setter([f"{v:g}" for v in (low, (low + high) / 2, high)])
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    return ax


def plot_alias_matrix(alias, ax=None, title=None, annotate=None):
    """Draw an alias matrix as a grid of coloured cells.

    Each cell shows how much a main effect (row) is biased by a term left
    out of the model (column): white is 0 (clear), dark red is +1 and dark
    blue is -1 (fully aliased), pale colours are partial aliasing.

    Parameters
    ----------
    alias : pd.DataFrame
        From :func:`doenut.design.alias_matrix`.
    ax : matplotlib axes, optional
        Axes to draw on. If not given, a new figure is made.
    title : str, optional
        Title for the plot.
    annotate : bool, optional
        Write the value in each non-zero cell. By default, only when the
        grid is small enough to read.

    Returns
    -------
    matplotlib axes
        The axes the grid was drawn on.
    """
    values = alias.to_numpy(dtype=float)
    if ax is None:
        width = max(4.0, 0.45 * values.shape[1] + 1.5)
        _, ax = plt.subplots(figsize=(width, 0.45 * values.shape[0] + 1.5))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(values.shape[1]))
    ax.set_xticklabels(alias.columns, rotation=90)
    ax.set_yticks(range(values.shape[0]))
    ax.set_yticklabels(alias.index)
    ax.set_xticks(np.arange(-0.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0]), minor=True)
    ax.grid(which="minor", color="0.85", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    if annotate is None:
        annotate = values.size <= 200
    if annotate:
        for (i, j), v in np.ndenumerate(values):
            if v != 0:
                text = f"{v:+.2f}".rstrip("0").rstrip(".")
                ax.text(j, i, text, ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    ax.set_xlabel("Terms left out of the model")
    ax.set_ylabel("Main effect")
    if title:
        ax.set_title(title)
    plt.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Aliasing")
    return ax


def ternary_xy(points, total=1.0):
    """Turn three-component blends into x, y positions on a triangle.

    The first component is the top corner, the second bottom left and the
    third bottom right. ``points`` is an array (or DataFrame) with three
    columns that add up to ``total``.
    """
    p = np.asarray(points, dtype=float) / total
    x = p[:, 0] * 0.5 + p[:, 2] * 1.0
    y = p[:, 0] * np.sqrt(3) / 2
    return x, y


def _draw_triangle(ax, names, gridlines=True):
    corners = np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    ax.plot(corners[:, 0], corners[:, 1], color="0.3", lw=1.2, zorder=1)
    if gridlines:
        for f in np.arange(0.2, 1.0, 0.2):
            for k in range(3):
                # line where component k equals f
                a = np.zeros(3)
                b = np.zeros(3)
                a[k] = b[k] = f
                a[(k + 1) % 3] = 1 - f
                b[(k + 2) % 3] = 1 - f
                xs, ys = ternary_xy(np.array([a, b]))
                ax.plot(xs, ys, color="0.88", lw=0.8, zorder=0)
    offsets = [(0, 0.04, "center", "bottom"), (-0.03, -0.03, "right", "top"),
               (0.03, -0.03, "left", "top")]
    for (x, y), name, (dx, dy, ha, va) in zip(corners[:3], names, offsets):
        ax.text(x + dx, y + dy, str(name), ha=ha, va=va, fontsize=11)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.1, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_mixture_design(
    design,
    components,
    ax=None,
    title=None,
    label_runs=True,
    colour="tab:blue",
    region=None,
    total=1.0,
):
    """Draw a three-component mixture design on a triangle (ternary plot).

    Each corner of the triangle is a pure component and each point inside
    is a blend: the closer a point is to a corner, the more of that
    component it has. Repeated blends are drawn once and labelled with all
    their run numbers.

    Parameters
    ----------
    design : pd.DataFrame
        The design, e.g. from :func:`doenut.design.simplex_lattice`.
    components : list
        The three component columns. The first is the top corner.
    ax : matplotlib axes, optional
        Axes to draw on. If not given, a new figure is made.
    title : str, optional
        Title for the plot.
    label_runs : bool, optional
        Whether to label each blend with its standard order number.
    colour : str, optional
        Colour of the design points.
    region : dict, optional
        ``{name: [lower, upper]}`` bounds of a constrained mixture. The
        allowed region is shaded.
    total : float, optional
        What the components add up to, by default 1.

    Returns
    -------
    matplotlib axes
        The axes the triangle was drawn on.
    """
    import doenut.design

    components = list(components)
    if len(components) != 3:
        raise ValueError("A ternary plot needs exactly three components")
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    _draw_triangle(ax, components)
    if region is not None:
        corners = doenut.design.mixture_vertices(
            {c: region[c] for c in components}, total
        )
        xs, ys = ternary_xy(corners[components].to_numpy(), total)
        order = np.argsort(np.arctan2(ys - ys.mean(), xs - xs.mean()))
        ax.fill(xs[order], ys[order], color=colour, alpha=0.12, zorder=0)
        ax.plot(np.append(xs[order], xs[order][0]),
                np.append(ys[order], ys[order][0]), color=colour, lw=1, alpha=0.6)
    runs = {}
    values = np.round(design[components].to_numpy(dtype=float), 9)
    for idx, row in zip(design.index, values):
        runs.setdefault(tuple(row), []).append(idx)
    points = np.array(list(runs.keys()))
    xs, ys = ternary_xy(points, total)
    ax.scatter(xs, ys, s=70, color=colour, edgecolor="black", zorder=3)
    if label_runs:
        for x, y, idxs in zip(xs, ys, runs.values()):
            ax.annotate(",".join(str(i) for i in sorted(idxs)), (x, y),
                        textcoords="offset points", xytext=(6, 5), fontsize=8)
    if title:
        ax.set_title(title)
    return ax
