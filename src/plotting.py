import matplotlib.pyplot as plt
import numpy as np
from misc import ensure_path
from objectives import Obj
# ===================== Plotting ======================================================
MEASURES = list(Obj)

def plot_solution(pts, indices, ax):
    n, d = pts.shape
    in_sol = np.zeros(n, dtype=bool)
    in_sol[indices] = True

    marked = pts[in_sol]
    hidden = pts[np.logical_not(in_sol)]

    ms = [marked[:, i] for i in range(d)]
    hs = [hidden[:, i] for i in range(d)]

    ax.scatter(*hs, color="gray", alpha=0.3, s=20)
    ax.scatter(*ms, color="blue", s=25)

    xmin, xmax = np.min(pts[:, 0]), np.max(pts[:, 0])
    ymin, ymax = np.min(pts[:, 1]), np.max(pts[:, 1])

    xd = xmax - xmin
    yd = ymax - ymin

    ax.set_xlim(xmin - 0.05 * xd, xmax + 0.05 * xd)
    ax.set_ylim(ymin - 0.05 * yd, ymax + 0.05 * yd)

    ax.set_aspect("equal", adjustable="box")
    return ax


def plot_solution_3d(pts, indices, ax):
    n, d = pts.shape
    in_sol = np.zeros(n, dtype=bool)
    in_sol[indices] = True

    marked = pts[in_sol]
    hidden = pts[np.logical_not(in_sol)]

    ms = [marked[:, i] for i in range(d)]
    hs = [hidden[:, i] for i in range(d)]

    ax.scatter(*hs, color="gray", alpha=0.3, s=20)
    ax.scatter(*ms, color="blue", s=25)

    xmin, xmax = np.min(pts[:, 0]), np.max(pts[:, 0])
    ymin, ymax = np.min(pts[:, 1]), np.max(pts[:, 1])
    zmin, zmax = np.min(pts[:, 2]), np.max(pts[:, 2])

    xd = xmax - xmin
    yd = ymax - ymin
    zd = zmax - zmin

    ax.set_xlim(xmin - 0.05 * xd, xmax + 0.05 * xd)
    ax.set_ylim(ymin - 0.05 * yd, ymax + 0.05 * yd)
    ax.set_zlim(zmin - 0.05 * zd, zmax + 0.05 * zd)

    ax.set_aspect("equal", adjustable="box")
    return ax


def create_selected_plot(pts, data_name, idxs, titles, main_title=None, save_name=None):
    (n, d) = pts.shape

    subplot_kw = {"projection": "3d"} if d == 3 else {}
    fig, axs = plt.subplots(1, 4, figsize=(12, 10), subplot_kw=subplot_kw)
    axs = axs.ravel()

    main_ax = axs[0]
    plot_solution(pts, np.arange(len(pts)), main_ax)
    main_ax.set_title(f"{data_name}-Pareto Front")

    axs = axs[1:]
    if d == 2:
        axs = [plot_solution(pts, idx, ax) for idx, ax in zip(idxs, axs)]
    elif d == 3:
        axs = [plot_solution_3d(pts, idx, ax) for idx, ax in zip(idxs, axs)]

    # Plot each subset in its own subplot
    for title, ax in zip(titles, axs):
        ax.set_title(title)

    plt.tight_layout()

    if save_name is None:
        plt.show()
    else:
        ensure_path(save_name)
        plt.savefig(save_name)

    plt.close()


def plot_outcomes_visual(df_data, df_instance, instance, k, save_name=None):
    pts = df_instance.loc[instance, "pts"]

    df_experiment = df_data.loc[(df_data["instance"] == instance) & (df_data["k"] == k)]
    solutions_dict = dict(zip(df_experiment["objective"], df_experiment["solution"])) 
    objectives = ["uniformity", "coverage", "dir_coverage"]
    solutions = [solutions_dict[o] for o in objectives]

    create_selected_plot(
        pts=pts,
        data_name=instance,
        idxs=solutions,
        titles=objectives,
        main_title=f"{instance} plot for {k} points",
        save_name=save_name,
    )


def objective_comparison_plot(
    df_data,
    instance,
    max_hv,
    save_name=None,
):
    compare_objectives = [
        "uniformity",
        "coverage",
        "dir_coverage",
        "hv",
        "avgobjsum",
    ]
    names = [
        "Uniformity",
        "Coverage",
        "Dir. Coverage",
        "Hypervolume",
        "Avg. Sum Objective"
    ]
    optimize = ["max", "min", "min", "max", "max", "max"]
    kslist = []
    results = {}

    for obj in MEASURES:
        df_experiment = df_data.loc[
            (df_data["instance"] == instance) & (df_data["objective"] == str(obj))
        ]
        df_experiment = df_experiment.sort_values(by="k")
        ks = list(df_experiment["k"])
        kslist.append(ks)

        obj_evaluations = {
            obj: list(df_experiment[f"{obj}_eval"]) for obj in compare_objectives
        }
        results[obj] = obj_evaluations

    fig, axes = plt.subplots(
        len(compare_objectives),
        2,
        figsize=(12, 2.5 * len(compare_objectives)),
        squeeze=False,
    )
    axes_left = axes[:, 0]
    axes_mid = axes[:, 1]

    # Absolute plots
    for ax, compare_obj, name in zip(axes_left, compare_objectives, names):
        for plot_obj in MEASURES:
            values = results[plot_obj][compare_obj]
            ax.plot(ks, values, label=str(plot_obj))
        ax.set_ylabel(name)

    # Relative plots
    for ax, opt, compare_obj in zip(axes_mid, optimize, compare_objectives):
        all_values = np.stack(
            [results[plot_obj][compare_obj] for plot_obj in MEASURES]
        )
        row_max = np.max(all_values, axis=0)
        row_min = np.min(all_values, axis=0)
        if opt == "max":
            factor = row_max
        if opt == "min":
            factor = row_min
        all_values = all_values / factor

        for plot_obj, values in zip(MEASURES, all_values):
            ax.plot(ks, values, label=str(plot_obj))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left')

    if save_name is None:
        plt.show()
    else:
        ensure_path(save_name)
        plt.savefig(save_name)

    plt.close()
