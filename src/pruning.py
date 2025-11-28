from concurrent.futures import ProcessPoolExecutor, as_completed
from objectives import Obj

from pathlib import Path

import numpy as np

from plotting import objective_comparison_plot, plot_outcomes_visual
from misc import ensure_path

from pymoo.indicators.hv import HV
from pymoo.problems import get_problem

import pandas as pd
import logging

import argparse
import gurobipy as gp

import json
##### SET UP LOGGING
ensure_path(Path("logs/"))
global_logger = logging.getLogger("basic")
global_logger.setLevel(logging.DEBUG)  # Set level to capture all messages

# Create a file handler
file_handler = logging.FileHandler("logs/experiments.log")
file_handler.setLevel(logging.DEBUG)

# Create a formatter and set it for the handler
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)

# Add the handler to the global_logger
global_logger.addHandler(file_handler)
#####

INSTANCES_PGMORL = [
    "PGMORL-" + s
    for s in [
        "Ant-v2",
        "HalfCheetah-v2",
        "Hopper-v2",
        "Humanoid-v2",
        "Swimmer-v2",
        "Walker2d-v2",
    ]
]
INSTANCES_ZDT = [f"zdt{i}" for i in range(1, 7)]
INSTANCES_DTLZ = [f"dtlz{i}" for i in range(1, 8)]

MEASURES = [Obj.UNIFORMITY, Obj.COVERAGE, Obj.DIR_COVERAGE]

INSTANCES_2D = INSTANCES_ZDT + ["osy", "tnk"] + INSTANCES_PGMORL
INSTANCES_3D = INSTANCES_DTLZ

ALL_INSTANCES = INSTANCES_ZDT + INSTANCES_DTLZ + INSTANCES_PGMORL

FIG_SAVE_PATH = "results/plots/"
DATA_SAVE_PATH = "results/data/"

gen = np.random.default_rng(seed=12345)


def get_instance_pts(s, prune=True):
    if s.startswith("PGMORL-"):
        r = s.strip("PGMORL-")
        pts = np.loadtxt(f"./pgmorl/{s}.txt", delimiter=",")
    else:
        pts = get_problem(s).pareto_front()
        pts = -pts
        pts = pts - np.min(pts, axis=0)
    (n, d) = pts.shape
    if prune and n > 200:
        pts = pts[gen.choice(n, size=200, replace=False)]
    return pts


def read_problem(instance, df_instance):
    return df_instance.at[instance, "pts"]



def save_dataframe_with_arrays_to_csv(df, path):
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].apply(lambda x: isinstance(x, np.ndarray)).any():
            df_encoded[col] = df_encoded[col].apply(lambda x: json.dumps(x.tolist()) if isinstance(x, np.ndarray) else x)
    df_encoded.to_csv(path, index=False)


def load_dataframe_with_arrays_from_csv(path, array_columns):
    df = pd.read_csv(path)
    for col in array_columns:
        df[col] = df[col].apply(lambda x: np.array(json.loads(x)) if pd.notna(x) else x)
    return df


def create_some_records(val, logger=None):
    if logger is None:
        logger = global_logger
    env = gp.Env()
    (instance, instance_pts, objective, ks) = val
    (n, d) = instance_pts.shape

    records = []

    ref_point = np.max(-instance_pts, axis=0)
    hvf = HV(ref_point=ref_point)

    for k in ks:
        logger.info(f"Calculating: {instance}, {k}, {objective}")
        solution_idx, _ = objective.optimize(instance_pts, k, env)
        solution_pts = instance_pts[solution_idx]
        sum_each = solution_pts.sum(axis=1)

        record = {
            "instance": instance,
            "objective": str(objective),
            "k": k,
            "solution": solution_idx,
            "hv_eval": hvf(-solution_pts),
            "avgobjsum_eval": np.average(sum_each),
            "maxobjsum_eval": np.max(sum_each),
        }

        # Calculate the selected points

        for o_eval in MEASURES:
            record[f"{o_eval}_eval"] = o_eval.evaluate(solution_idx, instance_pts)

        records.append(record)
    logger.info(
        f"===========Finished batch: {instance}, {ks}, {objective} =============================="
    )

    return records




def setup_logger(name):
    logger = logging.getLogger(f"basic.{name}")
    logger.setLevel(logging.DEBUG)

    # Avoid adding multiple file handlers
    if not any(
        isinstance(h, logging.FileHandler)
        and h.baseFilename.endswith(f"logs/{name}.log")
        for h in logger.handlers
    ):
        # File handler specific to this logger
        file_handler = logging.FileHandler(f"logs/{name}.log", mode="w")
        file_handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(name)s] %(message)s")
        )
        logger.addHandler(file_handler)

    logger.propagate = True  # Let messages also bubble up to parent
    return logger


def batch_array(arr, batch_size):
    if arr.ndim != 1:
        raise ValueError("Only 1D arrays are supported.")
    return [arr[i : i + batch_size] for i in range(0, len(arr), batch_size)]


def create_data_multi(data_save_path=DATA_SAVE_PATH, max_workers=1):
    ensure_path(data_save_path)
    instances = INSTANCES_2D + INSTANCES_3D
    df_instances = []
    df_data = []
    batch_size = 10

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for instance in instances:
            instance_pts = get_instance_pts(instance)
            instance_logger = setup_logger(instance)
            (n, d) = instance_pts.shape

            # calculate hv
            ref_point = np.max(-instance_pts, axis=0)
            hvf = HV(ref_point=ref_point)
            hv = hvf(-instance_pts)

            df_instances.append({"instance": instance, "pts": instance_pts, "hv": hv})
            for objective in MEASURES:
                for ks in batch_array(np.arange(1, n // 2 + 1), batch_size):
                    futures.append(
                        executor.submit(
                            create_some_records,
                            (instance, instance_pts, objective, ks),
                            logger=instance_logger,
                        )
                    )

        global_logger.info("Saving Instance Dataframe")
        df_instance = pd.DataFrame(df_instances)
        save_dataframe_with_arrays_to_csv(df_instance, data_save_path / "instances.csv")

        for future in as_completed(futures):
            results.extend(future.result())

    df_data = results
    global_logger.info("All calculations completed.")
    global_logger.info("Saving Results Dataframe")
    df_data = pd.DataFrame(df_data)
    save_dataframe_with_arrays_to_csv(df_data, data_save_path / "data.csv")
    return df_data, df_instance


def load_data(data_path):
    df_data_path = data_path / "data.csv"
    df_instance_path = data_path / "instances.csv"
    df_data = load_dataframe_with_arrays_from_csv(df_data_path, ["solution"])
    df_instance = load_dataframe_with_arrays_from_csv(df_instance_path, ["pts"])
    return df_data, df_instance


def create_plots(df_data, df_instance, fig_save_path=FIG_SAVE_PATH):
    # Create visual plots demonstrating which points were selected
    plot_ks = [1, 5, 10, 25]
    instances = INSTANCES_2D + INSTANCES_3D

    ensure_path(fig_save_path)

    global_logger.info("Creating Plots")
    for instance in INSTANCES_2D:
        for k in plot_ks:
            global_logger.info(
                f"Creating 2d visual plot for {instance} with {k} points"
            )
            try:
                plot_outcomes_visual(
                    df_data,
                    df_instance,
                    instance,
                    k,
                    save_name=fig_save_path
                    / f"{instance}/"
                    / f"{instance}_{k}_visual.pdf",
                )
            except Exception as e:
                global_logger.info(
                    f"ERROR {e} when creating 2d visual plot for {instance} with {k} points"
                )
                raise e
    global_logger.info("Completed creating 2d plots")

    for instance in instances:
        max_hv = df_instance.loc[instance, "hv"]
        global_logger.info(f"Creating large comparison plot for {instance}")
        objective_comparison_plot(
            df_data,
            instance,
            max_hv,
            save_name=fig_save_path / f"{instance}" / f"{instance}_all.pdf",
        )
    global_logger.info("Completed creating comparison plots")

    for instance in INSTANCES_3D:
        for k in plot_ks:
            global_logger.info(
                f"Creating 3d visual plot for {instance} with {k} points"
            )
            plot_outcomes_visual(
                df_data,
                df_instance,
                instance,
                k,
                save_name=fig_save_path / f"{instance}" / f"{instance}_{k}_visual.pdf",
            )
    global_logger.info("Completed creating 3d plots")




def main():
    parser = argparse.ArgumentParser(
        description="Parse save paths for data and figures."
    )
    parser.add_argument(
        "--data-save-path", type=str, required=True, help="Path to save data"
    )
    parser.add_argument(
        "--fig-save-path", type=str, required=True, help="Path to save figures"
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Number of simultaneous gurobi instances to start",
        default=1,
    )

    parser.add_argument(
        "--load", action="store_true", help="Load existing data instead of recalculating it"
    )

    args = parser.parse_args()

    data_path = Path(args.data_save_path)
    fig_path = Path(args.fig_save_path)
    workers = args.workers

    load_cached_data = args.load

    # Work with the paths
    global_logger.info(f"Data will be saved to: {data_path}")
    global_logger.info(f"Figures will be saved to: {fig_path}")

    if load_cached_data:
        df_data, df_instance = load_data(data_path)
    else:
        df_data, df_instance = create_data_multi(data_path, max_workers=workers)
    df_instance.set_index("instance", inplace=True)

    create_plots(df_data, df_instance, fig_save_path=fig_path)

if __name__ == "__main__":
    main()
