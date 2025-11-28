# Supplementary material for "Picking a Representative Set of Solutions in Multiobjective Optimization: Axioms, Algorithms, and Experiments"

## Data

We include two sets of precomputed tabular data:

- `instances.csv`: Every row describes one test instance from our considered datasets. Columns:
    - `instance`: The name of the instance.
    - `pts`: The pareto front as a set of points.
    - `hv`: Total hypervolume of all points of the instance (with reference point 0).
- `data.csv`: Every row contains information about an optimal slate $S \in \mathcal{S}(I, A, k)$. Columns:
    - `instance`: The name of the considered instance.
    - `objective`: Which objective was optimized, either `uniformity`, `coverage`, or `dir_coverage`.
    - `solution`: The indices of the selected points in an optimal slate.
    - `avgobjsum_eval`: The average sum of objectives of points in the slate.
    - `maxobjsum_eval`: The maximum sum of objectives of points in the slate.
    - `uniformity_eval`: The uniformity value of the slate.
    - `coverage_eval`: The coverage value of the slate.
    - `dir_coverage_eval`: The directed coverage value of the slate.

## Figures 
We include a set of precomputed figures in `figures`. In `{instance}_{k}_visual.pdf` we draw a scatterplot of optimal slates of size `k` under each measure for `instance`.

`{instance}_all.pdf` compares the performance of slates for each $k$ (up to half the total number of points) under each performance measure.
In the left column we compare the values achieved by optimal slates for each $k$ without rescaling.
In the right column we plot the same values, but rescale them such that the optimal value (whether this is maximal or minimal depends on the considered measures) is scaled to $1$ for each $k$.


## Scripts

The code to generate above mentioned data and figures is included.

### Dependencies

- A working installation of `uv` [https://github.com/astral-sh/uv](https://github.com/astral-sh/uv).
- A working gurobi installation to solve ILPs.

### Running the script

`pruning.py` is the script used to generate the data and figures.
From the project directory call `uv run src/pruning.py --fig-save-path {path_to_figure_folder} --data-save-path {path_to_data_folder}`, to create the data and figures at the given locations.
Other optional arguments:
- ` --workers {n_workers}` to speed up computations by running up to `n_workers` copies of gurobi simultaneously.
- ` --load` to load the data from `path_to_data_folder` instead of calculating it from scratch.

# picking_representative_moo
