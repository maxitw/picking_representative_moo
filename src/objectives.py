import gurobipy as gp
from gurobipy import GRB
import numpy as np
import enum

class Obj(enum.Enum):
    UNIFORMITY = 0
    COVERAGE = 1
    DIR_COVERAGE = 2

    def optimizer(self):
        match self:
            case Obj.UNIFORMITY:
                f = optimize_uniformity
            case Obj.COVERAGE:
                f = optimize_coverage
            case Obj.DIR_COVERAGE:
                f = optimize_dir_coverage
        return f

    def optimize(self, pts, k, env=None):
        return self.optimizer()(pts, k, env=env)

    def evaluator(self):
        match self:
            case Obj.UNIFORMITY:
                f = evaluate_uniformity
            case Obj.COVERAGE:
                f = evaluate_coverage
            case Obj.DIR_COVERAGE:
                f = evaluate_dir_coverage
        return f

    def model_fun(self):
        match self:
            case Obj.UNIFORMITY:
                f = uniformity_model
            case Obj.COVERAGE:
                f = coverage_model
            case Obj.DIR_COVERAGE:
                f = dir_coverage_model
        return f

    def evaluate(self, selected, all):
        return self.evaluator()(selected, all)

    def __str__(self):
        match self:
            case Obj.UNIFORMITY:
                s = "uniformity"
            case Obj.COVERAGE:
                s = "coverage"
            case Obj.DIR_COVERAGE:
                s = "dir_coverage"
        return s


# Distance functions
def manhattan_distances(pts, to=None):
    if to is None:
        to = pts

    ds = np.abs(pts[None, :, :] - to[:, None, :])
    ds = np.sum(ds, axis=2).T
    return ds

def directed_distances(pts, to=None):
    if to is None:
        to = pts

    ds = np.maximum(0, (pts[None, :, :] - to[:, None, :]))
    ds = np.sum(ds, axis=2).T
    return ds

def evaluate_uniformity(selected, all):
    if len(selected) <= 1:
        return float("inf")

    distances = manhattan_distances(all[selected])
    n, _ = distances.shape

    inds = ~np.eye(n, dtype=bool)
    return distances[inds].min()


def evaluate_coverage(selected, all):
    distances = manhattan_distances(all, all[selected])
    return distances.min(axis=1).max()

def evaluate_dir_coverage(selected, all):
    distances = directed_distances(all, all[selected])
    return distances.min(axis=1).max()

def pw_indices(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def uniformity_model(pts, k, env=None):
    n, dim = pts.shape
    model = gp.Model(env=env)

    d_mat = manhattan_distances(pts)
    d_inds = pw_indices(n)
    #print(len(d_inds))

    M = np.max(d_mat)

    xs = model.addVars(n, vtype=GRB.BINARY, name="xs")
    ds = model.addVars(d_inds, vtype=GRB.BINARY)
    minv = model.addVar(vtype=GRB.CONTINUOUS)

    model.addConstr(xs.sum() == k, name="num_selected")
    model.addConstrs(ds[i, j] == gp.and_(xs[i], xs[j]) for (i, j) in d_inds)
    model.addConstrs(
        minv <= ds[i, j] * d_mat[i, j] + (1 - ds[i, j]) * M for (i, j) in d_inds
    )

    model.setObjective(minv, GRB.MAXIMIZE)
    return model


def optimize_uniformity(pts, k, env=None):
    model = uniformity_model(pts, k, env=env)
    model.optimize()

    n, _ = pts.shape
    xs = [model.getVarByName(f"xs[{i}]") for i in range(n)]
    # Print the optimal objective value
    if model.status == GRB.OPTIMAL:
        solution = np.array([i for i in range(n) if xs[i].x])
        return solution, model.objVal
    else:
        raise Exception("Unable to optimize!")



def coverage_model(pts, k, env=None):
    n, dim = pts.shape
    model = gp.Model(env=env)

    d_mat = manhattan_distances(pts)
    d_inds = [(i, j) for i in range(n) for j in range(n)]

    xs = model.addVars(n, vtype=GRB.BINARY, name="xs")
    x_pairs = model.addVars(d_inds, vtype=GRB.BINARY)

    model.addConstr(xs.sum() == k, name="num_selected")
    for i in range(n):
        model.addConstr(sum(x_pairs[i, j] for j in range(n)) == 1)

    model.addConstrs(
        x_pairs[i, j] <= xs[j] for (i, j) in d_inds
    )  # only assign i to j, if j is selected

    maxv = model.addVar(vtype=GRB.CONTINUOUS)
    model.addConstrs(maxv >= x_pairs[i, j] * d_mat[i, j] for (i, j) in d_inds)

    model.setObjective(maxv, GRB.MINIMIZE)
    return model


def optimize_coverage(pts, k, env=None):
    model = coverage_model(pts, k, env=env)
    model.optimize()

    n, _ = pts.shape
    xs = [model.getVarByName(f"xs[{i}]") for i in range(n) ]
    # Print the optimal objective value
    if model.status == GRB.OPTIMAL:
        solution = np.array([i for i in range(n) if xs[i].x])
        return solution, model.objVal
    else:
        raise Exception("Unable to optimize!")

def dir_coverage_model(pts, k, env=None):
    n, dim = pts.shape
    model = gp.Model(env=env)

    d_mat = directed_distances(pts)
    d_inds = [(i, j) for i in range(n) for j in range(n)]

    xs = model.addVars(n, vtype=GRB.BINARY, name="xs")
    x_pairs = model.addVars(d_inds, vtype=GRB.BINARY)

    model.addConstr(xs.sum() == k, name="num_selected")
    for i in range(n):
        model.addConstr(sum(x_pairs[i, j] for j in range(n)) == 1)

    model.addConstrs(
        x_pairs[i, j] <= xs[j] for (i, j) in d_inds
    )  # only assign i to j, if j is selected

    maxv = model.addVar(vtype=GRB.CONTINUOUS)
    model.addConstrs(maxv >= x_pairs[i, j] * d_mat[i, j] for (i, j) in d_inds)

    model.setObjective(maxv, GRB.MINIMIZE)
    return model

def optimize_dir_coverage(pts, k, env=None):
    model = dir_coverage_model(pts, k, env)
    model.optimize()

    n, _ = pts.shape
    xs = [model.getVarByName(f"xs[{i}]") for i in range(n) ]
    # Print the optimal objective value
    if model.status == GRB.OPTIMAL:
        solution = np.array([i for i in range(n) if xs[i].x])
        return solution, model.objVal
    else:
        raise Exception("Unable to optimize!")

def optimize_obj(pts, ks, obj, env=None):
    n, _ = pts.shape
    model = obj.model_fun()(pts, 0, env=env)
    model.optimize()
    solutions, values = optimize_model_for(n, model, ks)
    return solutions, values

def optimize_model_for(n, model, ks):
    solutions = []
    values = []

    xs = [model.getVarByName(f"xs[{i}]") for i in range(n) ]
    num_constr = model.getConstrByName("num_selected")
    for k in ks:
        num_constr.rhs = k
        model.optimize()
        # Print the optimal objective value
        if model.status == GRB.OPTIMAL:
            solution = np.array([i for i in range(n) if xs[i].x])
            solutions.append(solution)
            values.append(model.objVal)
        else:
            raise Exception("Unable to optimize!")

    return np.array(solutions, dtype=object), np.array(values, dtype=np.float64)
