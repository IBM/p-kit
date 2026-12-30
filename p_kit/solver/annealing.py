import numpy as np
from joblib import Parallel, delayed

def constant(solver, _run):
    return solver.i0

def linear(solver, run):
    return (0 - solver.i0) / solver.Nt * (run - 1) + solver.i0

def execute(solver, circuit, annealing, n_shots, n_last_samples=50, n_jobs=-1):
    def job(seed):
        shot_solver = solver.copy()
        # copy() keeps the seed, so without this every shot would replay
        # the same random stream and return the same samples.
        if seed is not None:
            shot_solver.reseed(seed)
        _, time_points, _ = shot_solver.solve(circuit.copy(), annealing_func=annealing)
        return time_points[-n_last_samples-1:-1, :]

    if solver.backend.prefers_vectorized_shots:
        all_m = solver.solve(circuit, annealing_func=annealing, n_shots=n_shots)
        if n_shots == 1:
            _, time_points, _ = all_m
            return time_points[-n_last_samples-1:-1, :]
        samples = all_m[-n_last_samples-1:-1]  # (n_last_samples, n_shots, n_pbits)
        return samples.transpose(1, 0, 2).reshape(n_shots * n_last_samples, circuit.n_pbits)

    # One independent seed per shot, derived from the solver's seed so that
    # seeded runs stay reproducible for any n_jobs.
    seed = getattr(solver, "seed", None)
    if seed is None:
        seeds = [None] * n_shots
    else:
        rng = np.random.default_rng(seed)
        seeds = [int(s) for s in rng.integers(2**63, size=n_shots)]

    samples = Parallel(n_jobs=n_jobs)(delayed(job)(s) for s in seeds)
    return np.array(samples).reshape((n_shots * n_last_samples, circuit.n_pbits))
