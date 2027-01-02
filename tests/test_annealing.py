import numpy as np
import pytest

from p_kit.backends import NumpyBackend
from p_kit.psl.gates import ANDGate
from p_kit.solver import CaSuDaSolver, GibbsSolver, annealing
from p_kit.solver.spd_solver import SPDSolver

N_SHOTS = 8
N_LAST = 10


def _run(cls, seed, n_jobs=1):
    solver = cls(Nt=100, dt=0.1667, i0=0.9, seed=seed)
    samples = annealing.execute(
        solver,
        ANDGate(),
        annealing.constant,
        n_shots=N_SHOTS,
        n_last_samples=N_LAST,
        n_jobs=n_jobs,
    )
    return samples.reshape(N_SHOTS, N_LAST, 3)


@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
def test_execute_seeded_shots_are_independent(cls):
    shots = _run(cls, seed=42)

    # A 3 p-bit gate can collide by chance, so do not require all distinct.
    assert len(np.unique(shots.reshape(N_SHOTS, -1), axis=0)) > N_SHOTS // 2


@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
def test_execute_seeded_is_reproducible_across_n_jobs(cls):
    np.testing.assert_array_equal(
        _run(cls, seed=42, n_jobs=1), _run(cls, seed=42, n_jobs=2)
    )


class _VectorizedBackend(NumpyBackend):
    """NumPy backend that takes execute()'s vectorized-shots path."""

    prefers_vectorized_shots = True


@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
@pytest.mark.parametrize("n_last", [0, 1, 7, 20])
def test_execute_returns_the_last_samples(cls, n_last):
    """The final state is included, and a whole run can be requested."""
    solver = cls(Nt=20, dt=0.1667, i0=0.9, seed=42)
    samples = annealing.execute(
        solver, ANDGate(), annealing.constant, n_shots=1,
        n_last_samples=n_last, n_jobs=1,
    )

    # Same seed derivation as execute().
    expected = cls(Nt=20, dt=0.1667, i0=0.9, seed=42)
    expected.reseed(int(np.random.default_rng(42).integers(2**63)))
    _, all_m, _ = expected.solve(ANDGate())
    np.testing.assert_array_equal(samples, all_m[20 - n_last:])


@pytest.mark.parametrize("fallback_nt, n_last", [(30, 0), (30, 5), (30, 25), (10, 5)])
def test_execute_returns_tail_of_fallback_trajectory(fallback_nt, n_last):
    fallback = GibbsSolver(Nt=fallback_nt, dt=0.1667, i0=0.9, seed=7)
    solver = SPDSolver(Nt=20, max_condition=1.0, fall_back_solver=fallback,
                       verbose=False)
    _, trajectory, _ = fallback.copy().solve(ANDGate())

    with pytest.warns(RuntimeWarning, match="falling back to GibbsSolver"):
        samples = annealing.execute(solver, ANDGate(), annealing.constant, n_shots=1,
                                    n_last_samples=n_last, n_jobs=1)

    np.testing.assert_array_equal(samples, trajectory[fallback_nt - n_last:])


@pytest.mark.parametrize("n_shots", [1, 3])
@pytest.mark.parametrize("n_last", [0, 1, 7, 20])
def test_execute_vectorized_returns_the_last_samples(n_shots, n_last):
    def make():
        return CaSuDaSolver(Nt=20, dt=0.1667, i0=0.9, seed=42,
                            backend=_VectorizedBackend())

    samples = annealing.execute(
        make(), ANDGate(), annealing.constant, n_shots=n_shots,
        n_last_samples=n_last,
    )

    result = make().solve(ANDGate(), n_shots=n_shots)
    all_m = result[1][:, None] if n_shots == 1 else result
    expected = all_m[20 - n_last:].transpose(1, 0, 2).reshape(-1, 3)
    np.testing.assert_array_equal(samples, expected)


@pytest.mark.parametrize("n_last", [-1, 21])
def test_execute_rejects_invalid_n_last_samples(n_last):
    solver = CaSuDaSolver(Nt=20, dt=0.1667, i0=0.9, seed=42)
    with pytest.raises(ValueError, match="n_last_samples"):
        annealing.execute(solver, ANDGate(), annealing.constant, n_shots=1,
                          n_last_samples=n_last, n_jobs=1)
