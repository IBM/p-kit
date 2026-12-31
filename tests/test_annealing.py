import numpy as np
import pytest

from p_kit.psl.gates import ANDGate
from p_kit.solver import CaSuDaSolver, GibbsSolver, annealing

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
