import numpy as np
import pytest

from p_kit.backends import NumpyBackend
from p_kit.psl.gates import ANDGate
from p_kit.psl.p_circuit import PCircuit
from p_kit.solver.csd_solver import CaSuDaSolver

def test_casuda_initial_state():
    c = PCircuit(3)
    solver = CaSuDaSolver(Nt=1, dt=0.0, i0=0.8, seed=1)
    state = np.array([1, -1, 1])

    _, output, _ = solver.solve(c, initial_state=state)

    assert np.array_equal(output[0], state)

def test_casuda_initial_state_shape():
    c = PCircuit(3)
    solver = CaSuDaSolver(Nt=1, dt=0.0, i0=0.8)

    with pytest.raises(ValueError):
        solver.solve(c, initial_state=np.array([1, -1]))

def test_casuda_initial_state_values():
    c = PCircuit(3)
    solver = CaSuDaSolver(Nt=1, dt=0.0, i0=0.8)

    with pytest.raises(ValueError):
        solver.solve(c, initial_state=np.array([1, 0, -1]))


@pytest.mark.parametrize("cache_J", [False, True])
@pytest.mark.parametrize("bias_func", [None, lambda run, m, m_filt: 0.5 * m_filt])
def test_casuda_integer_backend_matches_default(cache_J, bias_func):
    """An integer dtype only stores the +/-1 states; the rest stays float."""
    def solve(backend):
        solver = CaSuDaSolver(Nt=300, dt=0.1667, i0=0.9, seed=42,
                              backend=backend, cache_J=cache_J)
        return solver.solve(ANDGate(), bias_func=bias_func,
                            initial_state=[1, -1, 1], return_filtered=True)

    all_I, all_m, E, all_mfilt = solve(NumpyBackend(dtype=np.int8))
    expected_I, expected_m, expected_E, expected_mfilt = solve(NumpyBackend())
    assert np.array_equal(all_m, expected_m)
    assert np.allclose(all_I, expected_I, atol=1e-5)
    assert np.allclose(E, expected_E, atol=1e-5)
    assert np.allclose(all_mfilt, expected_mfilt, atol=1e-5)


def test_casuda_half_precision_backend_keeps_rare_flips():
    """In float16 the probability of staying up rounds to exactly 1 here."""
    torch = pytest.importorskip("torch")
    from p_kit.backends import TorchBackend

    circuit = PCircuit(1)
    circuit.h = np.array([7])
    half, single = (
        CaSuDaSolver(
            Nt=100, dt=0.1667, i0=1, seed=42,
            backend=TorchBackend(device="cpu", dtype=dtype),
        ).solve(circuit, n_shots=5000)[10:]
        for dtype in (torch.float16, torch.float32)
    )
    assert np.any(half == -1)
    assert np.array_equal(half, single)


@pytest.mark.parametrize("n_shots", [1, 4])
@pytest.mark.parametrize("path", ["loop", "sparse", "compiled"])
@pytest.mark.parametrize("dtype", [np.int8, np.float16, np.float32])
def test_casuda_return_final_uses_backend_dtype(dtype, path, n_shots):
    if path == "compiled":
        pytest.importorskip("numba")
    solver = CaSuDaSolver(
        Nt=20, dt=0.1667, i0=0.9, seed=42, use_sparse=path == "sparse",
        backend=NumpyBackend(dtype=dtype, compile=path == "compiled"),
    )
    final = solver.solve(ANDGate(), n_shots=n_shots, return_final=True)
    assert final.dtype == dtype
    assert final.shape == ((3,) if n_shots == 1 else (n_shots, 3))
    assert set(np.unique(final)).issubset({-1, 1})


def test_casuda_half_precision_torch_keeps_backend_dtype():
    """The final state and bias_func's arguments stay in float16."""
    torch = pytest.importorskip("torch")
    from p_kit.backends import TorchBackend

    W = 0.5 * torch.eye(3, dtype=torch.float16)

    def bias(run, m, m_filt):
        assert m.dtype == m_filt.dtype == torch.float16
        return m @ W + m_filt @ W  # Torch refuses to mix dtypes here

    def solve(**kwargs):
        solver = CaSuDaSolver(
            Nt=20, dt=0.1667, i0=0.9, seed=42,
            backend=TorchBackend(device="cpu", dtype=torch.float16),
        )
        return solver.solve(ANDGate(), n_shots=4, bias_func=bias, **kwargs)

    final, trajectory = solve(return_final=True), solve()
    assert final.dtype == trajectory.dtype == np.float16
    assert np.array_equal(final, trajectory[-1])
