from dataclasses import dataclass

import numpy as np
import pytest

from p_kit.backends import NumpyBackend
from p_kit.psl.gates import ANDGate
from p_kit.psl.p_circuit import PCircuit
from p_kit.solver.csd_solver import CaSuDaSolver
from p_kit.solver.gibbs_solver import GibbsSolver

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


@pytest.mark.parametrize("library", ["numpy", "torch"])
@pytest.mark.parametrize("dtype", ["uint8", "bool"])
@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
def test_dtype_without_minus_one_keeps_both_spins(cls, dtype, library):
    """uint8 would store -1 as 255 and bool as True."""
    if library == "torch":
        torch = pytest.importorskip("torch")
        from p_kit.backends import TorchBackend
        backend = TorchBackend(device="cpu", dtype=getattr(torch, dtype))
    else:
        backend = NumpyBackend(dtype=np.dtype(dtype))

    def solve(**kwargs):
        solver = cls(Nt=20, dt=0.1667, i0=0.9, seed=42, backend=backend)
        return solver.solve(PCircuit(6), n_shots=4, **kwargs)

    trajectory = solve()
    assert set(np.unique(trajectory)) == {-1, 1}
    if cls is CaSuDaSolver:
        assert np.array_equal(solve(return_final=True), trajectory[-1])


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
@pytest.mark.parametrize("reuse_buffers", [False, True])
def test_casuda_compiled_final_keeps_both_spins(dtype, reuse_buffers):
    pytest.importorskip("numba")

    def solve(dtype):
        solver = CaSuDaSolver(
            Nt=20, dt=0.1667, i0=0.9, seed=42, reuse_buffers=reuse_buffers,
            backend=NumpyBackend(dtype=dtype, compile=True))
        return solver.solve(PCircuit(6), n_shots=4, return_final=True)

    final = solve(dtype)
    assert set(np.unique(final)) == {-1, 1}
    assert np.array_equal(final, solve(None))


@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
def test_torch_backend_without_dtype(cls):
    """dtype=None means Torch's default dtype."""
    pytest.importorskip("torch")
    from p_kit.backends import TorchBackend

    solver = cls(Nt=20, dt=0.1667, i0=0.9, seed=42,
                 backend=TorchBackend(device="cpu", dtype=None))
    all_I, all_m, E = solver.solve(ANDGate())
    assert all_I.dtype == all_m.dtype == E.dtype == np.float32
    assert set(np.unique(all_m)).issubset({-1, 1})


@pytest.mark.parametrize("use_sparse", [False, True])
def test_casuda_filtered_bias_matches_in_final_only_mode(use_sparse):
    """bias_func sees the same m_filt whether or not history is stored."""
    def solve(**kwargs):
        solver = CaSuDaSolver(Nt=2, dt=0.1667, i0=0.9, seed=3, tau=1,
                              use_sparse=use_sparse)
        return solver.solve(PCircuit(4), n_shots=8,
                            bias_func=lambda run, m, m_filt: -100 * m_filt,
                            **kwargs)

    assert np.array_equal(solve(return_final=True), solve()[-1])


@pytest.mark.parametrize("dtype", [None, np.int8, np.float16, np.float32])
@pytest.mark.parametrize("initial_state", [None, [1, -1, 1]])
def test_casuda_compiled_trajectory_matches_interpreted(dtype, initial_state):
    pytest.importorskip("numba")

    def solve(compile):
        solver = CaSuDaSolver(Nt=100, dt=0.1667, i0=0.9, seed=42,
                              backend=NumpyBackend(dtype=dtype, compile=compile))
        return solver.solve(ANDGate(), initial_state=initial_state)

    for compiled, interpreted in zip(solve(True), solve(False)):
        assert compiled.dtype == interpreted.dtype
        assert np.allclose(compiled, interpreted, atol=1e-5)


def _backend_for(name):
    if name == "torch":
        pytest.importorskip("torch")
        from p_kit.backends import TorchBackend
        return TorchBackend(device="cpu")
    if name == "compiled":
        pytest.importorskip("numba")
    return NumpyBackend(compile=name == "compiled")


@pytest.mark.parametrize("path", ["numpy", "sparse", "compiled", "torch"])
@pytest.mark.parametrize("return_final", [False, True])
@pytest.mark.parametrize("tie", ["start", "step"])
def test_casuda_draw_on_the_threshold_keeps_a_spin(tie, return_final, path):
    """A draw equal to the threshold must not leave a spin stuck at 0."""
    backend = _backend_for(path)
    # dt=0 makes the probability of keeping a spin exactly 1.
    value, initial_state = (0.5, None) if tie == "start" else (1.0, [1, -1, 1])
    solver = CaSuDaSolver(Nt=3, dt=0.0, i0=0.9, backend=backend,
                          use_sparse=path == "sparse")
    solver.random = lambda shape, dtype=None: backend.asarray(
        np.full(shape, value), dtype=dtype)

    out = solver.solve(PCircuit(3), n_shots=2, initial_state=initial_state,
                       return_final=return_final)
    assert np.all(np.abs(out) == 1)
    if tie == "step":
        assert np.all(out == [1, -1, 1])


@pytest.mark.parametrize("path", ["numpy", "torch"])
def test_gibbs_starts_from_spins(path):
    """The first recorded current comes from +/-1 states, even if every
    starting draw is exactly 0.5."""
    backend = _backend_for(path)
    c = PCircuit(2)
    c.J = np.array([[0.0, 1.0], [1.0, 0.0]])
    solver = GibbsSolver(Nt=1, dt=0.1, i0=1.0, backend=backend)
    solver.random = lambda shape, dtype=None: backend.asarray(
        np.full(shape, 0.5), dtype=dtype)

    all_I, _, _ = solver.solve(c)
    assert np.all(np.abs(all_I[0]) == 1)


@pytest.mark.parametrize("path", ["numpy", "sparse", "compiled", "torch"])
@pytest.mark.parametrize("return_final", [False, True])
def test_casuda_unsigned_initial_state(return_final, path):
    """An all-up state may come as uint8; its spins can still flip down."""
    def solve(dtype):
        solver = CaSuDaSolver(Nt=20, dt=0.1667, i0=0.9, seed=42,
                              backend=_backend_for(path),
                              use_sparse=path == "sparse")
        return solver.solve(PCircuit(6), n_shots=4, return_final=return_final,
                            initial_state=np.ones(6, dtype=dtype))

    out = solve(np.uint8)
    assert set(np.unique(out)) == {-1, 1}
    assert np.array_equal(out, solve(float))


@pytest.mark.parametrize("weights", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("state", [None, np.float32, np.int64])
@pytest.mark.parametrize("return_final", [False, True])
@pytest.mark.parametrize("Nt", [1, 50])
def test_casuda_compiled_accepts_any_input_dtype(Nt, return_final, state, weights):
    """Without a backend dtype, the inputs don't have to share one."""
    pytest.importorskip("numba")
    c = PCircuit(3)
    c.J = np.array([[0, 1, -2], [1, 0, 1], [-2, 1, 0]], dtype=weights)
    c.h = np.array([[1], [0], [-1]], dtype=weights)
    initial_state = None if state is None else np.array([1, -1, 1], dtype=state)

    def solve(compile):
        solver = CaSuDaSolver(Nt=Nt, dt=0.1667, i0=0.9, seed=42,
                              backend=NumpyBackend(compile=compile))
        out = solver.solve(c, initial_state=initial_state,
                           return_final=return_final)
        return [out] if return_final else out

    for compiled, interpreted in zip(solve(True), solve(False)):
        assert compiled.dtype == interpreted.dtype == np.float64
        assert np.allclose(compiled, interpreted)


@pytest.fixture(params=["float16", "float32", "float64"])
def torch_default_dtype(request):
    torch = pytest.importorskip("torch")
    previous = torch.get_default_dtype()
    torch.set_default_dtype(getattr(torch, request.param))
    yield request.param
    torch.set_default_dtype(previous)


def test_torch_backend_without_dtype_follows_the_default(torch_default_dtype):
    import torch
    from p_kit.backends import TorchBackend

    seen = set()

    def bias(run, m, m_filt):
        seen.update((m.dtype, m_filt.dtype))
        return (m + m_filt) @ torch.eye(3)

    def solve(cls, dtype, **kwargs):
        solver = cls(Nt=20, dt=0.1667, i0=0.9, seed=42,
                     backend=TorchBackend(device="cpu", dtype=dtype))
        return solver.solve(ANDGate(), n_shots=4, **kwargs)

    default = torch.get_default_dtype()
    for cls, kwargs in ((CaSuDaSolver, {}),
                        (CaSuDaSolver, {"return_final": True}),
                        (CaSuDaSolver, {"bias_func": bias}),
                        (CaSuDaSolver, {"bias_func": bias, "return_final": True}),
                        (GibbsSolver, {})):
        out = solve(cls, None, **kwargs)
        assert out.dtype == np.dtype(torch_default_dtype)
        assert np.array_equal(out, solve(cls, default, **kwargs))
    assert seen == {default}


@pytest.mark.parametrize("path", ["sparse", "compiled", "compiled sparse"])
@pytest.mark.parametrize("weights", [np.float16, np.float32, np.int64])
@pytest.mark.parametrize("dtype", [None, np.float16])
@pytest.mark.parametrize("cache_static", [False, True])
def test_casuda_fast_paths_accept_any_weight_dtype(cache_static, dtype, weights, path):
    """Neither Numba nor SciPy's sparse arrays support float16."""
    if "compiled" in path:
        pytest.importorskip("numba")
    c = PCircuit(3)
    c.J = np.array([[0, 1, -2], [1, 0, 1], [-2, 1, 0]], dtype=weights)
    c.h = np.array([[1], [0], [-1]], dtype=weights)

    def solve(**kwargs):
        solver = CaSuDaSolver(
            Nt=50, dt=0.1667, i0=0.9, seed=42, cache_static=cache_static,
            backend=NumpyBackend(dtype=dtype, compile=kwargs.pop("compile", False)),
            **kwargs)
        return solver.solve(c, n_shots=20, return_final=True)

    fast = solve(compile="compiled" in path, use_sparse="sparse" in path)
    assert np.array_equal(fast, solve())


def test_casuda_cached_weights_follow_the_torch_default():
    torch = pytest.importorskip("torch")
    from p_kit.backends import TorchBackend

    solver = CaSuDaSolver(Nt=5, dt=0.1667, i0=0.9, seed=42, cache_J=True,
                          backend=TorchBackend(device="cpu", dtype=None))
    circuit = ANDGate()
    previous = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float64, torch.float32):
            torch.set_default_dtype(dtype)
            assert solver._get_J(circuit).dtype == dtype
            assert solver._get_J(circuit) is solver._get_J(circuit)
            solver.solve(circuit)
    finally:
        torch.set_default_dtype(previous)


def test_casuda_caches_tell_new_objects_from_deleted_ones():
    """A new object can get the id() of one that was deleted."""
    solver = CaSuDaSolver(Nt=2, dt=0.1667, i0=0.9, cache_J=True, cache_static=True,
                          backend=NumpyBackend(dtype=np.float32))
    for value in range(1, 50):
        schedule = lambda _, run, value=value: value  # noqa: E731
        assert np.all(solver._get_static_anneal(schedule) == value)
        circuit = PCircuit(3)
        circuit.J = np.full((3, 3), float(value))
        assert np.all(solver._get_J(circuit) == value)
        del schedule, circuit


@pytest.mark.parametrize("path", ["sparse", "compiled"])
def test_casuda_cached_schedule_does_not_need_equality(path):
    """Comparing two of these schedules raises: their arrays have no truth value."""
    @dataclass
    class Schedule:
        scale: np.ndarray

        def __call__(self, solver, run):
            return self.scale[run]

    solver = CaSuDaSolver(Nt=5, dt=0.1667, i0=0.9, seed=42, cache_static=True,
                          backend=_backend_for(path), use_sparse=path == "sparse")
    for value in (0.1, 0.9):
        schedule = Schedule(np.full(5, value))
        solver.solve(ANDGate(), annealing_func=schedule, return_final=True)
        cached = solver._get_static_anneal(schedule)
        assert np.all(cached == value)
        assert solver._get_static_anneal(schedule) is cached
