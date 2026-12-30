"""Tests for GibbsSolver, the asynchronous single-p-bit-per-step Gibbs
sampler.

Contrasts with CaSuDaSolver (synchronous, vectorized update of all p-bits
at once): GibbsSolver resamples exactly one randomly chosen p-bit per
timestep, conditioned on the current state of all the others. These tests
cover the return contract (mirrors CaSuDaSolver's default, no-bias_func
path), the asynchronous-update invariant, seeded reproducibility,
energy-formula consistency, and functional correctness against AND's
truth table.
"""
import itertools

import numpy as np
import pytest
from p_kit.backends import Backend, NumpyBackend
from p_kit.psl.gates import ANDGate
from p_kit.psl.p_circuit import PCircuit
from p_kit.solver import CaSuDaSolver, GibbsSolver
from p_kit.solver.annealing import constant, execute, linear


# ── Return contract ──────────────────────────────────────────────────────

def test_return_contract_single_shot():
    """n_shots=1 returns the (all_I, all_m, E) 3-tuple; all_m is +/-1."""
    gate = ANDGate()
    solver = GibbsSolver(Nt=200, dt=0.1667, i0=0.9, seed=42)
    out = solver.solve(gate)

    assert isinstance(out, tuple) and len(out) == 3
    all_I, all_m, E = out
    assert all_m.shape == (200, 3)
    assert set(np.unique(all_m)).issubset({-1.0, 1.0})


def test_return_contract_multi_shot():
    """n_shots>1 returns a bare array (no tuple), shape (Nt, n_shots, n)."""
    gate = ANDGate()
    solver = GibbsSolver(Nt=200, dt=0.1667, i0=0.9, seed=42)
    out = solver.solve(gate, n_shots=4)

    assert not isinstance(out, tuple)
    assert out.shape == (200, 4, 3)
    assert set(np.unique(out)).issubset({-1.0, 1.0})


# ── Sweep semantics ───────────────────────────────────────────────────────

def test_nt_counts_full_sweeps_not_single_flips():
    """Each Nt step is a full sweep (every p-bit resampled once, in a
    random order), not a single-p-bit update — so consecutive recorded
    states may differ in up to n_pbits coordinates. This also rules out a
    regression to a single-flip-per-step design, which would make this
    solver's Nt incomparable to CaSuDaSolver's (where one Nt tick also
    updates every p-bit once).
    """
    gate = ANDGate()
    solver = GibbsSolver(Nt=200, dt=0.1667, i0=0.9, seed=42)
    _, all_m, _ = solver.solve(gate)

    diffs = np.count_nonzero(all_m[:-1] != all_m[1:], axis=1)
    assert np.all(diffs <= gate.n_pbits)
    # With n_pbits=3 and 200 sweeps, some sweeps should flip more than one
    # p-bit — proof this is sweeping all p-bits, not resampling just one.
    assert np.any(diffs > 1)


# ── Seeded reproducibility ────────────────────────────────────────────────

def test_seeded_reproducibility():
    """Two solvers with the same seed produce bit-identical trajectories."""
    gate = ANDGate()
    a = GibbsSolver(Nt=300, dt=0.1667, i0=0.9, seed=7).solve(gate.copy())
    b = GibbsSolver(Nt=300, dt=0.1667, i0=0.9, seed=7).solve(gate.copy())

    assert np.array_equal(a[1], b[1])
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[2], b[2])


# ── Energy formula consistency ────────────────────────────────────────────

def test_energy_matches_documented_formula():
    """E is reconstructible from all_m via i0*(m@h + 0.5*m@J@m) per step."""
    gate = ANDGate()
    solver = GibbsSolver(Nt=300, dt=0.1667, i0=0.9, seed=11)
    _, all_m, E = solver.solve(gate)

    h = gate.h.flatten()
    expected = solver.i0 * (
        all_m @ h + 0.5 * np.einsum('ti,ij,tj->t', all_m, gate.J, all_m)
    )
    assert np.allclose(E, expected)


# ── Functional correctness (truth table) ──────────────────────────────────

def test_and_gate_truth_table():
    """AND gate produces the correct truth table under the Gibbs sampler."""
    gate = ANDGate()
    solver = GibbsSolver(Nt=20000, dt=0.1667, i0=0.9, seed=42)

    test_cases = [
        ([-1, -1], -1),  # 0 AND 0 = 0
        ([-1, 1], -1),   # 0 AND 1 = 0
        ([1, -1], -1),   # 1 AND 0 = 0
        ([1, 1], 1),     # 1 AND 1 = 1
    ]

    for inputs, expected_output in test_cases:
        gate.h[0] = inputs[0] * 10
        gate.h[1] = inputs[1] * 10
        _, output, _ = solver.solve(gate)

        # Output is at index 2 (order: input1, input2, output).
        output_states = output[:, 2]
        most_common = 1 if np.mean(output_states) > 0 else -1
        assert most_common == expected_output, (
            f"AND({inputs[0]}, {inputs[1]}) expected {expected_output}, "
            f"got {most_common}"
        )


# ── Backends ──────────────────────────────────────────────────────────────

class _NoPermutationBackend(NumpyBackend):
    """Uses Backend's default permutation(), as CuPy does."""

    permutation = Backend.permutation


def _torch_backend(dtype_name):
    torch = pytest.importorskip("torch")
    from p_kit.backends import TorchBackend
    return TorchBackend(device="cpu", dtype=getattr(torch, dtype_name))


@pytest.fixture(
    params=["default_permutation", "float16", "float32", "float64"])
def backend(request):
    if request.param == "default_permutation":
        return _NoPermutationBackend()
    return _torch_backend(request.param)


def test_backend_permutation(backend):
    """permutation() is a seeded, complete ordering of range(n)."""
    orders = [backend.permutation(backend.make_generator(s), 50)
              for s in (3, 3, 4)]
    assert sorted(orders[0]) == list(range(50))
    assert orders[0] == orders[1]
    assert orders[0] != orders[2]


def test_backend_return_contract(backend):
    """Every backend returns NumPy arrays with the documented shapes."""
    kwargs = dict(Nt=50, dt=0.1667, i0=0.9, seed=42, backend=backend)
    all_I, all_m, E = GibbsSolver(**kwargs).solve(
        ANDGate(), annealing_func=linear)
    shots = GibbsSolver(**kwargs).solve(ANDGate(), n_shots=4)

    assert all(isinstance(a, np.ndarray) for a in (all_I, all_m, E, shots))
    assert all_I.shape == all_m.shape == (50, 3)
    assert E.shape == (50,)
    assert shots.shape == (50, 4, 3)
    assert set(np.unique(shots)).issubset({-1.0, 1.0})


def test_backend_samples_boltzmann_distribution(backend):
    """Sampled state frequencies match the exact Boltzmann distribution."""
    gate = ANDGate()
    i0 = 0.5
    solver = GibbsSolver(Nt=400, dt=0.1667, i0=i0, seed=42, backend=backend)
    samples = solver.solve(gate, n_shots=500)[50:].reshape(-1, 3)

    states = np.array(list(itertools.product([-1, 1], repeat=3)))
    energy = states @ gate.h.flatten() + 0.5 * np.einsum(
        'si,ij,sj->s', states, gate.J, states)
    exact = np.exp(i0 * energy)
    exact /= exact.sum()
    sampled = np.array([np.all(samples == s, axis=1).mean() for s in states])
    assert np.allclose(sampled, exact, atol=0.01)


@pytest.mark.parametrize("n_shots", [1, 4])
@pytest.mark.parametrize("cls", [CaSuDaSolver, GibbsSolver])
def test_execute_with_torch_backend(cls, n_shots):
    """annealing.execute() takes the vectorized-shots path with Torch."""
    solver = cls(Nt=30, dt=0.1667, i0=0.9, seed=42,
                 backend=_torch_backend("float32"))
    samples = execute(solver, ANDGate(), constant, n_shots=n_shots,
                      n_last_samples=10)
    assert samples.shape == (n_shots * 10, 3)
    assert set(np.unique(samples)).issubset({-1.0, 1.0})


def _single_spin(h):
    circuit = PCircuit(1)
    circuit.h = np.array([h])
    return circuit


def test_integer_backend_keeps_fractional_scale():
    """An integer dtype must not truncate i0, the currents or the energy."""
    kwargs = dict(dt=0.1667, i0=0.9, seed=42,
                  backend=NumpyBackend(dtype=np.int8))
    shots = GibbsSolver(Nt=200, **kwargs).solve(_single_spin(1), n_shots=500)
    assert np.mean(shots == 1) == pytest.approx(
        1 / (1 + np.exp(-2 * 0.9)), abs=0.01)

    all_I, all_m, E = GibbsSolver(Nt=20, **kwargs).solve(_single_spin(1))
    assert np.allclose(all_I, 0.9)
    assert np.allclose(E, 0.9 * all_m[:, 0])


def test_half_precision_backend_keeps_rare_states():
    """p = 0.99966 rounds to 1 in float16, which would never flip the spin."""
    solver = GibbsSolver(Nt=100, dt=0.1667, i0=1, seed=42,
                         backend=_torch_backend("float16"))
    shots = solver.solve(_single_spin(4), n_shots=5000)
    expected = shots.size / (1 + np.exp(8))  # about 168
    assert np.sum(shots == -1) == pytest.approx(expected, rel=0.4)
