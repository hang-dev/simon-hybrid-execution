"""Simon query circuits of Singkanipa, Kasatkin & Lidar, arXiv:2604.27457, Appendix B (Eqs. B2-B3),
for the canonical hidden string b = 0^(n-i) 1^i.
  * non-support j < n-i : copy box  (d_j, a_j),  CNOT d_j -> a_j
  * j = n-i            : a_{n-i} untouched (dropped; it is never measured)
  * support j > n-i    : a_j <- a_j ^ d_{j-1} ^ d_j  (two CNOTs, two entangling layers)
Only data qubits are measured (the NISQ player discards the ancillas).
Components share no CNOTs: one core (2i-1 qubits) and n-i copy boxes."""
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister


def core_circuit(i, name=None):
    """Isolated core for weight class i. Qubit order along the chain: d0 a1 d1 a2 d2 ... a_{i-1} d_{i-1}
    (local labels: support position s = 0..i-1). Measures the i data qubits -> classical bits 0..i-1."""
    L = 2 * i - 1
    q = QuantumRegister(L, "q")
    c = ClassicalRegister(i, "z")
    qc = QuantumCircuit(q, c, name=name or f"core_i{i}")
    d = [q[2 * s] for s in range(i)]
    a = [None] + [q[2 * s - 1] for s in range(1, i)]
    qc.h(d)
    # layer 1: d_{s-1} -> a_s ; layer 2: d_s -> a_s   (App. B schedule)
    for s in range(1, i):
        qc.cx(d[s - 1], a[s])
    for s in range(1, i):
        qc.cx(d[s], a[s])
    qc.h(d)
    qc.measure(d, c)
    return qc


def copy_pool_circuit(m, name=None):
    """m independent copy boxes. Qubits (2k, 2k+1) = (d_k, a_k); measures d_k -> bit k."""
    q = QuantumRegister(2 * m, "q")
    c = ClassicalRegister(m, "z")
    qc = QuantumCircuit(q, c, name=name or f"copy_pool_{m}")
    d = [q[2 * k] for k in range(m)]
    qc.h(d)
    for k in range(m):
        qc.cx(q[2 * k], q[2 * k + 1])
    qc.h(d)
    qc.measure(d, c)
    return qc


def full_circuit(n, i, name=None):
    """Full-width circuit (direct execution) = core on qubits [0, 2i-1) followed by n-i copy boxes.
    Classical bits: 0..i-1 = support positions n-i..n-1 (core), i..n-1 = copy positions 0..n-i-1."""
    L = 2 * i - 1
    m = n - i
    q = QuantumRegister(L + 2 * m, "q")
    c = ClassicalRegister(n, "z")
    qc = QuantumCircuit(q, c, name=name or f"full_n{n}_i{i}")
    d_core = [q[2 * s] for s in range(i)]
    a_core = [None] + [q[2 * s - 1] for s in range(1, i)]
    d_copy = [q[L + 2 * k] for k in range(m)]
    a_copy = [q[L + 2 * k + 1] for k in range(m)]
    qc.h(d_core + d_copy)
    for s in range(1, i):
        qc.cx(d_core[s - 1], a_core[s])
    for k in range(m):
        qc.cx(d_copy[k], a_copy[k])
    for s in range(1, i):
        qc.cx(d_core[s], a_core[s])
    qc.h(d_core + d_copy)
    qc.measure(d_core, [c[s] for s in range(i)])
    qc.measure(d_copy, [c[i + k] for k in range(m)])
    return qc


def null_space_check():
    """Ideal-distribution sanity check: every outcome z of the core satisfies z . 1 = 0 (statevector)."""
    from qiskit.quantum_info import Statevector

    for i in range(1, 7):
        qc = core_circuit(i).remove_final_measurements(inplace=False)
        probs = Statevector(qc).probabilities_dict()
        L = 2 * i - 1
        bad = 0.0
        for key, p in probs.items():
            bits = key[::-1]
            z = [int(bits[2 * s]) for s in range(i)]
            if sum(z) % 2:
                bad += p
        print(
            f"core i={i}: probability of z.b = 1 is {bad:.2e} (ideal 0); distinct data outcomes "
            f"{len({tuple(int(k[::-1][2*s]) for s in range(i)) for k, p in probs.items() if p > 1e-12})} (ideal {2**(i-1)})"
        )


if __name__ == "__main__":
    null_space_check()
