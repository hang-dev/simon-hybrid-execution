"""No credentials, hardware or experimental inputs are required."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from circuits.circuits import core_circuit, copy_pool_circuit, full_circuit
from replay import nts_worker


class OfflineChecks(unittest.TestCase):
    def test_circuit_sizes(self):
        self.assertEqual(core_circuit(4).num_qubits, 7)
        self.assertEqual(copy_pool_circuit(3).num_qubits, 6)
        self.assertEqual(full_circuit(9, 4).num_qubits, 17)

    def test_script_imports_do_not_start_jobs(self):
        for module in ("submit_main", "submit_p0", "submit_v10"):
            importlib.import_module("acquisition." + module)

    def test_worker_dispatch(self):
        import replay

        fake = SimpleNamespace(W=3, NS=[320], fhat={}, rounds_for=lambda n, i: (n, i))
        with patch.object(replay, "real_nts_ext", fake, create=True):
            grid, _, run = nts_worker.load_setup("ext")
            self.assertEqual(grid, {"hybrid": {3: [320]}})
            self.assertEqual(run("hybrid", 320, 3, 1), (320, 1))
        base = SimpleNamespace(GRID={}, fhat={}, rounds_for=object())
        with patch.object(replay, "real_nts", base, create=True):
            self.assertIs(nts_worker.load_setup("default")[2], base.rounds_for)


if __name__ == "__main__":
    unittest.main()
