"""Auto-generated import & public-API smoke test for `aix_zero.demo_cartridges` (#496)."""

import importlib
import unittest


class SmokeDemoCartridgesTests(unittest.TestCase):
    def test_module_imports_cleanly(self) -> None:
        mod = importlib.import_module("aix_zero.demo_cartridges")
        self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
