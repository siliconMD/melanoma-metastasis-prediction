import tempfile,unittest
from pathlib import Path
from .reconcile import EXPECTED,require


class ReconciliationTests(unittest.TestCase):
    def test_declared_contracts_cover_exactly_four_analyses(self):
        self.assertEqual(set(EXPECTED),{'race','known-race','c449','no-year'})
        self.assertEqual(sum(value['jobs'] for value in EXPECTED.values()),175)

    def test_incomplete_run_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'missing manifest.json'):
                require(Path(directory),'manifest.json')


if __name__=='__main__':unittest.main()
