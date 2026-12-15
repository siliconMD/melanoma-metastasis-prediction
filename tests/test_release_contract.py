import re
import unittest
from pathlib import Path

from aligned_sensitivities import config as sensitivity_config
from primary_analysis import config as primary_config
from scripts.privacy_check import scan
from tstage_sensitivity import config as tstage_config


ROOT = Path(__file__).resolve().parents[1]


class RepositoryReleaseContractTests(unittest.TestCase):
    def test_primary_predictors_exclude_race_t_stage_and_outcome(self):
        forbidden = {"race_ethnicity", "t_stage", "t_detailed", "outcome_m1", "patient_id"}
        self.assertEqual(primary_config.ACTIVE_SETS, ("minimal", "expanded", "clinical_year"))
        for set_id in primary_config.ACTIVE_SETS:
            self.assertFalse(forbidden & set(primary_config.validate_set(set_id).columns))

    def test_primary_models_and_fixed_ensemble_contract(self):
        self.assertEqual(
            primary_config.BASE_MODELS,
            ("lr", "spline_lr", "ebm", "random_forest", "mlp", "catboost", "tabicl"),
        )
        self.assertEqual(primary_config.MAIN_MODELS, ("lr", "ebm", "mlp", "ensemble"))

    def test_aligned_sensitivity_definitions(self):
        self.assertNotIn("race_ethnicity", sensitivity_config.CATEGORICAL)
        self.assertIn("race_ethnicity", sensitivity_config.SETS["primary_with_race"].columns)
        self.assertNotIn("site_group", sensitivity_config.SETS["c449_without_site"].columns)
        self.assertNotIn("diagnosis_year", sensitivity_config.SETS["primary_without_year"].columns)

    def test_tstage_is_nonredundant(self):
        self.assertTrue(tstage_config.validate())
        components = {"breslow_mm", "ulceration", "breslow_value_status", "breslow_missing"}
        for spec in tstage_config.SETS.values():
            self.assertFalse(components & set(spec.columns))

    def test_no_retired_package_imports(self):
        retired = re.compile(r"JID_Letter_V\d+_(?:Analysis|TStage_Sensitivity)_20260914")
        for path in ROOT.rglob("*.py"):
            self.assertIsNone(retired.search(path.read_text()), str(path))

    def test_no_outdated_validation_label(self):
        forbidden = "non-" + "temporal"
        for path in ROOT.rglob("*"):
            if path.is_file() and path.name != "SOURCE_MANIFEST.sha256":
                try:
                    text = path.read_text()
                except UnicodeDecodeError:
                    continue
                self.assertNotIn(forbidden, text.lower(), str(path))

    def test_complete_gates_diagnostics(self):
        text=(ROOT/'primary_analysis'/'complete.py').read_text()
        self.assertIn('diagnostics.report',text)
        self.assertIn('diagnostics.validate',text)

    def test_ebm_display_contract_is_artifact_validated(self):
        text=(ROOT/'primary_analysis'/'displays.py').read_text()
        self.assertIn('main_terms!=10',text)
        self.assertIn('interaction_terms!=30',text)
        self.assertIn('displayed_main_terms=8',text)

    def test_privacy_gate(self):
        self.assertEqual(scan(ROOT), [])


if __name__ == "__main__":
    unittest.main()
