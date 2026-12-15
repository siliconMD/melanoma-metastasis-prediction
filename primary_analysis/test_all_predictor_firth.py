import unittest

import numpy as np
import pandas as pd

from .all_predictor_firth import LABELS, design_blocks, model_designs
from .data_contract import MITOTIC_GROUPS


class AllPredictorFirthTests(unittest.TestCase):
    @staticmethod
    def synthetic(n=1200):
        rng = np.random.default_rng(20260918)
        return pd.DataFrame({
            "age_years": rng.integers(20, 91, n),
            "diagnosis_year": rng.integers(2010, 2023, n),
            "sex": rng.choice(["Female", "Male"], n),
            "site_group": rng.choice([
                "Head and neck", "Upper limb and shoulder", "Trunk",
                "Overlapping skin", "Lower limb and hip"], n),
            "histology_group": rng.choice([
                "Superficial spreading melanoma", "Acral lentiginous melanoma",
                "Desmoplastic melanoma", "Lentigo maligna melanoma", "Melanoma NOS",
                "Nodular melanoma", "Other rare melanoma"], n),
            "breslow_mm": np.exp(rng.normal(0, .8, n)),
            "ulceration": rng.choice(["Absent", "Present"], n),
            "t_stage": rng.choice(["T1", "T2", "T3", "T4"], n),
            "mitotic_group": pd.Categorical(
                rng.choice(MITOTIC_GROUPS, n), categories=MITOTIC_GROUPS),
        })

    def test_term_coverage_and_reference_coding(self):
        blocks = design_blocks(self.synthetic())
        self.assertEqual(set().union(*(set(frame) for frame in blocks.values())), set(LABELS))
        self.assertNotIn("race_ethnicity", set().union(*(set(frame) for frame in blocks.values())))

    def test_adjusted_models_are_nonredundant_and_full_rank(self):
        designs = model_designs(self.synthetic())
        self.assertEqual(len(designs), 10)
        self.assertFalse(any(term.startswith("T_") for term in designs["Component adjusted"]))
        self.assertFalse({"log2_breslow", "ulceration_present"} & set(designs["Stage adjusted"]))
        for design in designs.values():
            self.assertEqual(np.linalg.matrix_rank(design), design.shape[1])


if __name__ == "__main__":
    unittest.main()
