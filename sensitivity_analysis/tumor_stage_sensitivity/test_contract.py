import unittest
from . import config

class ContractTests(unittest.TestCase):
 def test_only_t_jobs_are_planned(self):self.assertEqual(set(config.SETS),{'simple_t','detailed_t'})
 def test_nonredundant_no_race(self):self.assertTrue(config.validate())
 def test_component_source_is_canonical_parent_set(self):self.assertEqual(config.COMPONENT_PARENT_SET,'clinical_year')
 def test_job_count(self):self.assertEqual(len(config.SETS)*len(config.FAMILIES)*5,50)

if __name__=='__main__':unittest.main()
