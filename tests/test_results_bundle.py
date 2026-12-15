"""Fail-closed unit tests for the schema-version-2 results-bundle builder."""
from __future__ import annotations

import importlib.util, json, tempfile, unittest
from pathlib import Path

SCRIPT=Path(__file__).resolve().parents[1]/'scripts'/'build_results_bundle.py'
SPEC=importlib.util.spec_from_file_location('results_bundle_builder',SCRIPT)
builder=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(builder)


class ResultsBundleTests(unittest.TestCase):
    def test_incomplete_aligned_output_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'finalizer_bundle.json').write_text(json.dumps({'status':'running','schema_version':2}))
            with self.assertRaisesRegex(builder.BundleError,'incomplete'):
                builder.validate_aligned(root,{'root':root,'assembly':{'predictions_sha256':'x'}})

    def test_missing_c449_subgroup_output_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            record={'status':'verified_reconciled','schema_version':2,'contains_patient_level_data':False,'outputs':{},'primary_manifest_sha256':'x','primary_predictions_sha256':'y','analyses':{}}
            (root/'finalizer_bundle.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(builder.BundleError,'inventory'):
                builder.validate_aligned(root,{'root':root,'assembly':{'predictions_sha256':'y'}})

    def test_schema_rejects_incomplete_model_collection(self):
        with self.assertRaises((builder.BundleError,KeyError)):
            builder.validate_schema2({'schema_version':2,'performance':{},'paired_by_predictor_set':{}})


if __name__=='__main__':unittest.main()
