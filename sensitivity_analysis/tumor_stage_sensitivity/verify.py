from pathlib import Path
import hashlib,numpy as np,pandas as pd
from . import config
from tstage_engine.io import digest,read_json,write_json

def _vector_hash(values):return hashlib.sha256(np.asarray(values,dtype='<f8').tobytes()).hexdigest()
def verify(run):
 config.validate();p=Path(run).resolve();m=read_json(p/'manifest.json');a=read_json(p/'assembly.json');parent=Path(m['reuse_provenance']['parent_run']);pred=pd.read_csv(p/'predictions.csv.gz');reuse=pd.read_csv(p/'reused_components.csv.gz');source=pd.read_csv(parent/'predictions.csv.gz')
 if digest(p/'reused_components.csv.gz')!=m['reused_components_sha256']:raise ValueError('Reuse file changed')
 if digest(parent/'predictions.csv.gz')!=m['reuse_provenance']['parent_predictions_sha256']:raise ValueError('Parent predictions changed')
 keys=['source_row_index','exact_record_group','outcome_m1','outer_fold'];pd.testing.assert_frame_equal(pred[keys],source[keys],check_dtype=False)
 for family in config.FAMILIES+('ensemble',):
  src=config.COMPONENT_PARENT_SET+' | '+family;dst='components | '+family
  np.testing.assert_array_equal(pred[dst].to_numpy(),source[src].to_numpy())
  if _vector_hash(pred[dst])!=m['reuse_provenance']['column_vector_sha256'][src]:raise ValueError('Reused vector hash mismatch')
 expected={s+' | '+x for s in ('simple_t','detailed_t','components') for x in config.FAMILIES+('ensemble',)}
 if not expected<=set(pred) or pred[list(expected)].isna().any().any():raise ValueError('Incomplete output')
 folds=pd.read_csv(p/'folds.csv.gz')
 if folds.groupby('exact_record_group').outer_fold.nunique().max()!=1:raise ValueError('Group leakage')
 write_json(p/'verification.json',dict(status='verified',n=len(pred),events=int(pred.outcome_m1.sum()),predictions_sha256=digest(p/'predictions.csv.gz'),parent_predictions_sha256=digest(parent/'predictions.csv.gz'),reused_components_sha256=digest(p/'reused_components.csv.gz'),checks=['canonical fold alignment','no race/T-component redundancy','parent fully verified at prepare','exact byte-value component reuse','all T jobs complete']))
