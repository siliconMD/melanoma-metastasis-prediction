"""r2 preparation/reuse layer; fitting delegates to the tested r1 worker."""
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from . import config
from tstage_engine.derive import add_t_categories
from tstage_engine import pipeline as r1
from tstage_engine.io import digest,write_json,read_json

CANONICAL_FOLD_SHA256=r1.CANONICAL_FOLD_SHA256
BASE_PACKAGE=Path(r1.__file__).resolve().parent
R2_PACKAGE=Path(__file__).resolve().parent
PRIMARY_SOURCE=R2_PACKAGE.parent/'primary_analysis'

def _vector_hash(values):return hashlib.sha256(np.asarray(values,dtype='<f8').tobytes()).hexdigest()
def _check_r2_sources(manifest):
 for name,value in manifest['r2_source_hashes'].items():
  if digest(R2_PACKAGE/name)!=value:raise RuntimeError('r2 source changed after initialization: '+name)
def _bind():r1.config=config

def prepare(main_run,output,checkpoint,canonical_folds):
 config.validate();src=Path(main_run).resolve();out=Path(output).resolve();canonical=Path(canonical_folds).resolve();checkpoint=Path(checkpoint).resolve()
 if out.exists():raise FileExistsError('Output exists; preserve initialized runs')
 # The frozen primary run supplies the canonical fold assignment.  Compare the
 # actual assignment below rather than requiring the byte hash of an older
 # standalone fold export.
 manifest=read_json(src/'manifest.json');assembly=read_json(src/'assembly.json');verification_path=src/'independent_verification.json';verification=read_json(verification_path)
 if verification.get('status')!='verified':raise ValueError('Parent primary run is not fully verified')
 if digest(src/'manifest.json')!=verification.get('manifest_sha256',digest(src/'manifest.json')):raise ValueError('Parent manifest verification mismatch')
 if digest(src/'predictions.csv.gz')!=assembly['predictions_sha256']:raise ValueError('Parent prediction hash mismatch')
 if digest(checkpoint)!=manifest.get('checkpoint_sha256'):raise ValueError('Checkpoint differs from verified parent run')
 for name,value in manifest.get('source_hashes',{}).items():
  parent_source=PRIMARY_SOURCE/name
  if not parent_source.is_file() or digest(parent_source)!=value:raise ValueError('Primary source package differs from verified parent manifest: '+name)
 d=add_t_categories(pd.read_csv(src/'cohort.csv.gz',low_memory=False));folds=pd.read_csv(src/'folds.csv.gz');locked=pd.read_csv(canonical);pred=pd.read_csv(src/'predictions.csv.gz')
 keys=['source_row_index','exact_record_group','outcome_m1','outer_fold'];pd.testing.assert_frame_equal(folds[keys].reset_index(drop=True),locked[keys].reset_index(drop=True),check_dtype=False)
 pd.testing.assert_frame_equal(pred[keys].reset_index(drop=True),folds[keys].reset_index(drop=True),check_dtype=False)
 if len(d)!=config.EXPECTED_N or int(d.outcome_m1.sum())!=config.EXPECTED_EVENTS:raise ValueError('Cohort mismatch')
 columns=keys+[config.COMPONENT_PARENT_SET+' | '+x for x in config.FAMILIES+('ensemble',)]
 missing=set(columns)-set(pred)
 if missing:raise ValueError('Parent lacks required component predictions: '+repr(sorted(missing)))
 reuse=pred[columns].copy()
 if reuse.drop(columns=keys).isna().any().any():raise ValueError('Incomplete parent component predictions')
 out.mkdir(parents=True);d.to_csv(out/'cohort.csv.gz',index=False,compression={'method':'gzip','mtime':0});folds.to_csv(out/'folds.csv.gz',index=False,compression={'method':'gzip','mtime':0});reuse.to_csv(out/'reused_components.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 jobs=[dict(id=f'{s}__{family}__fold{k}',set_id=s,family=family,fold=k) for s in config.SETS for family in config.FAMILIES for k in range(5)]
 # r1 worker's source lock intentionally records the tested r1 implementation it executes.
 hashes={p.name:digest(p) for p in BASE_PACKAGE.glob('*') if p.suffix in ('.py','.md')}
 provenance=dict(parent_run=str(src),parent_manifest_sha256=digest(src/'manifest.json'),parent_predictions_sha256=digest(src/'predictions.csv.gz'),parent_verification_sha256=digest(verification_path),reused_columns=columns[4:],column_vector_sha256={c:_vector_hash(reuse[c]) for c in columns[4:]})
 r2hash={p.name:digest(p) for p in R2_PACKAGE.glob('*') if p.suffix in ('.py','.md')}
 write_json(out/'manifest.json',dict(status='initialized_r2',n=len(d),events=int(d.outcome_m1.sum()),outer_folds=5,inner_folds=3,seed=config.SEED,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),runtimes=manifest['runtimes'],canonical_folds=str(canonical),canonical_folds_sha256=digest(canonical),jobs=jobs,source_hashes=hashes,r2_source_hashes=r2hash,cohort_csv_gz_sha256=digest(out/'cohort.csv.gz'),folds_csv_gz_sha256=digest(out/'folds.csv.gz'),reused_components_sha256=digest(out/'reused_components.csv.gz'),reuse_provenance=provenance,design='Fit only categorical T representations; reuse hash-locked component predictions from verified no-race parent clinical_year run.'))

def worker(run,ident):
 _check_r2_sources(read_json(Path(run)/'manifest.json'));_bind();return r1.worker(run,ident)

def assemble(run):
 _check_r2_sources(read_json(Path(run)/'manifest.json'));_bind();r1.assemble(run)
 p=Path(run).resolve();manifest=read_json(p/'manifest.json');assembled=pd.read_csv(p/'predictions.csv.gz');reuse=pd.read_csv(p/'reused_components.csv.gz');keys=['source_row_index','exact_record_group','outcome_m1','outer_fold']
 pd.testing.assert_frame_equal(assembled[keys],reuse[keys],check_dtype=False)
 for family in config.FAMILIES+('ensemble',):assembled['components | '+family]=reuse[config.COMPONENT_PARENT_SET+' | '+family].to_numpy()
 assembled.to_csv(p/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 a=read_json(p/'assembly.json');a.update(status='assembled_with_verified_component_reuse',predictions_sha256=digest(p/'predictions.csv.gz'),reused_components_sha256=digest(p/'reused_components.csv.gz'),reuse_provenance=manifest['reuse_provenance']);write_json(p/'assembly.json',a)
