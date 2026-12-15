"""Reuse the primary analysis model-fitting code while supplying immutable sensitivity specifications."""
import copy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from primary_analysis import models as main_models

def fit(family,parameters,train,spec,seed,checkpoint):
    # Each scheduler subprocess owns one fit, so this process-local binding cannot cross jobs.
    old=main_models.validate_set
    try:
        main_models.validate_set=lambda ignored:spec
        return main_models.fit(family,copy.deepcopy(parameters),train,'locked_t_sensitivity',seed,checkpoint)
    finally:main_models.validate_set=old

def predict(bundle,data):return main_models.predict(bundle,data)
