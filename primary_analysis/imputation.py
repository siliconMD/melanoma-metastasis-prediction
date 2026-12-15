"""Frozen-configuration numeric-handling sensitivity, not outcome imputation."""
import warnings
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from .models import frame
from .config import SETS

class ConditionalNumericImputer:
    def __init__(self,seed):self.seed=seed;self.spec=SETS['clinical_year']
    def array(self,d):
        x=frame(d,self.spec)
        return np.column_stack([x[list(self.spec.numeric)].to_numpy(float),self.encoder_.transform(x[list(self.spec.categorical)])])
    def fit(self,d):
        x=frame(d,self.spec);self.encoder_=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(x[list(self.spec.categorical)])
        a=self.array(d);self.scaler_=StandardScaler().fit(a)
        lower=np.zeros(a.shape[1]);lower[:4]=[20,2010,0,0]
        upper=np.full(a.shape[1],np.inf);upper[:4]=[90,2022,np.inf,10]
        self.imputer_=IterativeImputer(max_iter=50,tol=.001,initial_strategy='median',sample_posterior=False,skip_complete=True,keep_empty_features=True,
            min_value=(lower-self.scaler_.mean_)/self.scaler_.scale_,max_value=(upper-self.scaler_.mean_)/self.scaler_.scale_,random_state=self.seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');self.imputer_.fit(self.scaler_.transform(a))
        self.warnings_=sorted(set(str(w.message) for w in caught));return self
    def transform(self,d):
        filled=self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(self.array(d))));z=d.copy()
        for j,c in enumerate(self.spec.numeric):
            values=pd.to_numeric(z[c],errors='coerce').to_numpy(float);z[c]=np.where(np.isnan(values),filled[:,j],values)
            np.testing.assert_array_equal(z.loc[~np.isnan(values),c],values[~np.isnan(values)])
        pd.testing.assert_frame_equal(z[list(self.spec.categorical)],d[list(self.spec.categorical)],check_exact=True)
        if not np.isfinite(z[list(self.spec.numeric)].to_numpy(float)).all():raise ValueError('Numeric imputation incomplete')
        return z
