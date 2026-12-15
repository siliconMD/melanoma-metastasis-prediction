"""Five selected learner kernels, with fit-local immutable feature specifications."""
import copy,warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,SplineTransformer
from sklearn.exceptions import ConvergenceWarning
from .config import validate_set,CHECKPOINT_SHA256
from .data_contract import file_hash
from .validation import fit_ebm

def frame(data,spec):
    x=data[list(spec.columns)].copy()
    for c in spec.numeric:x[c]=pd.to_numeric(x[c],errors='coerce')
    for c in spec.categorical:x[c]=x[c].astype('string').fillna('Missing').astype(object)
    return x

def preprocessor(spec,scaled,names=('numeric','categorical')):
    steps=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
    if scaled:steps.append(('scale',StandardScaler()))
    return ColumnTransformer([(names[0],Pipeline(steps),list(spec.numeric)),(names[1],OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(spec.categorical))],sparse_threshold=0)

def fit(family,parameters,train,set_id,seed,checkpoint=None):
    spec=validate_set(set_id);x=frame(train,spec);y=train.outcome_m1.to_numpy(int);p=copy.deepcopy(parameters)
    if len(np.unique(y))!=2:raise ValueError('Training data need both outcome classes')
    bundle={'family':family,'spec':spec,'parameters':p,'seed':seed}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if family=='lr':
            if p.get('knots')!=0:raise ValueError('Primary logistic regression is linear')
            model=Pipeline([('preprocess',preprocessor(spec,True)),('model',LogisticRegression(penalty='l2',C=p['C'],solver='newton-cholesky',tol=1e-10,max_iter=300,class_weight=None))])
            model.fit(x,y)
            a=model['preprocess'].transform(x);prob=model.predict_proba(x)[:,1]
            gradient=np.r_[np.sum(prob-y),a.T@(prob-y)+model['model'].coef_[0]/p['C']]/len(y)
            if np.max(np.abs(gradient))>=1e-7:raise RuntimeError('Logistic regression numerical score gate failed')
            bundle['max_mean_penalized_score']=float(np.max(np.abs(gradient)))
        elif family=='spline_lr':
            numeric=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('spline',SplineTransformer(n_knots=p['knots'],degree=3,include_bias=False)),('scale',StandardScaler())])
            pre=ColumnTransformer([('numeric',numeric,list(spec.numeric)),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(spec.categorical))],sparse_threshold=0)
            model=Pipeline([('preprocess',pre),('model',LogisticRegression(penalty='l2',C=p['C'],solver='newton-cholesky',tol=1e-10,max_iter=300,class_weight=None))])
            model.fit(x,y)
        elif family=='ebm':
            from interpret.glassbox import ExplainableBoostingClassifier
            pre=ColumnTransformer([('numeric','passthrough',list(spec.numeric)),('categorical','passthrough',list(spec.categorical))],sparse_threshold=0)
            model=Pipeline([('preprocess',pre),('model',ExplainableBoostingClassifier(**p,random_state=seed,n_jobs=1,feature_names=list(spec.columns),feature_types=['continuous']*len(spec.numeric)+['nominal']*len(spec.categorical)))])
            fit_ebm(model,x,train,seed)
        elif family=='random_forest':
            pre=preprocessor(spec,False)
            model=Pipeline([('preprocess',pre),('model',RandomForestClassifier(**p,random_state=seed,n_jobs=1,class_weight=None))])
            model.fit(x,y)
        elif family=='mlp':
            epochs=p.pop('epochs');p['hidden_layer_sizes']=tuple(p['hidden_layer_sizes'])
            pre=preprocessor(spec,True,('numeric','nominal'));a=pre.fit_transform(x)
            model=MLPClassifier(**p,batch_size=256,random_state=seed,early_stopping=False,max_iter=1,learning_rate_init=.001)
            for _ in range(epochs):model.partial_fit(a,y,classes=np.array([0,1]))
            bundle['pre']=pre
        elif family=='catboost':
            from catboost import CatBoostClassifier
            model=CatBoostClassifier(**p,cat_features=list(spec.categorical),loss_function='Logloss',random_seed=seed,thread_count=1,allow_writing_files=False,verbose=False,auto_class_weights=None)
            model.fit(x,y)
        elif family=='tabicl':
            if checkpoint is None or file_hash(checkpoint)!=CHECKPOINT_SHA256:raise ValueError('Missing or mismatched official TabICLv2 checkpoint')
            import torch
            torch.set_num_threads(1)
            from tabicl import TabICLClassifier
            model=TabICLClassifier(**p,model_path=checkpoint,allow_auto_download=False,random_state=seed,batch_size=1,n_jobs=1,use_amp=False,use_fa3=False,offload_mode='cpu')
            model.fit(x,y)
        else:raise ValueError('Unknown model family: '+str(family))
    if family=='lr' and any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError('Logistic regression convergence warning')
    bundle.update(model=model,warnings=sorted(set(str(w.message) for w in caught)))
    return bundle

def predict(bundle,data):
    x=frame(data,bundle['spec'])
    if 'pre' in bundle:x=bundle['pre'].transform(x)
    p=np.asarray(bundle['model'].predict_proba(x)[:,1],float)
    if p.shape!=(len(data),) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid predictions')
    return p
