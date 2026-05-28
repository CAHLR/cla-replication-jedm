import os
os.environ["OMP_NUM_THREADS"] = "1" # export OMP_NUM_THREADS=1
os.environ["OPENBLAS_NUM_THREADS"] = "1" # export OPENBLAS_NUM_THREADS=1
os.environ["MKL_NUM_THREADS"] = "1" # export MKL_NUM_THREADS=1
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" # export VECLIB_MAXIMUM_THREADS=1
os.environ["NUMEXPR_NUM_THREADS"] = "1" # export NUMEXPR_NUM_THREADS=1
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # see issue #152
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd
import numpy as np

import inspect
import random
import pickle
import math
import textwrap
import time
import warnings

from scipy.stats import pearsonr, mode
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import ElasticNet, ElasticNetCV, LinearRegression, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, MinMaxScaler
from sklearn.metrics import mean_squared_error, roc_auc_score, f1_score, accuracy_score, mean_absolute_error, log_loss
from sklearn.model_selection import cross_val_score, RepeatedKFold, KFold
from sklearn.svm import SVR
from tqdm import tqdm

import xgboost as xgb

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from keras.callbacks import EarlyStopping
from keras.models import Sequential
from keras.layers import Dense, Dropout

from scikeras.wrappers import KerasRegressor

import tensorflow as tf

LABELS = ['me', 'me_manage', 'ps', 'ps_manage', 'tl1', 'tl2', 'tl_manage',
       'cl_combined', 'cl_combined_manage']

def answers_to_numeric(row, col: str) -> float:
    """
    This function converts verbatim survey scale responses to numeric values (e.g., 'sometimes' to 3).
    Each course load type (time load, mental effort, psychological stress) has a control variable 
    asking the student about how manageable the load was. These control variables will be subtracted
    from the main survey ratings separately (e.g., high stress and high managability is low actual stress, high 
    stress and low managability is high actual stress) or included in the predictive model as control
    variable.
    """
    if row[col] in ['0-5 hours per week', 'Nearly never', 'Nearly always unmanageable', 
                    'A very low amount', 'Not important at all', 'Not Important at all']:
        return 1.0
    elif row[col] in ['6-10 hours per week', 'Seldom', 'Mostly unmanageable', 
                      'A low amount', 'Slightly important', 'Slightly Important']:
        return 2.0
    elif row[col] in ['11-15 hours per week', 'Sometimes', 'Sometimes manageable', 
                      'A moderate amount', 'Moderately important', 'Moderately Important']:
        return 3.0
    elif row[col] in ['16-20 hours per week', 'Frequently', 'Mostly manageable', 
                      'A high amount', 'Important']:
        return 4.0
    elif row[col] in ['21-25 hours per week', 'Nearly always', 'Nearly always manageable', 
                      'A very high amount', 'Very important', 'Very Important']:
        return 5.0
    elif row[col] == '26+ hours per week':
        return 6.0
    else:
        return np.nan
    
def knn_impute(df, k=2):
    imputer = KNNImputer(n_neighbors=k)
    res = pd.DataFrame(imputer.fit_transform(df.copy()), columns=df.columns)
    return res

def random_baseline(train, test, target='cl_combined'):
    
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target)
    
    preds = np.array([np.mean(y_train)]*y_train.shape[0])
    gold = y_train
    
    return preds, gold

def preproc(train, test, target='cl_combined', scale=True, imputing_strategy='knn', keras=False, is_xgb=False):
    # Drop labels that are not relevant
    other_labels = set(LABELS) - set([target])
    train.drop(columns=other_labels, inplace=True, errors='ignore')
    test.drop(columns=other_labels, inplace=True, errors='ignore')
    
    if imputing_strategy == 'knn':
        train = knn_impute(train.copy())
        test = knn_impute(test.copy())
    elif imputing_strategy == 'control variables':
        train = control_variables_imputing(train.copy())
        test = control_variables_imputing(test.copy())
    else:
        train.dropna(inplace=True)
        test.dropna(inplace=True)
    
    # Select variables
    X_train = train.drop(columns=[target])
    y_train = train[target]
    X_test = test.drop(columns=[target])
    y_test = test[target]
    
    # Scaling predictors (z-scoring), apply separately to avoid leakage
    if scale:
        tmp = []
        for dataset in [X_train, X_test]:
            scaler = StandardScaler()
            scaler.fit(dataset)
            ans = scaler.transform(dataset)
            ans = pd.DataFrame(ans, columns=dataset.columns)
            tmp.append(ans)
        X_train, X_test = tmp[0].copy(), tmp[1].copy()
            
    if keras:
        tmp = []
        for dataset in [X_train, y_train, X_test, y_test]:
            ans = np.array(dataset).astype('float32')
            tmp.append(ans)
        X_train, y_train, X_test, y_test = tmp[0], tmp[1], tmp[2], tmp[3]
        
    if is_xgb:
        data_dmatrix = xgb.DMatrix(data=X_train, label=y_train)
        return data_dmatrix, X_train, y_train, X_test, y_test
    else:
        return X_train, y_train, X_test, y_test

def run_xgb(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):
    
    # Preproc
    data_dmatrix, X_train, y_train, X_test, y_test = preproc(train, test, target=target, 
                                                             is_xgb=True, imputing_strategy=imputing_strategy)

    # Define random search search space
    reg_alphas = [random.uniform(0.1, 10) for _ in range(n_random_searches)]
    gammas = [random.uniform(0.1, 10) for _ in range(n_random_searches)]
    learning_rates = [random.uniform(0, 1) for _ in range(n_random_searches)]
    
    best_mse = 10e5
    #for reg_alpha, gamma, learning_rate in tqdm(zip(reg_alphas, gammas, learning_rates)):
    for reg_alpha, gamma, learning_rate in zip(reg_alphas, gammas, learning_rates):  # no TQDM

        params = {
            "objective":"reg:squarederror",
            'reg_alpha': reg_alpha,
            'learning_rate': learning_rate, 
            'gamma': gamma
        }
        
        xgb_cv = xgb.cv(dtrain=data_dmatrix, params=params, nfold=5,
                    num_boost_round=50, early_stopping_rounds=None,  # Checked that train and test error do not change
                    as_pandas=True, seed=123)                        # substantially after around 50 boosts
        
        mse = xgb_cv.tail(1)['test-rmse-mean'].values[0]

        if mse < best_mse:
            # CV error
            best_mse = mse
            clf = xgb.XGBRegressor(objective="reg:squarederror",
                    reg_alpha=reg_alpha,
                    gamma=gamma,
                    learning_rate=learning_rate,
                    eval_metric="rmse")
            best_clf = clone(clf)
            # CV Preds
            cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123)
            preds = cross_val_predict(best_clf, X_train, y_train, cv=cv, n_jobs = 1)
            gold = y_train
            # Train on full training data
            best_clf = clone(clf)
            best_clf.fit(X_train, y_train)
            
    return best_clf, best_mse, preds, gold

def run_linreg(train, test, target='cl_combined', top_k=2, imputing_strategy='knn'):
    # Preproc
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target, 
                                              imputing_strategy=imputing_strategy)
    
    # fit multiple polynomial features, did not converge for k > 2 during testing
    degrees = list(range(1, top_k+1)) # [1, 2, 3, 6, 10, 20]
    
    # full search
    best_mse = 10e100
    best_model = None
    preds = None
    gold = None
    for degree in degrees:
    
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123)
        scores = cross_val_score(model, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))
        
        print(mse)

        if mse < best_mse:
            preds = cross_val_predict(model, X_train, y_train, cv=cv, method='predict')
            gold = y_train
            best_mse = mse
            best_degree = degree
            best_model = clone(model)
            # Train on full training data
            best_model.fit(X_train, y_train)
    
    return best_model, best_mse, preds, gold

def run_randomforest(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):
    # Preproc, keep all NAs because tree-based models can handle them
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target, 
                                               imputing_strategy=imputing_strategy)
  
    n_trees = [int(random.uniform(50, 250)) for _ in range(n_random_searches)]
    max_features = [random.sample(['sqrt', 'log2', None], 1)[0] for _ in range(n_random_searches)]
    ccp_alphas = [random.uniform(0, 1) for _ in range(n_random_searches)]
    min_impurity_decreases = [random.uniform(0, 0.25) for _ in range(n_random_searches)]
    
    best_mse = 10e100
    best_model = None
    for n_tree, max_feat, ccp_alpha, min_purity_decrease in zip(n_trees, max_features, ccp_alphas, min_impurity_decreases):
        model = RandomForestRegressor(n_estimators=n_tree,
                                       max_features=max_feat,
                                       ccp_alpha=ccp_alpha,
                                       min_impurity_decrease=min_purity_decrease)
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123)
        scores = cross_val_score(model, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))

        if mse < best_mse:
            preds = cross_val_predict(model, X_train, y_train, cv=cv, method='predict')
            gold = y_train
            best_mse = mse
            best_model = clone(model)
            # Train on full training data
            best_model.fit(X_train, y_train)
    
    return best_model, best_mse, preds, gold

def run_neuralnet(train, test, n_random_searches=10, target='cl_combined', 
                  minmax=False, imputing_strategy='knn'):
    # Preproc, keep all NAs because tree-based models can handle them
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), 
                                                        target=target, 
                                                        keras=True, imputing_strategy=imputing_strategy)
    
    # MinMax for classification problem with sigmoid activation
    if minmax:
        mm_scaler = MinMaxScaler()
        mm_scaler.fit(y_train.reshape(-1, 1))
        y_train = mm_scaler.transform(y_train.reshape(-1, 1))[:, 0]
        
    # Output activation function
    output_activation_function = 'relu' if not minmax else 'sigmoid'
    
    # Loss function
    loss_function = 'mean_squared_error' if not minmax else 'binary_crossentropy'
    
    n_hiddens = [int(random.uniform(1, 5)) for _ in range(n_random_searches)]
    n_units = [int(random.uniform(10, 100)) for _ in range(n_random_searches)]
    dropouts = [random.uniform(0, 0.95) for _ in range(n_random_searches)]
    
    best_mse = 10e100
    best_model = None
    best_n_hidden, best_n_unit, best_dropout = None, None, None
    # define neural network
    for n_hidden, n_unit, dropout in zip(n_hiddens, n_units, dropouts):        
        def create_model():
            # create model
            model = Sequential()
            model.add(Dense(X_train.shape[1], input_dim=X_train.shape[1], activation='sigmoid'))
            model.add(Dropout(dropout))
            # First hidden layer (minimum is 1)
            model.add(Dense(n_unit, input_dim=X_train.shape[1], activation='sigmoid'))
            model.add(Dropout(dropout))
            # Additional layers
            for _ in range(n_hidden-1):
                model.add(Dense(n_unit, input_dim=n_unit, activation='sigmoid'))
                model.add(Dropout(dropout))
            model.add(Dense(1, activation=output_activation_function))

            # Compile model
            model.compile(loss=loss_function, optimizer='adam')
            return model

        callback = EarlyStopping(monitor='loss', patience=4, min_delta=0)
        model = KerasRegressor(build_fn=create_model, epochs=100, batch_size=1, 
                               verbose=0, callbacks=[callback])
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123)
        scores = cross_val_score(model, np.array(X_train.copy()).astype('float32'), 
                                 np.array(y_train.copy()).astype('float32'), 
                                 scoring='neg_mean_squared_error', cv=cv, n_jobs=1)        
        mse = np.absolute(np.mean(scores))
                
        if mse < best_mse:
            preds = cross_val_predict(model, np.array(X_train.copy()).astype('float32'), np.array(y_train.copy()).astype('float32'), cv=cv, method='predict')
            gold = y_train
            best_mse = mse
            best_model = clone(model)
            best_n_hidden, best_n_unit, best_dropout = n_hidden, n_unit, dropout
            # Train on full training data
            best_model.fit(X_train, y_train)
        
    # prepare best model saving because many Keras object can not be pickled as they are
    try:
        d_best_model = best_model.get_params()
        d_best_model['build_fn'] = inspect.getsource(d_best_model['build_fn'])
        d_best_model['n_hidden'] = best_n_hidden
        d_best_model['n_unit'] = best_n_unit
        d_best_model['dropout'] = best_dropout
        
    except:
        d_best_model, preds, gold = None, None, None
    
    return d_best_model, best_mse, preds, gold

def run_elasticnet(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):
    # Preproc
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target,
                                              imputing_strategy=imputing_strategy)

    # Define random search search space
    alphas = [10**(random.uniform(-6, 4)) for _ in range(n_random_searches)]
    l1_ratios = [random.uniform(0, 1) for _ in range(n_random_searches)] 

    best_mse = 10e100
    
    for alpha, l1_ratio in zip(alphas, l1_ratios):

        eNet = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, tol=0.001)
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123) # TODO Discuss

        scores = cross_val_score(eNet, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))
        
        if mse < best_mse:
            preds = cross_val_predict(eNet, X_train, y_train, cv=cv, method='predict')
            gold = y_train
            best_params = {
                'alpha': alpha,
                'l1_ratio': l1_ratio
            }
            best_mse = mse
            # Fit on full training data
            best_eNet = clone(eNet)
            best_eNet.fit(X_train, y_train)
            
    return best_eNet, best_mse, preds, gold

def run_lasso(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):
    # Preproc
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target,
                                              imputing_strategy=imputing_strategy)

    # Define random search search space
    alphas = [10**(random.uniform(-6, 4)) for _ in range(n_random_searches)]

    best_mse = 10e100    
    for alpha in alphas: 
        # MSE error is hard-coded into ElasticNetCV
        eNet = Lasso(alpha=alpha, max_iter=10000, tol=0.001)
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123) # TODO Discuss

        scores = cross_val_score(eNet, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))
        
        if mse < best_mse:
            preds = cross_val_predict(eNet, X_train, y_train, cv=cv, method='predict')
            gold = y_train
            best_params = {
                'alpha': alpha
            }
            best_mse = mse
            # Fit on full training data
            best_eNet = clone(eNet)
            best_eNet.fit(X_train, y_train)
            
    return best_eNet, best_mse, preds, gold

def run_svm(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):    
    # Preproc
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target, 
                                              imputing_strategy=imputing_strategy)
    
    # Init random search
    Cs = [10**random.uniform(-1, 4) for _ in range(n_random_searches)]
    gammas = [10**random.uniform(-9, -1) for _ in range(n_random_searches)]
    epsilons = [10**random.uniform(-4, 0) for _ in range(n_random_searches)]
        
    best_mse = 10e100
    for C, gamma, epsilon in zip(Cs, gammas, epsilons):
        
        svm = SVR(kernel='rbf', gamma=1e-8, C=C, epsilon=epsilon)
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123) 
        scores = cross_val_score(svm, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))
        
        if mse < best_mse:
            preds = cross_val_predict(svm, X_train, y_train, cv=cv, method='predict')
            gold = y_train

            best_params = {
                'C': C,
                'gamma': gamma,
                'epsilon': epsilon            
            }
            
            best_mse = mse
            svm = SVR(kernel='rbf', gamma=gamma, C=C, epsilon=epsilon)
            # Train on full training data
            best_svm = clone(svm)
            best_svm.fit(X_train, y_train)
            
    return best_svm, best_mse, preds, gold

def run_svm(train, test, n_random_searches=10, target='cl_combined', imputing_strategy='knn'):    
    # Preproc
    X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target, 
                                              imputing_strategy=imputing_strategy)
    
    # Init random search
    Cs = [10**random.uniform(-1, 4) for _ in range(n_random_searches)]
    gammas = [10**random.uniform(-9, -1) for _ in range(n_random_searches)]
    epsilons = [10**random.uniform(-4, 0) for _ in range(n_random_searches)]
        
    best_mse = 10e100
    for C, gamma, epsilon in zip(Cs, gammas, epsilons):
        
        svm = SVR(kernel='rbf', gamma=1e-8, C=C, epsilon=epsilon)
        cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=123) 
        scores = cross_val_score(svm, X_train, y_train, scoring='neg_mean_squared_error', cv=cv, n_jobs=1)
        mse = np.absolute(np.mean(scores))
        
        if mse < best_mse:
            preds = cross_val_predict(svm, X_train, y_train, cv=cv, method='predict')
            gold = y_train

            best_params = {
                'C': C,
                'gamma': gamma,
                'epsilon': epsilon            
            }
            
            best_mse = mse
            svm = SVR(kernel='rbf', gamma=gamma, C=C, epsilon=epsilon)
            # Train on full training data
            best_svm = clone(svm)
            best_svm.fit(X_train, y_train)
            
    return best_svm, best_mse, preds, gold

def bootstrap_score(gold, preds, fun=mean_squared_error, n_iter=10000):
    n_obs = len(gold)
    true = fun(gold, preds)
    out = []
    for _ in range(n_iter):
        mask = np.random.randint(n_obs, size=n_obs)
        try:
            tmp = fun(gold[mask], preds[mask])
        except ValueError:
            continue
        out.append(tmp)
    return true, np.quantile(out, 0.025), np.quantile(out, 0.975)

def cap_score(x, upper_bound=5, lower_bound=1):
    """
    Predictions should be capped at the maximum prescribed by the survey scale.
    """
    if x < lower_bound:
        return lower_bound
    elif x > upper_bound:
        return upper_bound
    else:
        return x
    
def metric_score_capping(preds, upper_bound=5, lower_bound=1): 
    return np.array([cap_score(x, upper_bound=upper_bound, lower_bound=lower_bound) for x in preds])

def run_model_training(train, test, target='cl_combined', n_searches=25, ignore_warnings=True, imputing_strategy='knn'):
    
    if ignore_warnings:
        warnings.filterwarnings("ignore")

    dat = dict()
    models = dict()
    
    print('Training random baseline...')
    dat['random'], dat['gold'] = random_baseline(train.copy(), test.copy(), target=target)
    
    print('Training linreg...')
    models['linreg'], _, dat['linreg'], _ = run_lasso(train.copy(), test.copy(), n_random_searches=n_searches, target=target, imputing_strategy=imputing_strategy)
    
    print('Training rf...')
    models['rf'], _, dat['rf'], _ = run_randomforest(train.copy(), test.copy(), n_random_searches=n_searches, target=target, imputing_strategy=imputing_strategy)
    
    print('Training xgb...')
    models['xgb'], _, dat['xgb'], _  = run_xgb(train.copy(), test.copy(), target=target, n_random_searches=n_searches, imputing_strategy=imputing_strategy)
    
    print('Training enet...')
    models['enet'], _, dat['enet'], _ = run_elasticnet(train.copy(), test.copy(), target=target, n_random_searches=n_searches, imputing_strategy=imputing_strategy)
    
    print('Training svn...')
    models['svm'], _, dat['svm'], _  = run_svm(train.copy(), test.copy(), target=target, n_random_searches=n_searches, imputing_strategy=imputing_strategy)

    print('Ensembling...')
    dat['ensemble'] = np.mean([dat['linreg'], dat['rf'], dat['xgb'], dat['enet'], dat['svm']], axis=0)
        
    for method in ['random', 'gold', 'linreg', 'rf', 'xgb', 'enet', 'svm', 'ensemble']:
        #try:
        dat[method] = metric_score_capping(dat[method], upper_bound=5, lower_bound=1)
        #except:
        #    pass
      
    references, estimate, lower, upper = [], [], [], []
    #for method in ['random', 'linreg', 'rf', 'nn', 'nn-minmax', 'xgb', 'enet', 'svm', 'ensemble']:
    for method in ['random', 'linreg', 'rf', 'xgb', 'enet', 'svm', 'ensemble']:
        #try:
        point, l, u = bootstrap_score(dat['gold'], dat[method], 
                                          fun=mean_absolute_error, n_iter=1000)
        references.append(method+'_mae')
        estimate.append(point)
        lower.append(l)
        upper.append(u)
        #except:
        #    pass
                    
    res = pd.DataFrame({
        'reference': references,
        'estimate': estimate,
        'lower_95conf': lower,
        'upper_95conf': upper
    })

    return res, models

def cap_scores_test(xs, lower=1, upper=5):
    return [5 if x>5 else 1 if x<1 else x for x in xs]

def apply_model(prelim, train, test, target='tl1', model_ref='linreg', imputing_strategy='knn'):
    # Preproc
    if model_ref in ['random', 'linreg', 'rf', 'enet', 'svm']:
        X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), target=target, imputing_strategy=imputing_strategy)
    elif model_ref in ['xgb']:
        data_dmatrix, X_train, y_train, X_test, y_test = preproc(train.copy(), test.copy(), 
                                                                 target=target, is_xgb=True, imputing_strategy=imputing_strategy)
    else:
        return None, None
    
    # Get model    
    if model_ref == 'random':
        preds = np.array([np.mean(y_train)]*y_test.shape[0])
        gold = y_test
        return preds, gold
    else:
        model = prelim[target][1][model_ref]
    
    # Get preds
    preds = cap_scores_test(model.predict(X_test[X_train.columns]))
    gold = y_test
    
    return preds, gold