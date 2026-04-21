import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.metrics import classification_report, roc_auc_score

RANDOM_STATE = 42


def _regression_metrics(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    return {
        'RMSE': float(np.sqrt(mean_squared_error(y_test, y_pred))),
        'MAE':  float(mean_absolute_error(y_test, y_pred)),
        'R2':   float(r2_score(y_test, y_pred)),
        'pipeline': pipeline,
    }


def train_regression_models(X_train, X_test, y_train, y_test, preprocessor):
    estimators = {
        'LinearRegression': LinearRegression(),
        'DecisionTree':     DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        'RandomForest':     RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        'KNN':              KNeighborsRegressor(n_neighbors=7),
        'SVM':              SVR(kernel='rbf', C=1.0),
    }
    results = {}
    for name, est in estimators.items():
        pipe = Pipeline([('pre', preprocessor), ('model', est)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
        pipe.fit(X_train, y_train)
        metrics = _regression_metrics(pipe, X_test, y_test)
        metrics['CV_RMSE_mean'] = float(-cv_scores.mean())
        metrics['CV_RMSE_std']  = float(cv_scores.std())
        results[name] = metrics
        print(f"{name}: RMSE={metrics['RMSE']:.3f}  R2={metrics['R2']:.3f}  CV-RMSE={metrics['CV_RMSE_mean']:.3f}")
    return results


def train_classification_models(X_train, X_test, y_train, y_test, preprocessor):
    estimators = {
        'LogisticRegression': LogisticRegression(max_iter=500, class_weight='balanced', random_state=RANDOM_STATE),
        'DecisionTree':       DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        'RandomForest':       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_STATE),
        'KNN':                KNeighborsClassifier(n_neighbors=7),
        'SVM':                SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE),
    }
    results = {}
    for name, est in estimators.items():
        pipe = Pipeline([('pre', preprocessor), ('model', est)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='f1_macro')
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(est, 'predict_proba') else None
        results[name] = {
            'report':        classification_report(y_test, y_pred, output_dict=True),
            'AUC':           float(roc_auc_score(y_test, y_prob)) if y_prob is not None else None,
            'CV_F1_mean':    float(cv_scores.mean()),
            'CV_F1_std':     float(cv_scores.std()),
            'pipeline':      pipe,
            'y_pred':        y_pred,
        }
        print(f"{name}: F1-macro={results[name]['report']['macro avg']['f1-score']:.3f}  AUC={results[name]['AUC']}")
    return results
