import os, json, joblib, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder

TARGET="refund_requested"
DROP=["refund_requested","order_id","customer_id","order_date"]
def _features(df):
    return df.drop(columns=[c for c in DROP if c in df.columns])

def train_models(path="data/processed/orders_model.csv"):
    df=pd.read_csv(path)
    X=_features(df); y=df[TARGET].astype(int)
    X=pd.get_dummies(X,dtype=int)
    X=X.replace([np.inf,-np.inf],np.nan).fillna(0)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    # scale all numeric columns in a training-only pipeline
    lr=Pipeline([("scale",StandardScaler()),("model",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42))])
    rf=RandomForestClassifier(n_estimators=250,min_samples_leaf=2,max_features="sqrt",class_weight="balanced_subsample",oob_score=True,n_jobs=-1,random_state=42)
    models={"logistic_regression":lr,"random_forest":rf}
    try:
        from xgboost import XGBClassifier
        models["xgboost"]=XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.05,subsample=.85,colsample_bytree=.85,
             eval_metric="logloss",random_state=42,n_jobs=2)
    except Exception as e: warnings.warn(f"XGBoost unavailable: {e}")
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    rows=[]; fitted={}
    for name,m in models.items():
        m.fit(X_train,y_train); fitted[name]=m
        p=m.predict_proba(X_test)[:,1]; pred=(p>=.5).astype(int)
        cv_scores=cross_val_score(m,X_train,y_train,cv=cv,scoring="roc_auc",n_jobs=1)
        rows.append({"model":name,"precision":precision_score(y_test,pred,zero_division=0),
            "recall":recall_score(y_test,pred,zero_division=0),"f1":f1_score(y_test,pred,zero_division=0),
            "roc_auc":roc_auc_score(y_test,p),"cv_auc_mean":cv_scores.mean(),"cv_auc_std":cv_scores.std()})
    # RF tuning with 2 x 3 grid; champion selected by CV AUC among fitted baselines.
    grid=GridSearchCV(RandomForestClassifier(random_state=42,class_weight="balanced_subsample",n_jobs=-1),
        {"n_estimators":[150,250,350],"max_depth":[None,8,14]},cv=cv,scoring="roc_auc",n_jobs=1)
    grid.fit(X_train,y_train)
    champion_name=max(rows,key=lambda r:r["cv_auc_mean"])["model"]
    champion=fitted[champion_name]
    # Threshold costs explicitly use held-out set as required by brief.
    probs=champion.predict_proba(X_test)[:,1]
    threshold_rows=[]
    for t in [.2,.3,.4,.5]:
        pred=probs>=t; tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
        threshold_rows.append({"threshold":t,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "precision":precision_score(y_test,pred,zero_division=0),"recall":recall_score(y_test,pred,zero_division=0),
            "f1":f1_score(y_test,pred,zero_division=0),"cost_inr":int(fp*15+fn*120)})
    best=min(threshold_rows,key=lambda r:r["cost_inr"])["threshold"]
    os.makedirs("models",exist_ok=True)
    joblib.dump({"model":lr,"columns":list(X.columns)}, "models/model_v1.pkl")
    joblib.dump({"model":champion,"columns":list(X.columns),"threshold":best,"champion":champion_name}, "models/model_v2.pkl")
    report={"rows":rows,"thresholds":threshold_rows,"threshold":best,"champion":champion_name,
            "split":{"train":len(X_train),"test":len(X_test),"train_positive":int(y_train.sum()),"test_positive":int(y_test.sum())},
            "grid_best_params":grid.best_params_,"grid_best_score":grid.best_score_}
    with open("models/training_summary.json","w") as f: json.dump(report,f,indent=2)
    return report
