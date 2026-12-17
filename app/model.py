"""流失预测训练管线：特征工程 → 四模型对比 → SHAP → 干预分层。

数据为 IBM Telco Customer Churn 真实公开数据（data/telco.csv）。
产物：artifacts/metrics.json（指标，可审计）与 artifacts/model.pkl
（线上模型包，含 scaler 与特征列顺序）。直接运行本文件即重训。
"""
import pandas as pd, numpy as np, json, os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix

def load():
    """读数据并做特征工程，返回 (X, y, df)；类别变量 One-Hot 后 39 维。"""
    df=pd.read_csv(os.path.join(os.path.dirname(__file__),'..','data','telco.csv'))
    df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
    df=df.dropna(subset=['TotalCharges']).reset_index(drop=True)
    # feature engineering
    df['tenure_group']=pd.cut(df['tenure'],[-1,12,24,48,72],labels=['0-1y','1-2y','2-4y','4y+'])
    df['avg_monthly']=df['TotalCharges']/(df['tenure']+1)
    df['charge_diff']=df['MonthlyCharges']-df['avg_monthly']
    services=['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    df['service_count']=(df[services]=='Yes').sum(axis=1)
    df['is_monthly']=(df['Contract']=='Month-to-month').astype(int)
    df['is_fiber']=(df['InternetService']=='Fiber optic').astype(int)
    df['is_electronic']=(df['PaymentMethod']=='Electronic check').astype(int)
    y=(df['Churn']=='Yes').astype(int)
    X=df.drop(columns=['customerID','Churn'])
    X=pd.get_dummies(X,columns=[c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])],drop_first=True,dtype=float)
    return X,y,df

def train_all():
    """80/20 分层划分训练四模型，选测试 AUC 最高者落盘并返回指标 dict。"""
    X,y,df=load()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    scaler=StandardScaler().fit(Xtr)
    models={
      'logistic':LogisticRegression(max_iter=1000,class_weight='balanced'),
      'random_forest':RandomForestClassifier(n_estimators=300,max_depth=8,random_state=42,n_jobs=-1,class_weight='balanced'),
      'hist_gb':HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_depth=3,random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models['xgboost']=XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,subsample=0.9,colsample_bytree=0.9,eval_metric='logloss',random_state=42)
    except Exception: pass
    results={}; fitted={}
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    for name,m in models.items():
        Xin=scaler.transform(Xtr) if name=='logistic' else Xtr
        Xtin=scaler.transform(Xte) if name=='logistic' else Xte
        m.fit(Xin,ytr); p=m.predict_proba(Xtin)[:,1]; pred=(p>=0.5).astype(int)
        # threshold for recall>=0.8 on test for reporting intervention tier
        results[name]={'test_auc':round(float(roc_auc_score(yte,p)),4),
          'recall@0.5':round(float(recall_score(yte,pred)),4),
          'precision@0.5':round(float(precision_score(yte,pred)),4),
          'f1@0.5':round(float(f1_score(yte,pred)),4),
          'cv_auc_mean':round(float(cross_val_score(m,Xin if name=='logistic' else X,y,cv=cv,scoring='roc_auc').mean()),4) if name!='logistic' else round(float(cross_val_score(LogisticRegression(max_iter=1000,class_weight='balanced'),scaler.transform(X),y,cv=cv,scoring='roc_auc').mean()),4),
          'confusion':confusion_matrix(yte,pred).tolist()}
        fitted[name]=m
    best=max(results,key=lambda k:results[k]['test_auc'])
    # SHAP on tree model
    shap_info={}
    try:
        import shap
        tree=fitted.get('xgboost') or fitted['hist_gb']
        expl=shap.TreeExplainer(tree)
        sv=expl.shap_values(Xte)
        if isinstance(sv,list): sv=sv[1]
        imp=np.abs(sv).mean(axis=0)
        order=np.argsort(-imp)[:10]
        shap_info={'top_features':[{'feature':str(X.columns[i]),'mean_abs_shap':round(float(imp[i]),4)} for i in order]}
    except Exception as e:
        shap_info={'error':str(e)}
    # intervention tiers using best model
    bm=fitted[best]; p=bm.predict_proba(scaler.transform(Xte) if best=='logistic' else Xte)[:,1]
    tiers={}
    for lo,hi,label in [(0.7,1.01,'high'),(0.4,0.7,'medium'),(0,0.4,'low')]:
        mask=(p>=lo)&(p<hi)
        tiers[label]={'n':int(mask.sum()),'actual_churn_rate':round(float(yte[mask].mean()),4) if mask.sum() else None}
    meta={'dataset':'IBM Telco Customer Churn (real public data)','n':int(len(df)),'churn_rate':round(float(y.mean()),4),
          'features':int(X.shape[1]),'best_model':best,'models':results,'shap':shap_info,'intervention_tiers':tiers,
          'feature_names':list(X.columns)}
    os.makedirs(os.path.join(os.path.dirname(__file__),'..','artifacts'),exist_ok=True)
    json.dump(meta,open(os.path.join(os.path.dirname(__file__),'..','artifacts','metrics.json'),'w'),ensure_ascii=False,indent=2)
    import pickle
    pickle.dump({'model':bm,'scaler':scaler,'best':best,'columns':list(X.columns)},
                open(os.path.join(os.path.dirname(__file__),'..','artifacts','model.pkl'),'wb'))
    return meta

if __name__=='__main__':
    print(json.dumps(train_all(),ensure_ascii=False,indent=2)[:3000])
