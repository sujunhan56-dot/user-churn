from fastapi import FastAPI
from pydantic import BaseModel
import pickle, json, os, pandas as pd
BASE=os.path.join(os.path.dirname(__file__),'..')
app=FastAPI(title='User Churn Prediction')
_bundle=None
def bundle():
    global _bundle
    if _bundle is None:
        _bundle=pickle.load(open(os.path.join(BASE,'artifacts','model.pkl'),'rb'))
    return _bundle

class Customer(BaseModel):
    tenure:int=12; MonthlyCharges:float=70.0; TotalCharges:float=840.0
    Contract:str='Month-to-month'; InternetService:str='Fiber optic'
    PaymentMethod:str='Electronic check'; service_count:int=2

@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/metrics')
def metrics(): return json.load(open(os.path.join(BASE,'artifacts','metrics.json')))
@app.post('/predict')
def predict(c:Customer):
    b=bundle(); row={col:0.0 for col in b['columns']}
    row['tenure']=c.tenure; row['MonthlyCharges']=c.MonthlyCharges; row['TotalCharges']=c.TotalCharges
    row['avg_monthly']=c.TotalCharges/(c.tenure+1); row['charge_diff']=c.MonthlyCharges-row['avg_monthly']
    row['service_count']=c.service_count
    row['is_monthly']=1.0 if c.Contract=='Month-to-month' else 0.0
    row['is_fiber']=1.0 if c.InternetService=='Fiber optic' else 0.0
    row['is_electronic']=1.0 if c.PaymentMethod=='Electronic check' else 0.0
    for k,v in [('Contract_'+c.Contract,1.0),('InternetService_'+c.InternetService,1.0),('PaymentMethod_'+c.PaymentMethod,1.0)]:
        if k in row: row[k]=v
    X=pd.DataFrame([row])[b['columns']]
    Xin=b['scaler'].transform(X) if b['best']=='logistic' else X
    p=float(b['model'].predict_proba(Xin)[0,1])
    tier='high' if p>=0.7 else 'medium' if p>=0.4 else 'low'
    action={'high':'专属客服挽留+优惠','medium':'定向优惠推送','low':'常规运营'}[tier]
    return {'churn_probability':round(p,4),'tier':tier,'recommended_action':action}
