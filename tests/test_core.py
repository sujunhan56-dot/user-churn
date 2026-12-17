from fastapi.testclient import TestClient
from app.main import app
import json
c=TestClient(app)
def test_health(): assert c.get('/health').status_code==200
def test_metrics():
 m=c.get('/metrics').json(); assert m['n']==7032 and m['models']['random_forest']['test_auc']>0.8
def test_predict_high():
 r=c.post('/predict',json={'tenure':1,'MonthlyCharges':100,'TotalCharges':100,'Contract':'Month-to-month','InternetService':'Fiber optic','PaymentMethod':'Electronic check','service_count':0}).json()
 assert 0<=r['churn_probability']<=1 and r['tier'] in ('high','medium','low')
def test_predict_low():
 hi=c.post('/predict',json={'tenure':1,'MonthlyCharges':100,'TotalCharges':100}).json()
 lo=c.post('/predict',json={'tenure':70,'MonthlyCharges':30,'TotalCharges':2100,'Contract':'Two year','InternetService':'DSL','PaymentMethod':'Bank transfer (automatic)','service_count':6}).json()
 assert hi['churn_probability']>lo['churn_probability']
