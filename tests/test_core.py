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

from app.main import tier_for

def test_tier_boundaries():
    # 阈值边界：0.7/0.4 本身归入更高一层，与训练分层口径一致
    assert tier_for(0.7) == 'high' and tier_for(0.99) == 'high'
    assert tier_for(0.4) == 'medium' and tier_for(0.6999) == 'medium'
    assert tier_for(0.0) == 'low' and tier_for(0.3999) == 'low'

def test_metrics_structure():
    m = c.get('/metrics').json()
    assert m['features'] == 39 and m['best_model'] in m['models']
    tiers = m['intervention_tiers']
    # 三层人数之和等于测试集大小，且实际流失率随风险层单调递减
    assert sum(t['n'] for t in tiers.values()) == 1407
    assert tiers['high']['actual_churn_rate'] > tiers['medium']['actual_churn_rate'] > tiers['low']['actual_churn_rate']
