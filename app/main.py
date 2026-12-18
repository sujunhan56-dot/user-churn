"""用户流失预测 API。

加载 artifacts/model.pkl（训练见 app/model.py），对单个客户返回
流失概率、风险层（high/medium/low）与运营干预建议。
风险层阈值：>=0.7 high，>=0.4 medium，其余 low。
"""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle, json, os, pandas as pd
BASE=os.path.join(os.path.dirname(__file__),'..')
app=FastAPI(title='User Churn Prediction')
_bundle=None
def bundle():
    global _bundle
    if _bundle is None:
        _bundle=pickle.load(open(os.path.join(BASE,'artifacts','model.pkl'),'rb'))
    return _bundle

def tier_for(probability: float) -> str:
    """把流失概率映射到干预风险层（阈值与训练分层一致）。"""
    return 'high' if probability >= 0.7 else 'medium' if probability >= 0.4 else 'low'

def tenure_group_for(tenure: int) -> str:
    """在网时长分箱，与训练侧 pd.cut([-1,12,24,48,72]) 口径一致。

    pd.cut 默认右闭：12 个月仍属 0-1y，13-24 为 1-2y，25-48 为 2-4y，
    49 起为 4y+（训练数据 tenure 上限 72，超过的线上输入同样归 4y+）。
    """
    if tenure <= 12: return '0-1y'
    if tenure <= 24: return '1-2y'
    if tenure <= 48: return '2-4y'
    return '4y+'

class Customer(BaseModel):
    """单个客户的预测输入；未传字段用默认值（月付/光纤/电子支票）。

    数值字段做范围校验、类别字段限定为训练数据中的取值，
    避免负数或未知类别被静默当作基线类别算出错误概率。
    """
    tenure:int=Field(default=12,ge=0)
    MonthlyCharges:float=Field(default=70.0,ge=0)
    TotalCharges:float=Field(default=840.0,ge=0)
    Contract:Literal['Month-to-month','One year','Two year']='Month-to-month'
    InternetService:Literal['DSL','Fiber optic','No']='Fiber optic'
    PaymentMethod:Literal['Electronic check','Mailed check',
                          'Bank transfer (automatic)','Credit card (automatic)']='Electronic check'
    service_count:int=Field(default=2,ge=0,le=6)

def build_row(c: Customer, columns) -> dict:
    """按训练侧特征工程口径构造单行特征（未提供的字段取 0/基线）。"""
    row={col:0.0 for col in columns}
    row['tenure']=c.tenure; row['MonthlyCharges']=c.MonthlyCharges; row['TotalCharges']=c.TotalCharges
    row['avg_monthly']=c.TotalCharges/(c.tenure+1); row['charge_diff']=c.MonthlyCharges-row['avg_monthly']
    row['service_count']=c.service_count
    row['is_monthly']=1.0 if c.Contract=='Month-to-month' else 0.0
    row['is_fiber']=1.0 if c.InternetService=='Fiber optic' else 0.0
    row['is_electronic']=1.0 if c.PaymentMethod=='Electronic check' else 0.0
    for k in ('Contract_'+c.Contract,'InternetService_'+c.InternetService,
              'PaymentMethod_'+c.PaymentMethod,'tenure_group_'+tenure_group_for(c.tenure)):
        if k in row: row[k]=1.0
    return row

@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/metrics')
def metrics(): return json.load(open(os.path.join(BASE,'artifacts','metrics.json')))
@app.post('/predict')
def predict(c:Customer):
    b=bundle()
    X=pd.DataFrame([build_row(c,b['columns'])])[b['columns']]
    Xin=b['scaler'].transform(X) if b['best']=='logistic' else X
    p=float(b['model'].predict_proba(Xin)[0,1])
    tier=tier_for(p)
    action={'high':'专属客服挽留+优惠','medium':'定向优惠推送','low':'常规运营'}[tier]
    return {'churn_probability':round(p,4),'tier':tier,'recommended_action':action}
