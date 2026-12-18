"""训练/serving 特征一致性与输入校验测试。

回归背景：tenure_group 三列 one-hot 曾在 API 侧从不赋值，
所有客户都被按 0-1y 基线打分；未知类别/负数输入曾被静默接受。
"""
import pandas as pd
from fastapi.testclient import TestClient

from app.main import Customer, app, build_row, bundle, tenure_group_for

c = TestClient(app)


def test_tenure_group_boundaries_match_pd_cut():
    # 与训练侧 pd.cut([-1,12,24,48,72], labels=[...]) 逐点对齐
    labels = ['0-1y', '1-2y', '2-4y', '4y+']
    expected = pd.cut(range(0, 73), [-1, 12, 24, 48, 72], labels=labels)
    for tenure, label in enumerate(expected):
        assert tenure_group_for(tenure) == label, tenure
    assert tenure_group_for(100) == '4y+'  # 超出训练上限归最长一档


def test_build_row_sets_tenure_group_one_hot():
    columns = bundle()['columns']
    row = build_row(Customer(tenure=70), columns)
    assert row['tenure_group_4y+'] == 1.0
    assert row['tenure_group_1-2y'] == 0.0 and row['tenure_group_2-4y'] == 0.0
    # 0-1y 是 drop_first 基线，三列全 0
    row = build_row(Customer(tenure=6), columns)
    assert row['tenure_group_1-2y'] == row['tenure_group_2-4y'] == row['tenure_group_4y+'] == 0.0


def test_build_row_derived_features():
    row = build_row(Customer(tenure=11, MonthlyCharges=80, TotalCharges=600,
                             Contract='Two year', InternetService='DSL',
                             PaymentMethod='Mailed check', service_count=3),
                    bundle()['columns'])
    assert row['avg_monthly'] == 50.0 and row['charge_diff'] == 30.0
    assert row['is_monthly'] == 0.0 and row['is_fiber'] == 0.0 and row['is_electronic'] == 0.0
    assert row['Contract_Two year'] == 1.0 and row['PaymentMethod_Mailed check'] == 1.0


def test_predict_rejects_invalid_input():
    bad = [
        {'tenure': -1},
        {'MonthlyCharges': -5},
        {'TotalCharges': -1},
        {'service_count': 7},
        {'service_count': -1},
        {'Contract': 'Weekly'},
        {'InternetService': 'Satellite'},
        {'PaymentMethod': 'Cash'},
    ]
    for payload in bad:
        assert c.post('/predict', json=payload).status_code == 422, payload


def test_long_tenure_scores_lower_than_same_customer_new():
    base = {'MonthlyCharges': 70, 'TotalCharges': 840, 'Contract': 'Month-to-month',
            'InternetService': 'Fiber optic', 'PaymentMethod': 'Electronic check',
            'service_count': 2}
    new = c.post('/predict', json={**base, 'tenure': 2}).json()
    old = c.post('/predict', json={**base, 'tenure': 70, 'TotalCharges': 70 * 70}).json()
    assert old['churn_probability'] < new['churn_probability']
