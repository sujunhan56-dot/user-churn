# 用户流失预测与运营干预

基于 IBM Telco Customer Churn 真实公开数据（7032 条，流失率 26.6%）的用户流失预测系统：特征工程、多模型对比、SHAP 解释、按风险分层给出运营干预建议，FastAPI 接口化。

## 特征工程

- 在网时长分箱（0-1年/1-2年/2-4年/4年+）
- 月均消费、当前月费与历史月均差值（涨价感知）
- 增值服务开通数、月付合约/光纤/电子支票支付标记
- 类别变量 One-Hot 后共 39 维特征

## 模型对比（80/20 分层划分，seed=42）

| 模型 | 测试 AUC | 召回@0.5 | 精确率@0.5 | F1 | 5折CV AUC |
|---|---|---|---|---|---|
| 逻辑回归（类别加权） | 0.8368 | 0.7888 | 0.4950 | 0.6082 | 0.8476 |
| 随机森林（类别加权） | **0.8371** | **0.7914** | 0.5139 | **0.6232** | 0.8454 |
| HistGradientBoosting | 0.8358 | 0.5455 | 0.6201 | 0.5804 | 0.8449 |
| XGBoost | 0.8364 | 0.5321 | 0.6317 | 0.5776 | 0.8457 |

四模型 AUC 接近；类别加权模型召回显著更高，适合流失挽回场景（漏报代价高于误报）。线上模型选随机森林。

## SHAP 解释（XGBoost TreeExplainer）

mean|SHAP| 前五：月付合约 0.773、在网时长 0.317、月费差值 0.232、光纤接入 0.228、月费 0.170。月付合约是最强流失信号，与业务认知一致。

## 运营干预分层（测试集实测）

| 风险层 | 概率区间 | 人数 | 实际流失率 | 干预动作 |
|---|---|---|---|---|
| 高 | ≥0.7 | 336 | 64.3% | 专属客服挽留+优惠 |
| 中 | 0.4-0.7 | 342 | 29.0% | 定向优惠推送 |
| 低 | <0.4 | 729 | 8.1% | 常规运营 |

高风险层人数占 24%，覆盖了测试集多数流失用户，可优先投入挽留资源。

## 运行

```bash
python -m venv .venv && .venv/bin/pip install scikit-learn pandas numpy fastapi uvicorn httpx shap xgboost pytest
.venv/bin/python -m app.model          # 训练并写 artifacts/metrics.json
.venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest tests -q    # 11 测试
```

接口：`GET /health`、`GET /metrics`、`POST /predict`（返回流失概率、风险层、干预建议）。
`/predict` 入参做范围与类别校验（tenure/费用非负、service_count 0-6、合约/接入/支付方式限训练集取值），非法输入返回 422；
在网时长分箱等派生特征在 serving 侧按训练口径重算，避免训练/serving 特征不一致。

## 局限

- 数据为电信行业公开集，迁移到其他行业需重新训练与校准阈值。
- 未做概率校准（Platt/Isotonic），分层阈值为经验值。
- 干预效果未做 A/B 验证，分层只验证了风险区分度。

## 架构

```mermaid
flowchart LR
    A[data/telco.csv<br/>IBM Telco 真实数据 7032 条] --> B[app/model.py<br/>特征工程 39 维]
    B --> C[四模型对比<br/>逻辑回归/随机森林/HistGB/XGBoost]
    C --> D[SHAP 解释<br/>XGBoost TreeExplainer]
    C --> E[artifacts/metrics.json<br/>指标与干预分层]
    C --> F[artifacts/model.pkl<br/>线上模型包]
    F --> G[app/main.py FastAPI<br/>/health /metrics /predict]
    G --> H[流失概率 + 风险层<br/>+ 干预建议]
```

模块划分：`app/model.py` 负责训练（特征工程、模型对比、SHAP、分层统计），
`app/main.py` 只加载模型包做单客户推理，两者通过 `artifacts/` 产物解耦；
重训只需重跑 `python -m app.model`，API 无需改代码。

## 快速开始

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.model            # 训练，写 artifacts/metrics.json + model.pkl
.venv/bin/python -m pytest tests -q      # 11 个测试
.venv/bin/uvicorn app.main:app --port 8000
curl localhost:8000/health
curl localhost:8000/metrics
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"tenure":1,"MonthlyCharges":100,"TotalCharges":100,"Contract":"Month-to-month","InternetService":"Fiber optic","PaymentMethod":"Electronic check","service_count":0}'
```

## 运行示例（实测输出摘录）

以下为本地用 FastAPI TestClient 实际调用 `/predict` 的返回（非截图）：

```text
# 高风险客户：入网 1 个月、月费 100、月付合约、光纤、电子支票、无增值服务
high {'churn_probability': 0.8833, 'tier': 'high', 'recommended_action': '专属客服挽留+优惠'}

# 低风险客户：入网 70 个月、月费 30、两年合约、DSL、银行自动扣款、6 项增值服务
low {'churn_probability': 0.0892, 'tier': 'low', 'recommended_action': '常规运营'}
```

概率经风险层阈值（≥0.7 high / ≥0.4 medium / 其余 low）映射为干预动作；
分层区分度见上文「运营干预分层」表（高层实际流失率 64.3% vs 低层 8.1%）。
