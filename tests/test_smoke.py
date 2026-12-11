import pandas as pd
from src.data import clean_orders
from src.text import clean_text, classify_ticket
from src.rag import section_chunks
from src.memory import Memory
from src.agent import run_agent

def test_core_acceptance():
    raw = pd.read_csv('data/raw/orders.csv')
    clean = clean_orders(raw)
    assert len(clean) == 4000
    assert clean.isna().sum().sum() == 0
    assert not clean.order_id.duplicated().any()
    assert len(section_chunks(open('data/raw/policies.md').read())) == 12
    assert classify_ticket('my order has not arrived and it is late')[0] == 'late_delivery'
    assert 'ORD000123' not in clean_text('Late order #ORD000123 https://example.com @help #tag')
    m = Memory(); m.add('user', 'Hi, I am Aarav from Pune.')
    assert m.key_facts.get('name') == 'Aarav' and m.key_facts.get('city') == 'Pune'
    a = run_agent('ORD999999 never reached me', Memory())
    assert len(a['trace']) == 1 and a['trace'][0]['action'] == 'get_order_details'
    assert not run_agent('Where is ORD00026?', Memory())['trace']


def test_part_b_advanced_artifacts():
    import json
    from src.predict import RISK_THRESHOLD, load_model
    summary = json.load(open('models/training_summary.json', encoding='utf-8'))
    assert summary['tuning']['rf_combinations'] == 9
    assert summary['tuning']['xgb_combinations'] == 10
    assert len(summary['thresholds']) == 4
    assert summary['risk_threshold'] == RISK_THRESHOLD
    assert summary['regularisation'][0]['penalty'] == 'L2'
    assert summary['regularisation'][1]['penalty'] == 'L1'
    assert len(summary['rf_impurity_top10']) == 10
    assert len(summary['rf_permutation_top10']) == 10
    assert {x['group'] for x in summary['fairness']['groups']} == {'Metro', 'Tier-2'}
    assert load_model('v1') is not None
    assert load_model('v2') is not None


def test_predict_one_uses_saved_champion():
    import pandas as pd
    from src.predict import predict_one
    row = pd.read_csv('data/processed/orders_clean.csv').iloc[0].to_dict()
    probability = predict_one(row)
    assert 0.0 <= probability <= 1.0


def test_batch_and_realtime_predictions_match(tmp_path):
    import numpy as np
    import pandas as pd
    from src.predict import predict_one, predict_batch
    orders = pd.read_csv('data/processed/orders_clean.csv').head(20)
    input_path = tmp_path / 'orders.csv'
    output_path = tmp_path / 'predictions.csv'
    orders.to_csv(input_path, index=False)
    batch = predict_batch(str(input_path), str(output_path))
    single = np.array([predict_one(row) for row in orders.to_dict('records')])
    assert np.allclose(batch['refund_risk_probability'].to_numpy(), single, atol=1e-9)
