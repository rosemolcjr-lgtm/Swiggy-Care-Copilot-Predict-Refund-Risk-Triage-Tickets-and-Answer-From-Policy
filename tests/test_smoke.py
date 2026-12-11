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
