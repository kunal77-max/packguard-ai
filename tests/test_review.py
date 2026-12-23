import pytest
from fastapi.testclient import TestClient
from app.main import app
from pathlib import Path
from pypdf import PdfReader
import io
client = TestClient(app)

@pytest.fixture
def original():
    p = Path(__file__).parents[1] / 'samples/powerfuel_bar.pdf'
    return client.post('/api/analyze',files={'files':(p.name,p.read_bytes(),'application/pdf')}).json()

def test_review_is_immutable_and_audited(original):
    parent = original['id']
    d = client.post('/api/review/'+parent,json={'changes':{'batch_number':'TEST123'},'reason':'Verified against artwork'}).json()
    assert d['id'] != parent
    assert d['fields']['batch_number']['value'] == 'TEST123'
    assert d['audit'][0]['before'] == original['fields']['batch_number']
    assert next(f for f in d['findings'] if f['rule_id']=='R05')['status']=='PASS'
    content = client.get('/api/report/'+d['id']+'.pdf').content
    text = '\n'.join(p.extract_text() for p in PdfReader(io.BytesIO(content)).pages)
    assert 'Reviewer transcription' in text and 'TEST123' in text
    sibling = client.post('/api/review/'+parent,json={'changes':{'mrp':'40'},'reason':'Read the printed price'}).json()
    assert sibling['fields']['batch_number'] == original['fields']['batch_number']
    assert len(sibling['audit']) == 1
    second = client.post('/api/review/'+d['id'],json={'changes':{'batch_number':''},'reason':'Value not actually printed'}).json()
    assert len(second['audit']) == 2
    assert next(f for f in second['findings'] if f['rule_id']=='R05')['status'] != 'PASS'

@pytest.mark.parametrize('changes,reason', [({'nutrition':'20'},'Read artwork'), ({},'Read artwork'), ({'mrp':'40'},'   '), ({'mrp':'x'*4001},'Read artwork')])
def test_invalid_corrections(original,changes,reason):
    assert client.post('/api/review/'+original['id'],json={'changes':changes,'reason':reason}).status_code == 400

def test_missing_review():
    assert client.post('/api/review/missing',json={'changes':{'mrp':'40'},'reason':'Read artwork'}).status_code==404

def test_precautionary_allergen_preserved(original):
    d=client.post('/api/review/'+original['id'],json={'changes':{'allergen_declaration':'May contain milk and nuts'},'reason':'Transcribed full warning'}).json()
    assert d['fields']['allergen_declaration']['precautionary']
    assert d['fields']['allergen_declaration']['direct']==[]
    assert d['audit'][0]['source']=='manual_transcription'
