"""Reproducible smoke evaluation, not a population accuracy estimate.
Run: python tools/evaluate.py --out evaluation
Includes model startup in the first OCR case. Uses default escalation and unknown fat source.
"""
import sys, json, time, platform, hashlib, argparse
from pathlib import Path
from importlib.metadata import version
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from packguard.pipeline import analyze
from packguard.report import build_pdf_report
from app.main import serialize
p=argparse.ArgumentParser();p.add_argument('--out',default='evaluation');a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
samples=Path(__file__).resolve().parents[1]/'samples'
cases=[(p.stem,[p]) for p in sorted((samples/'crosscheck').glob('*.pdf'))]
cases += [('powerfuel',[samples/'powerfuel_bar.pdf']),('noice',[samples/'noice_front.jpg',samples/'noice_back.jpg']),('puffs',[samples/'puffs_front.jpeg',samples/'puffs_back.jpeg'])]
results=[]
for name,paths in cases:
    start=time.perf_counter()
    result=analyze([str(p) for p in paths])
    elapsed=round(time.perf_counter()-start,3)
    d=serialize(result,name);d['seconds']=elapsed;d['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/(name+'.json')).write_text(json.dumps(d,indent=2))
    build_pdf_report(str(out/(name+'.pdf')),result.report,result.explanations,pkg=result.pkg,sources=result.files,from_ocr=result.from_ocr)
    row={'case':name,'seconds':elapsed,'overall':d['overall'],**d['counts'],'nutrition_rows':len(d['nutrition']),'coverage':d['coverage']}
    results.append(row);print(json.dumps(row),flush=True)
    (out/'summary.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'versions':{n:version(n) for n in ['rapidocr-onnxruntime','onnxruntime','fastapi','pymupdf']},'cases':results},indent=2))
