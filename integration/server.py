from __future__ import annotations

import base64
import importlib.util
import json
import mimetypes
import sqlite3
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB = HERE / 'web'
DB = HERE / 'demo.sqlite3'
MAX_BODY = 14 * 1024 * 1024

MODELS = [
    {'key':'fire_smoke','name':'Fire & Smoke','category':'Safety','icon':'◉','color':'coral','description':'Detect fire, smoke and safe scenes from an uploaded image.','source':'Indoor image benchmark; research prototype.'},
    {'key':'smart_parking','name':'Smart Parking','category':'Mobility','icon':'▦','color':'blue','description':'Classify a single cropped parking stall as free or occupied.','source':'PKLot public dataset; expects a crop of one stall.'},
    {'key':'sales_prediction','name':'Sales Prediction','category':'Commerce','icon':'↗','color':'violet','description':'Forecast daily revenue for the next 1–60 days.','source':'Online Retail II, UK, 2009–2011; demonstration data.'},
    {'key':'crowd_prediction','name':'Crowd Prediction','category':'Operations','icon':'◌','color':'mint','description':'Forecast hourly pedestrian counts using date, station and weather.','source':'Würzburg street counters; proxy for mall footfall.'},
    {'key':'recommendation','name':'Recommendations','category':'Commerce','icon':'✳','color':'amber','description':'Recommend repeat purchases and related products from order history.','source':'Instacart product IDs; demonstration data.'},
    {'key':'waste_detection','name':'Waste Management','category':'Sustainability','icon':'♻','color':'lime','description':'Detect waste objects and their bounding boxes in an image.','source':'One-class waste detector; does not measure bin fill.'},
]
MODEL_BY_KEY = {m['key']:m for m in MODELS}

EVALUATION = {
 'fire_smoke': {'primary':'88.9%','primary_label':'Argmax accuracy','metrics':[('Argmax accuracy','88.9%'),('Macro F1','0.886'),('Fire recall (threshold)','90.8%'),('Threshold accuracy','86.2%')],'protocol':'1,486 held-out images. Research model; not certified for life safety.'},
 'smart_parking': {'primary':'86.42%','primary_label':'Test accuracy','metrics':[('Accuracy','86.42%'),('Busy precision','80.42%'),('Busy recall','96.28%'),('ROC AUC','0.9027')],'protocol':'Balanced, date-held-out subset of 5,000 stall crops. Does not locate stalls in full frames.'},
 'sales_prediction': {'primary':'26.5%','primary_label':'Holdout WAPE','metrics':[('WAPE','26.5%'),('MAE','11,635'),('RMSE','21,811')],'protocol':'Last 90 days held out from UK Online Retail II; not mall sales.'},
 'crowd_prediction': {'primary':'154.40','primary_label':'Validation MAE · people/hour','metrics':[('MAE','154.40 people/hour'),('RMSE','320.15 people/hour')],'protocol':'Chronological validation on Würzburg street counters; not mall entry counts.'},
 'recommendation': {'primary':'0.2388','primary_label':'Precision@10','metrics':[('Precision@10','0.2388'),('Recall@10','0.2958')],'protocol':'Offline time-split test on 20,000 Instacart customers; no A/B test.'},
 'waste_detection': {'primary':'Pending','primary_label':'Run held-out evaluation','metrics':[],'protocol':'Generic one-class waste detector; labeled waste classes are mapped to one class for evaluation.'},
}
try:
    w = json.loads((HERE/'waste_evaluation.json').read_text(encoding='utf-8'))
    m = w['metrics']
    EVALUATION['waste_detection'] = {'primary':f"{m['map50_95']:.3f}",'primary_label':'mAP@0.5:0.95 · class agnostic','metrics':[('Precision',f"{m['precision']:.3f}"),('Recall',f"{m['recall']:.3f}"),('mAP@0.5',f"{m['map50']:.3f}"),('mAP@0.5:0.95',f"{m['map50_95']:.3f}")],'protocol':f"{w['images']} held-out images, {w['instances']} objects. {w['note']}"}
except (OSError, ValueError, KeyError):
    pass


def connect():
    con = sqlite3.connect(DB, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute('''CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, model_key TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, input_json TEXT NOT NULL,
        result_json TEXT NOT NULL, data_note TEXT NOT NULL)''')
    con.commit()
    return con


def import_model(name, relpath):
    path = ROOT / relpath
    if name in {'mall_sales_predictor','mall_crowd_predictor'}:
        # Both projects ship a sibling preprocessing.py. Bind to the matching folder.
        sys.modules.pop('preprocessing', None)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@threading.Lock()
def _noop_lock():
    pass

_fire_lock = threading.Lock()
_fire_model = None
_waste_model = None
_waste_lock = threading.Lock()


def get_fire_model():
    global _fire_model
    if _fire_model is None:
        with _fire_lock:
            if _fire_model is None:
                mod = import_model('mall_fire_predictor', Path('deployment model/deployment model/use_model.py'))
                _fire_model = mod.FireSmokeSafePredictor(str(ROOT/'deployment model/deployment model'))
    return _fire_model


def get_waste_model():
    global _waste_model
    if _waste_model is None:
        with _waste_lock:
            if _waste_model is None:
                from ultralytics import YOLO
                _waste_model = YOLO(str(ROOT/'Waste_Detection/Waste_Detection/models/best.pt'))
    return _waste_model


def infer(model_key, payload, image_bytes=None, image_name='upload.jpg'):
    if model_key not in MODEL_BY_KEY:
        raise ValueError('Select one of the six available models.')
    if model_key in {'fire_smoke','smart_parking','waste_detection'}:
        if not image_bytes:
            raise ValueError('Upload an image to run this model.')
        ext = Path(image_name).suffix or '.jpg'
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(image_bytes)
            image_path = Path(f.name)
        try:
            if model_key == 'fire_smoke':
                return get_fire_model().predict(str(image_path))
            if model_key == 'smart_parking':
                mod = import_model('mall_parking_predictor', Path('smart/Smart_Parking/src/predict.py'))
                return mod.predict_parking(str(image_path), parking_space_id='DEMO-SPACE-01')
            model = get_waste_model()
            outputs = model.predict(source=str(image_path), conf=0.25, verbose=False)
            detections = []
            for output in outputs:
                for box in output.boxes:
                    idx = int(box.cls.item())
                    detections.append({'class':output.names[idx], 'confidence':round(float(box.conf.item()),4), 'box_xyxy':[round(float(x),1) for x in box.xyxy[0].tolist()]})
            return {'detected_objects':len(detections),'detections':detections,'note':'Object detections do not measure bin fullness or pickup need.'}
        finally:
            image_path.unlink(missing_ok=True)
    if model_key == 'sales_prediction':
        mod=import_model('mall_sales_predictor',Path('Sales_Prediction (1)/Sales_Prediction/predict.py'))
        result=mod.forecast_sales(int(payload.get('days_ahead',7)),payload.get('as_of') or None)
        if result.get('status')!='success': raise ValueError(result.get('message','Sales prediction failed.'))
        return result
    if model_key == 'crowd_prediction':
        mod=import_model('mall_crowd_predictor',Path('Crowd/Crowd/predict.py'))
        return {'predicted_visitors':mod.predict_visitors(payload)}
    if model_key == 'recommendation':
        mod=import_model('mall_recommendation_predictor',Path('Recommendation_Final (1)/Recommendation/predict.py'))
        return mod.recommend(payload.get('order_history',[]),int(payload.get('k',10)),int(payload.get('n_discover',2)))
    raise ValueError('Unsupported model.')


def summary():
    with connect() as con:
        rows=con.execute('SELECT model_key, status, created_at FROM runs ORDER BY created_at').fetchall()
    today=datetime.now(timezone.utc).date().isoformat()
    counts={m['key']:0 for m in MODELS}
    successful=0
    daily={}
    for r in rows:
        counts[r['model_key']]=counts.get(r['model_key'],0)+1
        successful += int(r['status']=='success')
        day=r['created_at'][:10]
        daily.setdefault(day,{'total':0,'successful':0})
        daily[day]['total']+=1; daily[day]['successful']+=int(r['status']=='success')
    return {'models':MODELS,'total_runs':len(rows),'runs_today':sum(1 for r in rows if r['created_at'][:10]==today),'success_rate':round(successful/len(rows)*100,1) if rows else None,'model_runs':counts,'daily_runs':daily,'evaluations':EVALUATION,'latest_at':rows[-1]['created_at'] if rows else None}


def get_runs(model_key=None, limit=100):
    with connect() as con:
        if model_key and model_key in MODEL_BY_KEY:
            rows=con.execute('SELECT * FROM runs WHERE model_key=? ORDER BY created_at DESC LIMIT ?', (model_key,limit)).fetchall()
        else:
            rows=con.execute('SELECT * FROM runs ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
    out=[]
    for r in rows:
        out.append({'id':r['id'],'model_key':r['model_key'],'model_name':MODEL_BY_KEY.get(r['model_key'],{}).get('name',r['model_key']),'status':r['status'],'created_at':r['created_at'],'input':json.loads(r['input_json']),'result':json.loads(r['result_json']),'data_note':r['data_note']})
    return out


def save_run(model_key,payload,result,status):
    model=MODEL_BY_KEY[model_key]
    with connect() as con:
        con.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?)',(str(uuid.uuid4()),model_key,status,datetime.now(timezone.utc).isoformat(),json.dumps(payload,ensure_ascii=False,default=str),json.dumps(result,ensure_ascii=False,default=str),model['source']))


def chat_reply(message):
    q=message.lower()
    data=summary()
    if any(k in q for k in ['hello','hi','hey','good morning']):
        return 'Hello! I’m the Intelligent Mall assistant. I can explain the six AI modules, summarize evaluation results, or review recent activity.'
    if any(k in q for k in ['how many','available models','which models','list models','modules']):
        return 'The demo includes: '+', '.join(m['name'] for m in MODELS)+'.'
    if any(k in q for k in ['latest','recent','activity','run history','last run']):
        runs=get_runs(limit=5)
        if not runs: return 'There are no model runs yet. Open AI Models, choose a module, and submit a demo input to create the first activity record.'
        return 'Recent activity: '+ '; '.join(f"{r['model_name']} — {r['status']} at {r['created_at'][:16].replace('T',' ')} UTC" for r in runs[:4])+'.'
    if any(k in q for k in ['how many runs','total runs','success rate','today']):
        return f"There are {data['total_runs']} recorded runs, {data['runs_today']} today. The successful-run rate is {data['success_rate']}%" if data['success_rate'] is not None else 'No runs have been recorded yet, so there is no success rate to calculate.'
    keymap={'fire':'fire_smoke','smoke':'fire_smoke','parking':'smart_parking','sales':'sales_prediction','revenue':'sales_prediction','crowd':'crowd_prediction','footfall':'crowd_prediction','recommend':'recommendation','waste':'waste_detection','recycling':'waste_detection'}
    for word,key in keymap.items():
        if word in q:
            item=MODEL_BY_KEY[key]; ev=EVALUATION[key]
            metrics='; '.join(f'{k}: {v}' for k,v in ev['metrics']) or 'Evaluation is ready to run.'
            count=data['model_runs'].get(key,0)
            return f"{item['name']}: {item['description']} Evaluation: {metrics}. {ev['protocol']} Recorded demo runs: {count}."
    if any(k in q for k in ['evaluation','accuracy','metric','performance','precision','recall']):
        return 'Evaluation is reported separately per model because the datasets and metrics differ. '+ ' '.join(f"{m['name']}: {EVALUATION[m['key']]['primary_label']} {EVALUATION[m['key']]['primary']}." for m in MODELS)
    return 'I can help with module descriptions, evaluation metrics, dataset limitations, and recent demo runs. Try “Show crowd metrics” or “How many runs today?”'


class Handler(BaseHTTPRequestHandler):
    server_version='IntelligentMallDemo/1.0'
    def log_message(self,fmt,*args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")
    def send_json(self,obj,status=200):
        body=json.dumps(obj,ensure_ascii=False,default=str).encode('utf-8')
        self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def read_json(self):
        n=int(self.headers.get('Content-Length','0'))
        if n>MAX_BODY: raise ValueError('Request is too large (14 MB limit).')
        return json.loads(self.rfile.read(n) or b'{}')
    def do_GET(self):
        parsed=urlparse(self.path)
        if parsed.path=='/api/health': return self.send_json({'status':'ok','models':len(MODELS)})
        if parsed.path=='/api/summary': return self.send_json(summary())
        if parsed.path=='/api/evaluation': return self.send_json({'models':MODELS,'evaluations':EVALUATION})
        if parsed.path=='/api/runs':
            query=parse_qs(parsed.query); return self.send_json({'runs':get_runs(query.get('model',[None])[0])})
        rel='index.html' if parsed.path=='/' else parsed.path.lstrip('/')
        target=(WEB/rel).resolve()
        if not target.is_relative_to(WEB.resolve()) or not target.is_file(): return self.send_error(404)
        content=target.read_bytes(); ctype=mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
        if ctype.startswith('text/') or ctype in {'application/javascript','application/json'}: ctype+='; charset=utf-8'
        self.send_response(200); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(content))); self.end_headers(); self.wfile.write(content)
    def do_POST(self):
        parsed=urlparse(self.path)
        try:
            payload=self.read_json()
            if parsed.path=='/api/run':
                key=payload.get('model_key'); model=MODEL_BY_KEY.get(key)
                if not model: return self.send_json({'error':'Choose one of the six available models.'},400)
                user_input=payload.get('payload') or {}
                image=None
                if payload.get('image_data'):
                    encoded=payload['image_data'].split(',',1)[-1]
                    image=base64.b64decode(encoded,validate=True)
                try:
                    result=infer(key,user_input,image,payload.get('image_name','upload.jpg'))
                    save_run(key,user_input,result,'success')
                    return self.send_json({'status':'success','model':model['name'],'result':result})
                except Exception as exc:
                    save_run(key,user_input,{'error':str(exc)},'error')
                    return self.send_json({'status':'error','error':str(exc)},422)
            if parsed.path=='/api/chat':
                message=str(payload.get('message','')).strip()
                if not message: return self.send_json({'error':'Enter a message.'},400)
                return self.send_json({'reply':chat_reply(message)})
            return self.send_json({'error':'Endpoint not found.'},404)
        except Exception as exc:
            return self.send_json({'error':str(exc)},400)


def main(host='127.0.0.1',port=8501):
    connect().close()
    server=ThreadingHTTPServer((host,port),Handler)
    print(f'Intelligent Mall is ready at http://{host}:{port}')
    try: server.serve_forever()
    except KeyboardInterrupt: print('\nServer stopped.')
    finally: server.server_close()

if __name__=='__main__': main()
