from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import tempfile
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = Path(__file__).with_name('demo.sqlite3')

MODELS = {
    'Fire & Smoke': {'key': 'fire_smoke', 'source': 'Indoor image dataset; research prototype'},
    'Smart Parking': {'key': 'smart_parking', 'source': 'PKLot public dataset; cropped stall classification'},
    'Sales Prediction': {'key': 'sales_prediction', 'source': 'Online Retail II, UK 2009–2011 (demo only)'},
    'Crowd Prediction': {'key': 'crowd_prediction', 'source': 'Würzburg street counters (mall proxy)'},
    'Recommendation System': {'key': 'recommendation', 'source': 'Instacart product IDs (demo only)'},
    'Waste Management': {'key': 'waste_detection', 'source': 'Object detector weights; not a calibrated fill sensor'},
}


def db():
    con = sqlite3.connect(DB)
    con.execute('''CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, model_key TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, input_json TEXT NOT NULL, result_json TEXT NOT NULL,
        data_note TEXT NOT NULL)''')
    con.commit()
    return con


def record(name, payload, result, status='success'):
    with db() as con:
        con.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?)', (
            str(uuid.uuid4()), MODELS[name]['key'], status,
            datetime.now(timezone.utc).isoformat(), json.dumps(payload, ensure_ascii=False),
            json.dumps(result, ensure_ascii=False, default=str), MODELS[name]['source']))


def import_from(name, path):
    path = ROOT / path
    # Sales and crowd both ship a sibling module named preprocessing.py.
    # Drop the prior alias so each predictor binds to its own feature builder.
    if name in {'mall_sales_predictor', 'mall_crowd_predictor'}:
        sys.modules.pop('preprocessing', None)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@st.cache_resource
def get_fire_predictor():
    mod = import_from('mall_fire_predictor', Path('deployment model/deployment model/use_model.py'))
    return mod.FireSmokeSafePredictor(str(ROOT / 'deployment model/deployment model'))


@st.cache_resource
def get_waste_model():
    from ultralytics import YOLO
    return YOLO(str(ROOT / 'Waste_Detection/Waste_Detection/models/best.pt'))


def image_prediction(name, uploaded):
    suffix = Path(uploaded.name).suffix or '.jpg'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        image_path = tmp.name
    try:
        if name == 'Fire & Smoke':
            return get_fire_predictor().predict(image_path)
        if name == 'Smart Parking':
            mod = import_from('mall_parking_predictor', Path('smart/Smart_Parking/src/predict.py'))
            return mod.predict_parking(image_path, parking_space_id='DEMO-SPACE-01')
        if name == 'Waste Management':
            model = get_waste_model()
            outputs = model.predict(source=image_path, conf=0.25, verbose=False)
            detections = []
            for output in outputs:
                for box in output.boxes:
                    idx = int(box.cls.item())
                    detections.append({'class': output.names[idx], 'confidence': round(float(box.conf.item()), 4),
                                       'box_xyxy': [round(float(x), 1) for x in box.xyxy[0].tolist()]})
            return {'detected_objects': len(detections), 'detections': detections,
                    'note': 'Object detections do not measure bin fullness or pickup need.'}
    finally:
        Path(image_path).unlink(missing_ok=True)
    raise RuntimeError('No image predictor available for this model.')


def run_model(name, payload, uploaded=None):
    if name in ('Fire & Smoke', 'Smart Parking', 'Waste Management'):
        if not uploaded:
            raise ValueError('Upload an image first.')
        return image_prediction(name, uploaded)
    if name == 'Sales Prediction':
        mod = import_from('mall_sales_predictor', Path('Sales_Prediction (1)/Sales_Prediction/predict.py'))
        result = mod.forecast_sales(payload['days_ahead'], payload.get('as_of') or None)
        if result.get('status') != 'success':
            raise RuntimeError(result.get('message', 'Sales model error'))
        return result
    if name == 'Crowd Prediction':
        mod = import_from('mall_crowd_predictor', Path('Crowd/Crowd/predict.py'))
        return {'predicted_visitors': mod.predict_visitors(payload)}
    if name == 'Recommendation System':
        mod = import_from('mall_recommendation_predictor', Path('Recommendation_Final (1)/Recommendation/predict.py'))
        return mod.recommend(payload['order_history'], payload['k'], payload['n_discover'])
    raise ValueError('Unknown model')


st.set_page_config(page_title='Intelligent Mall AI', page_icon='🏬', layout='wide')
st.title('🏬 Intelligent Mall — AI Demo')
st.caption('مشروع تخرج تجريبي • النتائج محفوظة محليًا في SQLite • استخدموا نتائج النماذج كعرض توضيحي فقط')
page = st.sidebar.radio('القائمة', ['تشغيل الموديلات', 'السجل', 'Evaluation'])

if page == 'تشغيل الموديلات':
    name = st.selectbox('اختاري الموديل', list(MODELS))
    st.info(f"مصدر/حدود البيانات: {MODELS[name]['source']}")
    uploaded = None
    with st.form('run_form'):
        payload = {}
        if name in ('Fire & Smoke', 'Smart Parking', 'Waste Management'):
            uploaded = st.file_uploader('ارفعي صورة', type=['jpg','jpeg','png','webp'])
            if name == 'Smart Parking':
                st.caption('ارفعي crop لموقف واحد، مش صورة الكاميرا كاملة.')
        elif name == 'Sales Prediction':
            payload['days_ahead'] = st.slider('أيام التنبؤ', 1, 60, 7)
            payload['as_of'] = st.text_input('تاريخ نهاية التاريخ التاريخي (اختياري YYYY-MM-DD)')
        elif name == 'Crowd Prediction':
            payload['date'] = st.date_input('التاريخ', value=date(2024, 9, 16)).isoformat()
            payload['hour'] = st.slider('الساعة', 0, 23, 12)
            payload['streetname'] = st.selectbox('محطة العد من بيانات التدريب', ['Schoenbornstrasse','Kaiserstrasse','Spiegelstrasse'])
            payload['temperature'] = st.number_input('الحرارة °C', -20.0, 50.0, 20.0)
            payload['weather_condition'] = st.text_input('حالة الطقس', 'partly-cloudy-day')
            payload['incidents'] = st.text_input('الحوادث', 'no_incident')
        elif name == 'Recommendation System':
            raw = st.text_area('تاريخ الطلبات بصيغة JSON (قوائم product IDs)', '[[24852, 13176], [24852, 21137, 47209]]')
            payload['k'] = st.slider('عدد التوصيات', 1, 20, 10)
            payload['n_discover'] = st.slider('عدد منتجات الاكتشاف', 0, payload['k'], min(2, payload['k']))
        submitted = st.form_submit_button('شغّلي الموديل', type='primary')
    if submitted:
        try:
            if name == 'Recommendation System':
                payload['order_history'] = json.loads(raw)
            if uploaded is not None:
                payload['image_filename'] = uploaded.name
            result = run_model(name, payload, uploaded)
            record(name, payload, result)
            st.success('اكتمل التشغيل وحُفظ في السجل.')
            st.json(result)
            if name == 'Fire & Smoke':
                st.warning('هذا النموذج تجريبي وغير معتمد لاتخاذ قرارات سلامة أو أمن حقيقية.')
        except Exception as exc:
            record(name, payload, {'error': str(exc)}, 'error')
            st.error(str(exc))

elif page == 'السجل':
    with db() as con:
        rows = con.execute('SELECT created_at, model_key, status, data_note, input_json, result_json FROM runs ORDER BY created_at DESC LIMIT 100').fetchall()
    if rows:
        import pandas as pd
        st.dataframe(pd.DataFrame(rows, columns=['وقت UTC','الموديل','الحالة','مصدر البيانات','المدخلات','النتيجة']), use_container_width=True)
        st.download_button('تنزيل السجل CSV', pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'), 'mall_runs.csv', 'text/csv')
    else:
        st.info('لسه مفيش تشغيلات محفوظة.')

else:
    st.header('Model Evaluation')
    st.write('المقاييس التالية من تقارير النماذج الموجودة؛ كل مقياس على بيانات واختبار مختلفين، فلا تقارنوا النسب بين الموديلات مباشرة.')
    cols = st.columns(3)
    waste_eval_path = Path(__file__).with_name('waste_evaluation.json')
    if waste_eval_path.exists():
        waste_eval = json.loads(waste_eval_path.read_text(encoding='utf-8'))['metrics']
        waste_headline = f"mAP@0.5:0.95 {waste_eval['map50_95']:.3f}"
        waste_detail = f"Precision {waste_eval['precision']:.3f}; Recall {waste_eval['recall']:.3f}; mAP50 {waste_eval['map50']:.3f}; 60 صورة، فئة waste موحّدة"
    else:
        waste_headline = 'جاهز للتشغيل'
        waste_detail = 'شغّلي python integration/evaluate_waste.py؛ التقييم يوحّد أنواع المخلفات لفئة waste واحدة'
    metrics = [
        ('Fire & Smoke', 'Accuracy 88.9%', 'Argmax macro-F1 0.886؛ threshold: accuracy 86.2% وfire recall 90.8%'),
        ('Smart Parking', 'Accuracy 86.42%', 'Balanced held-out subset; Busy recall 96.28%'),
        ('Sales Prediction', 'WAPE 26.5%', 'Hold-out آخر 90 يومًا من بيانات Retail II'),
        ('Crowd Prediction', 'MAE 154.40', 'RMSE 320.15 شخص/ساعة؛ validation زمني على Würzburg'),
        ('Recommendation', 'Precision@10 0.2388', 'Recall@10 0.2958؛ offline على 20,000 عميل Instacart'),
        ('Waste', waste_headline, waste_detail),
    ]
    for i, (model, headline, detail) in enumerate(metrics):
        with cols[i % 3]:
            st.subheader(model)
            st.metric('المقياس المتاح', headline)
            st.caption(detail)
    st.warning('Fire recall والـaccuracy لا تكفي لاعتماد نظام سلامة. بعض النماذج مبنية على datasets عامة وليست بيانات مول فعلية.')
    st.download_button('تنزيل تقرير التقييم الكامل', (Path(__file__).with_name('EVALUATION.md')).read_text(encoding='utf-8'), 'EVALUATION.md', 'text/markdown')



