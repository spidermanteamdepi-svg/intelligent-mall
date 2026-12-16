from __future__ import annotations

import html
import json
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

def _frontend_api_url() -> str:
    configured=os.getenv("MALL_API_URL")
    if configured: return configured.rstrip("/")
    # Read only the API URL so the frontend process never loads backend secrets.
    env_path=os.path.join(os.path.dirname(__file__),"..",".env")
    try:
        with open(env_path,encoding="utf-8") as stream:
            for line in stream:
                if line.strip().startswith("MALL_API_URL="):
                    return line.split("=",1)[1].strip().strip("\"'").rstrip("/")
    except OSError:
        pass
    return "http://127.0.0.1:8000"

API = _frontend_api_url()
USER_KEY = "local-manager"
MODEL_ORDER = ["fire_smoke", "smart_parking", "sales_prediction", "crowd_prediction", "recommendation", "waste_detection", "customer_sentiment"]
MODEL_ICONS = {"fire_smoke":"◉", "smart_parking":"▦", "sales_prediction":"↗", "crowd_prediction":"◌", "recommendation":"✳", "waste_detection":"♻", "customer_sentiment":"☺"}
MODEL_PAGES = {
    "fire_smoke":"Fire & Smoke Detection", "smart_parking":"Smart Parking",
    "sales_prediction":"Sales Prediction", "crowd_prediction":"Crowd Prediction",
    "recommendation":"Recommendation System", "waste_detection":"Waste Management",
    "customer_sentiment":"Customer Sentiment Analysis",
}
PAGES = ["AI Analytics Overview", *MODEL_PAGES.values(), "AI Reports", "AI Assistant"]

st.set_page_config(page_title="Intelligent Mall | AI Analytics Center", page_icon="🏬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#071225;--panel:#0b1933;--card:#102449;--blue:#4D8DFF;--cyan:#38D9E6;--violet:#9585F5;--text:#F3F6FC;--muted:#A6B4C9;--success:#31C99A;--warning:#F2B84B;--critical:#F07182}
html,body,[class*="css"]{font-family:Inter,'Segoe UI',Arial,sans-serif;color:var(--text)}
.stApp{background:radial-gradient(ellipse at 70% -12%,#182d55 0%,#071225 48%)}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"]{background:transparent;color:var(--text)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{max-width:1600px;margin:0 auto;padding:1.6rem clamp(1rem,3vw,3rem) 3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1933,#071225);border-right:1px solid #26395c}
[data-testid="stSidebar"] *{color:var(--text)}
h1,h2,h3{font-family:Inter,'Segoe UI',Arial,sans-serif;letter-spacing:-.035em}
.brand{font:800 20px Inter,Arial,sans-serif;color:#F3F6FC;letter-spacing:-.04em}.brand span{color:var(--cyan)}
.subtle{color:var(--muted);font-size:12px;letter-spacing:.08em}
.hero{padding:26px 30px;border-radius:22px;background:linear-gradient(115deg,rgba(77,141,255,.2),rgba(149,133,245,.12) 65%,rgba(56,217,230,.07));border:1px solid #29436c;margin:2px 0 22px}
.hero h1{margin:4px 0 0;font-size:clamp(24px,3vw,34px);color:var(--text)}.hero p{margin:7px 0 0;color:#B8C5DA}.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:.17em;color:#70D8FF;font-weight:700}
.section{font:700 19px Inter,Arial,sans-serif;margin:22px 0 10px;color:#EAF1FF}.pill{display:inline-block;border-radius:999px;padding:4px 10px;background:#122B50;color:#A9DBFF;font-size:11px;margin-right:6px}
.model-section{padding:20px 22px;border:1px solid #21395F;border-radius:18px;background:linear-gradient(145deg,rgba(16,36,73,.85),rgba(11,25,51,.92));margin:12px 0 18px}
.kpi-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:0 0 14px}
.kpi-card{min-width:0;padding:16px 18px;border:1px solid #21395F;border-radius:16px;background:linear-gradient(145deg,#102449,#0C1C38);box-shadow:0 10px 35px rgba(0,0,0,.16)}
.kpi-label{color:#AEBEDA;font-size:12px;line-height:1.35;min-height:30px}.kpi-value{color:#F3F6FC;font-size:clamp(1.15rem,2vw,1.8rem);font-weight:700;line-height:1.2;overflow-wrap:anywhere}.kpi-foot{color:#9BAECC;font-size:11px;margin-top:6px;line-height:1.35}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#A6B4C9!important}
[data-testid="stAlert"]{background:rgba(38,117,245,.1)!important;border:1px solid #29436C!important;border-radius:12px}
[data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#DCE8FF!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#0B1933;border-color:#233A61;border-radius:16px}
.stButton>button{border-radius:10px;border:1px solid #2A4775;background:#122749;color:#EDF4FF;min-height:2.55rem}
.stButton>button[kind="primary"]{background:linear-gradient(100deg,#2675F5,#5368F4);border:0;color:#FFF}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stDateInput"] input,[data-testid="stTextArea"] textarea{background:#0A1830!important;color:#EEF4FF!important;border:1px solid #2B4268!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#102449!important;color:#EEF4FF!important;border:1px solid #2B4268!important}
[data-testid="stFileUploader"]{background:#0A1830;border:1px dashed #38547E;border-radius:14px;padding:10px}
[data-testid="stChatMessage"]{background:rgba(16,36,73,.66);border:1px solid #20395F;border-radius:16px}
hr{border-color:#1C3153}
@media(max-width:900px){[data-testid="stMainBlockContainer"]{padding:1rem .9rem 2.5rem}.hero{padding:20px}.kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr))}div[data-testid="stHorizontalBlock"]{flex-wrap:wrap;gap:.8rem}div[data-testid="stHorizontalBlock"]>div[data-testid="column"]{flex:1 1 calc(50% - .8rem);min-width:0!important}}
@media(max-width:560px){.kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}div[data-testid="stHorizontalBlock"]>div[data-testid="column"]{flex-basis:100%;min-width:100%!important}.hero h1{font-size:23px}.section{font-size:17px}}
</style>""", unsafe_allow_html=True)

def api_get(path: str, params: dict | None = None, quiet: bool = False):
    try:
        response = requests.get(API + path, params=params, timeout=12)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        if not quiet:
            st.error(f"Backend request failed: {exc}")
        return None

def api_post(path: str, *, json_body: dict | None = None, files: dict | None = None, data: dict | None = None, timeout: int = 240):
    try:
        response = requests.post(API + path, json=json_body, files=files, data=data, timeout=timeout)
        if not response.ok:
            try:
                body=response.json()
                detail=body.get("detail",response.text)
                if path=="/api/v1/agent/chat" and body.get("session_id"):
                    page=st.session_state.get("main_navigation")
                    if page=="AI Assistant":
                        st.session_state["chat_session"]=body["session_id"]
                    elif page=="AI Reports":
                        st.session_state["report_session"]=body["session_id"]
            except Exception:
                detail = response.text
            if path=="/api/v1/agent/chat": st.warning(detail)
            else: st.error(f"Request failed ({response.status_code}): {detail}")
            return None
        return response.json()
    except Exception as exc:
        st.error(f"Backend request failed: {exc}")
        return None

def load_snapshot():
    overview = api_get("/api/v1/dashboard/overview", quiet=True)
    analytics = api_get("/api/v1/dashboard/analytics", {"days":365}, quiet=True)
    evaluations = api_get("/api/v1/evaluations", quiet=True)
    return overview, analytics, (evaluations or {}).get("evaluations", [])

def eval_map(rows: list[dict]) -> dict:
    return {row["key"]:row for row in rows}

def model_name(key: str) -> str:
    return MODEL_PAGES.get(key, key.replace("_", " ").title())

def hero(title: str, subtitle: str, eyebrow: str = "INTELLIGENT MALL · AI ANALYTICS CENTER"):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)

def kpi_cards(items: list[tuple[str, str, str]]):
    markup='<div class="kpi-grid">'+''.join('<div class="kpi-card"><div class="kpi-label">'+html.escape(a)+'</div><div class="kpi-value">'+html.escape(b)+'</div><div class="kpi-foot">'+html.escape(c)+'</div></div>' for a,b,c in items)+'</div>'
    st.markdown(markup, unsafe_allow_html=True)

def section(title: str):
    st.markdown(f'<div class="section">{html.escape(title)}</div>', unsafe_allow_html=True)

def format_metric(key: str, value) -> str:
    if isinstance(value, bool):
        return str(value)
    try:
        number=float(value)
    except (TypeError, ValueError):
        return str(value)
    percent_keys={"accuracy_argmax","macro_f1_argmax","accuracy_fire_threshold","fire_recall_threshold","accuracy","precision_busy","recall_busy","f1_busy","macro_f1","roc_auc","pr_auc_average_precision","false_free_rate","false_busy_rate","precision","recall","map50","map50_95","wape","precision_at_10","recall_at_10","validation_accuracy","validation_precision","validation_recall","validation_f1"}
    if key in percent_keys:
        return f"{number*100:.2f}%"
    if abs(number)>=1000:
        return f"{number:,.2f}"
    return f"{number:.4f}" if number<1 else f"{number:,.2f}"

def metric_label(key: str) -> str:
    return key.replace("_", " ").replace("map50 95", "mAP@0.5:0.95").replace("map50", "mAP@0.5").replace("at 10", "@10").title()

def evaluation_chart(ev: dict, height: int = 280):
    metrics=ev.get("metrics",{})
    cm=ev.get("confusion_matrix")
    if cm:
        labels=cm.get("labels_order",[])
        values=cm.get("rows_actual_columns_predicted",[])
        if labels and values:
            fig=go.Figure(data=go.Heatmap(z=values,x=[f"Predicted {x}" for x in labels],y=[f"Actual {x}" for x in labels],colorscale=[[0,"#142B50"],[.5,"#2675F5"],[1,"#38D9E6"]],text=values,texttemplate="%{text}",hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>"))
            fig.update_layout(title="V2 Test Confusion Matrix",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#EAF1FF",height=height,margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(fig,width="stretch",key=f"cm_{ev['key']}")
    if ev["key"] in {"sales_prediction","crowd_prediction"}:
        visible=[(metric,float(value)) for metric,value in metrics.items() if metric in {"mae","rmse"}]
        if visible:
            df=pd.DataFrame(visible,columns=["Metric","Value"])
            fig=px.bar(df,x="Metric",y="Value",color="Metric",color_discrete_sequence=["#4D8DFF","#38D9E6"],template="plotly_dark",title="Forecast Error Metrics")
            fig.update_layout(showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=height,margin=dict(l=8,r=8,t=50,b=8),font_color="#EAF1FF")
            st.plotly_chart(fig,width="stretch",key=f"errors_{ev['key']}")
        return
    if ev["key"]=="recommendation":
        selected=[(metric,float(value)*100) for metric,value in metrics.items() if metric in {"precision_at_10","recall_at_10"}]
        suffix=" (%)"
    elif ev["key"]=="waste_detection":
        selected=[(metric,float(value)*100) for metric,value in metrics.items() if metric in {"precision","recall","map50","map50_95"}]
        suffix=" (%)"
    else:
        selected=[]
        for metric,value in metrics.items():
            if metric in {"accuracy","accuracy_argmax","accuracy_fire_threshold","macro_f1","macro_f1_argmax","fire_recall_threshold","recall_busy","precision_busy","roc_auc","pr_auc_average_precision","validation_accuracy","validation_precision","validation_recall","validation_f1"}:
                selected.append((metric,float(value)*100))
        suffix=" (%)"
    if selected:
        df=pd.DataFrame([(metric_label(k),v) for k,v in selected],columns=["Metric","Score"])
        fig=px.bar(df,x="Metric",y="Score",color="Metric",color_discrete_sequence=["#4D8DFF","#38D9E6","#9585F5","#31C99A","#F2B84B"],template="plotly_dark",title=f"Verified evaluation metrics{suffix}")
        fig.update_layout(showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=height,margin=dict(l=8,r=8,t=50,b=8),font_color="#EAF1FF",yaxis_title="Score (%)")
        fig.update_yaxes(range=[0,100])
        st.plotly_chart(fig,width="stretch",key=f"metrics_{ev['key']}")

def render_evaluation(ev: dict, activity_count: int | None = None, compact: bool = False):
    st.markdown(f'<span class="pill">{html.escape(ev.get("task_type","Task type unavailable"))}</span><span class="pill">{html.escape(ev.get("evaluation_status","Evaluation status unavailable"))}</span>',unsafe_allow_html=True)
    if ev.get("description"):
        st.write(ev["description"])
    col1,col2=st.columns([1.4,1])
    with col1:
        section("Evaluation Metrics")
        metrics=ev.get("metrics",{})
        if metrics:
            table=[{"Metric":metric_label(key),"Value":format_metric(key,value)} for key,value in metrics.items()]
            st.dataframe(pd.DataFrame(table),width="stretch",hide_index=True)
        else:
            st.info("No verified evaluation metrics are available for this model.")
        st.caption(f"Dataset: {ev.get('dataset','Not recorded')} · Evaluation samples: {ev.get('sample_count') or 'Not recorded'}")
        if ev.get("error_note"):
            st.caption(ev["error_note"])
    with col2:
        evaluation_chart(ev, height=260 if compact else 320)
        if not ev.get("confusion_matrix") and ev["key"] in {"fire_smoke","smart_parking"}:
            st.caption("A confusion matrix is not included in this structured evaluation response.")
    if activity_count is not None:
        st.caption(f"Recorded prediction runs in the last 365 days: {activity_count:,}. These are operational records, not evaluation samples.")
    st.caption(f"Evidence source: {ev.get('source','Not recorded')}")
    st.caption(f"Limitation: {ev.get('limitations','No limitation recorded.')}")

def show_prediction_result(key: str, response: dict):
    result=response.get("result",response)
    st.success(f"Prediction saved to the database · ID {response.get('run_id','not returned')}")
    st.caption(f"Completed: {response.get('created_at','timestamp unavailable')} · Status: {response.get('status','success')}")
    if key=="fire_smoke":
        label=str(result.get("predicted_class",result.get("label",result.get("class","Unknown")))).upper()
        confidence=result.get("confidence")
        st.metric("Classifier output",label,delta=(f"{float(confidence)*100:.2f}% confidence" if confidence is not None else None))
        st.warning("This is an image-model classification, not a confirmed real-world fire incident. Follow trained safety procedures and verify independently.")
    elif key=="smart_parking":
        cols=st.columns(3); cols[0].metric("Parking stall",str(result.get("status","Unknown"))); cols[1].metric("Available",str(result.get("available","Not returned"))); cols[2].metric("Confidence",format_metric("confidence",result.get("confidence")) if result.get("confidence") is not None else "Not returned")
        if result.get("parking_space_id"): st.caption(f"Parking-space ID: {result['parking_space_id']}")
        st.info("The model classifies one stall crop. It does not locate stalls in a full camera image.")
    elif key=="sales_prediction":
        forecasts=result.get("forecasts",[])
        if forecasts:
            st.metric("Forecast horizon",f"{len(forecasts)} days")
            df=pd.DataFrame(forecasts)
            if {"date","predicted_sales"}.issubset(df.columns):
                fig=px.line(df,x="date",y="predicted_sales",markers=True,template="plotly_dark",title="Predicted sales by day")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#EAF1FF",height=300)
                st.plotly_chart(fig,width="stretch")
                st.dataframe(df,width="stretch",hide_index=True)
        st.caption("Sales values use the bundled UK retail benchmark and its source units; they are not mall POS measurements.")
    elif key=="crowd_prediction":
        st.metric("Predicted pedestrians per hour",f"{int(result.get('predicted_visitors',0)):,}" if result.get("predicted_visitors") is not None else "Not returned")
        st.caption(f"Forecast for: {result.get('forecast_for','Not returned')} · Station: {result.get('station','Not returned')}")
        st.info(result.get("source","Würzburg street-counter proxy; not mall visitor counts."))
    elif key=="recommendation":
        rows=result.get("recommendations",[])
        if rows:
            st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
            st.caption("Ranking scores are model scores, not calibrated purchase probabilities.")
        else: st.info("The model returned no recommendation rows for this input.")
    elif key=="waste_detection":
        st.metric("Detected generic waste objects",int(result.get("detected_objects",0)))
        rows=result.get("detections",[])
        if rows: st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
        st.info(result.get("note","Object detection only; no bin-fill estimate is available."))
    elif key=="customer_sentiment":
        summary=result.get("summary",{})
        cols=st.columns(4)
        cols[0].metric("Reviews analyzed",summary.get("total",0))
        cols[1].metric("Positive",summary.get("positive",0))
        cols[2].metric("Neutral",summary.get("neutral",0))
        cols[3].metric("Negative",summary.get("negative",0))
        if summary.get("average_p_positive") is not None:
            st.metric("Average positive probability",f"{float(summary['average_p_positive'])*100:.2f}%")
        rows=result.get("predictions",[])
        if rows: st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
        if result.get("stores"): st.dataframe(pd.DataFrame(result["stores"]),width="stretch",hide_index=True)
        st.info(result.get("note","Neutral is assigned by the configured probability threshold; it is not a trained model class."))
    with st.expander("View Technical Details"):
        st.json(result)

def run_sample(key: str, context: str):
    label = "Run Synthetic Demo Sample" if key == "customer_sentiment" else "Run Included Benchmark Sample"
    if st.button(label,key=f"sample_{context}_{key}",type="primary",width="stretch"):
        response=api_post(f"/api/v1/{key}/predict-sample")
        if response: show_prediction_result(key,response)

def model_playground(key: str):
    section("Test the Model")
    st.caption("An included example is ready to run. You may also submit a supported input where applicable.")
    if key in {"fire_smoke","smart_parking","waste_detection"}:
        run_sample(key,"playground")
        uploaded=st.file_uploader("Optional test image (JPG, PNG, or WEBP)",type=["jpg","jpeg","png","webp"],key=f"upload_{key}")
        if key=="smart_parking": st.caption("Upload a single parking-stall crop; full-frame stall detection is not supported.")
        if uploaded:
            if key=="fire_smoke":
                if st.button("Classify Uploaded Image",key="infer_fire",type="primary"):
                    response=api_post("/api/v1/fire/predict",files={"image":(uploaded.name,uploaded.getvalue(),uploaded.type or "application/octet-stream")})
                    if response: show_prediction_result(key,response)
            elif key=="smart_parking":
                with st.form("parking_image_form"):
                    space_id=st.text_input("Optional parking-space ID")
                    submit=st.form_submit_button("Classify Uploaded Stall",type="primary")
                if submit:
                    response=api_post("/api/v1/parking/predict",files={"image":(uploaded.name,uploaded.getvalue(),uploaded.type or "application/octet-stream")},data={"parking_space_id":space_id})
                    if response: show_prediction_result(key,response)
            else:
                with st.form("waste_image_form"):
                    threshold=st.slider("Confidence threshold",0.01,0.99,0.25,0.01)
                    submit=st.form_submit_button("Detect Waste Objects",type="primary")
                if submit:
                    response=api_post("/api/v1/waste/predict",files={"image":(uploaded.name,uploaded.getvalue(),uploaded.type or "application/octet-stream")},data={"confidence_threshold":threshold})
                    if response: show_prediction_result(key,response)
    elif key=="sales_prediction":
        run_sample(key,"playground")
        st.caption("The bundled model uses UK Online Retail II history from 2009–2011, not mall point-of-sale data.")
        with st.form("sales_form"):
            horizon=st.slider("Forecast horizon (days)",1,60,7)
            cutoff=st.text_input("Optional historical cutoff (YYYY-MM-DD)")
            submit=st.form_submit_button("Generate Sales Forecast",type="primary")
        if submit:
            response=api_post("/api/v1/sales/predict",json_body={"days_ahead":horizon,"as_of":cutoff or None})
            if response: show_prediction_result(key,response)
    elif key=="crowd_prediction":
        run_sample(key,"playground")
        st.caption("The bundled model uses Würzburg street counters as a proxy, not mall footfall.")
        with st.form("crowd_form"):
            c1,c2=st.columns(2); forecast_date=c1.date_input("Forecast date",date(2024,9,16)); hour=c2.slider("Hour",0,23,12)
            station=st.selectbox("Training station",["Schoenbornstrasse","Kaiserstrasse","Spiegelstrasse"])
            temp=st.number_input("Temperature (°C)",-20.0,50.0,20.0)
            weather=st.text_input("Weather category","partly-cloudy-day"); incidents=st.text_input("Incident category","no_incident")
            submit=st.form_submit_button("Generate Crowd Forecast",type="primary")
        if submit:
            payload={"date":forecast_date.isoformat(),"hour":hour,"streetname":station,"temperature":temp,"weather_condition":weather,"incidents":incidents}
            response=api_post("/api/v1/crowd/predict",json_body=payload)
            if response: show_prediction_result(key,response)
    elif key=="customer_sentiment":
        run_sample(key,"playground")
        st.caption("Paste one review per paragraph. The API stores aggregate results only and does not retain review text.")
        with st.form("customer_sentiment_form"):
            review_text=st.text_area("Customer reviews",height=180,placeholder="The staff were helpful and my order arrived quickly.\n\nThe food was cold and the wait was too long.")
            c1,c2=st.columns(2)
            low=c1.number_input("Negative threshold",min_value=0.0,max_value=0.99,value=0.4,step=0.05)
            high=c2.number_input("Positive threshold",min_value=0.01,max_value=1.0,value=0.6,step=0.05)
            submit=st.form_submit_button("Analyze Customer Sentiment",type="primary")
        if submit:
            reviews=[item.strip() for item in review_text.split("\n\n") if item.strip()]
            if not reviews: st.error("Enter at least one review.")
            elif low>=high: st.error("The negative threshold must be lower than the positive threshold.")
            else:
                response=api_post("/api/v1/sentiment/predict",json_body={"reviews":reviews,"low":low,"high":high},timeout=180)
                if response: show_prediction_result(key,response)
    else:
        run_sample(key,"playground")
        st.caption("The included example uses an Instacart benchmark catalog; product IDs do not map to mall products.")
        with st.form("recommendation_form"):
            raw=st.text_area("Order history (JSON list of product-ID lists)","[[24852, 13176], [24852, 21137, 47209]]",height=110)
            count=st.slider("Recommendations",1,20,10); discover=st.slider("Discovery items",0,count,min(2,count))
            submit=st.form_submit_button("Generate Recommendations",type="primary")
        if submit:
            try: history=json.loads(raw)
            except json.JSONDecodeError:
                st.error("Enter valid JSON."); history=None
            if history is not None:
                response=api_post("/api/v1/recommendations/predict",json_body={"order_history":history,"k":count,"n_discover":discover})
                if response: show_prediction_result(key,response)

def render_history(key: str, limit: int = 20):
    section("Prediction History")
    payload=api_get("/api/v1/runs",{"model":key,"limit":limit},quiet=True)
    rows=(payload or {}).get("runs",[])
    if not rows:
        st.info("No prediction history is recorded for this model yet.")
        return
    for row in rows:
        sample=bool((row.get("input") or {}).get("sample_run"))
        label="Bundled benchmark sample" if sample else "Submitted model input"
        summary=json.dumps(row.get("result",{}),ensure_ascii=True)[:130]
        with st.expander(f"Run {row['id']} · {row['created_at']} · {row['status']} · {label} · {summary}"):
            st.write({"Prediction ID":row["id"],"Model":model_name(row["model_key"]),"Status":row["status"],"Timestamp":row["created_at"],"Input type":label})
            st.json(row.get("result",{}))
            if row.get("error"): st.error(row["error"])

def overview_section(ev: dict, runs_by_model: dict[str,int], overview: dict):
    key=ev["key"]
    st.markdown('<div class="model-section">',unsafe_allow_html=True)
    section(f"{MODEL_ICONS.get(key,'◆')}  {ev['name']}")
    render_evaluation(ev,runs_by_model.get(key,0),compact=True)
    latest=(overview or {}).get("latest",{}).get(key)
    if latest:
        st.caption(f"Latest recorded prediction: {latest.get('created_at','Timestamp unavailable')} · {'Bundled benchmark sample' if latest.get('sample_run') else 'Submitted model input'}")
    else: st.caption("Latest recorded prediction: none")
    if st.button(f"Open {ev['name']} Details",key=f"open_model_{key}"):
        st.session_state["page_override"]=MODEL_PAGES[key]
        st.rerun()
    st.markdown('</div>',unsafe_allow_html=True)

def render_overview(overview: dict | None, analytics: dict | None, evaluations: list[dict]):
    hero("INTELLIGENT MALL – AI ANALYTICS & PERFORMANCE CENTER","One Platform. Seven AI Models. Complete Intelligence.")
    if not overview:
        st.error("The analytics API is unavailable. Start the FastAPI backend and refresh this page.")
        return
    total=int(overview.get("total_runs",0)); latest=list((overview.get("latest") or {}).values())
    last_activity=max((x.get("created_at","") for x in latest),default="None") or "None"
    with_evidence=sum(bool(row.get("metrics")) for row in evaluations)
    kpi_cards([("Registered AI models",str(len(MODEL_ORDER)),"Registered project models"),("Models with evaluation evidence",f"{with_evidence}/{len(MODEL_ORDER)}","Validation-only evidence is labeled"),("Recorded prediction runs",f"{total:,}","Persisted by the backend database"),("Latest prediction activity",last_activity[:16] if last_activity!="None" else "None","Timestamp from the latest saved model run"),("Evaluation reports",f"{len(evaluations)}","Evidence files and project reports")])
    st.caption("Benchmark evaluations, saved predictions, and sample runs are distinct evidence types. No live camera, mall POS, sensor, or visitor-counter feeds are configured.")
    section("Seven Registered Models")
    by_key=eval_map(evaluations)
    st.dataframe(pd.DataFrame([{
        "Model":model_name(key),
        "Task":by_key.get(key,{}).get("task_type","Evaluation details loading"),
        "Model version":by_key.get(key,{}).get("version","Registered"),
        "Evaluation status":by_key.get(key,{}).get("evaluation_status","Details unavailable"),
    } for key in MODEL_ORDER]),width="stretch",hide_index=True)
    section("Seven Model Analytics Reports")
    st.caption("Each section below uses available evaluation evidence and database activity. Scroll to review all seven models without leaving this page.")
    counts=(analytics or {}).get("model_counts",{})
    for key in MODEL_ORDER:
        ev=by_key.get(key) or {"key":key,"name":model_name(key),"task_type":"Evaluation details unavailable","evaluation_status":"Details unavailable","metrics":{},"description":"This model is registered. Its evaluation details could not be loaded."}
        overview_section(ev,counts,overview)
    section("Recent System Activity")
    recent=overview.get("recent_runs",[])
    if recent:
        df=pd.DataFrame([{"Time":x.get("created_at"),"Model":model_name(x.get("model_key","")),"Type":"Bundled benchmark sample" if x.get("sample_run") else "Submitted input","Status":x.get("status"),"Prediction ID":x.get("id")} for x in recent])
        st.dataframe(df,width="stretch",hide_index=True)
    else: st.info("No predictions have been saved yet. Run an included model sample to populate this activity panel.")
    if analytics and analytics.get("daily_runs"):
        fig=px.bar(pd.DataFrame(analytics["daily_runs"]),x="date",y="runs",color="success",color_continuous_scale=["#4D8DFF","#38D9E6"],template="plotly_dark",title="Saved model activity · past 365 days")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#EAF1FF",height=300,margin=dict(l=8,r=8,t=45,b=8),showlegend=False)
        st.plotly_chart(fig,width="stretch")
    section("Evaluation Overview by Task Type")
    for task in ["Image classification","Regression / forecasting","Recommendation / ranking","Object detection","Text classification"]:
        group=[row for row in evaluations if row.get("task_type")==task]
        if not group: continue
        with st.expander(f"{task} · {len(group)} model{'s' if len(group)!=1 else ''}",expanded=True):
            rows=[]
            for ev in group:
                rows.append({"Model":ev["name"],"Dataset":ev.get("dataset"),"Samples":ev.get("sample_count"),"Metrics":" · ".join(f"{metric_label(k)} {format_metric(k,v)}" for k,v in ev.get("metrics",{}).items())})
            st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
            st.caption("Metrics are kept within their task families. Datasets, labels, horizons, and test protocols differ, so the values are not a single head-to-head score.")

def render_model_page(key: str, evaluations: list[dict], analytics: dict | None):
    ev=eval_map(evaluations).get(key)
    if not ev:
        st.error("Verified model information is currently unavailable.")
        return
    hero(ev["name"],ev.get("description","Model details and evaluation evidence."),f"{len(MODEL_ORDER)}-MODEL PLATFORM · MODEL DETAIL")
    details=[("Task type",ev.get("task_type","Not recorded")),("Model version",ev.get("version","Not recorded")),("Input",ev.get("input","Not recorded")),("Output",ev.get("output","Not recorded"))]
    cols=st.columns(4)
    for col,(label,value) in zip(cols,details): col.metric(label,value)
    section("Model Evaluation")
    render_evaluation(ev,(analytics or {}).get("model_counts",{}).get(key,0))
    with st.expander("Model Card and Limitations"):
        st.write({"Purpose":ev.get("description"),"Task type":ev.get("task_type"),"Expected input":ev.get("input"),"Expected output":ev.get("output"),"Model version":ev.get("version"),"Evaluation dataset":ev.get("dataset"),"Evaluation sample count":ev.get("sample_count"),"Evidence source":ev.get("source"),"Known limitations":ev.get("limitations")})
        st.caption("No feature-attribution or saliency explanation is shown unless the underlying model and saved artifacts provide a validated method.")
    model_playground(key)
    render_history(key)

def render_cross_model(overview: dict | None):
    hero("Cross-Model Intelligence","Evidence checks across model outputs, timestamps, and source data.")
    st.caption("Combined findings are shown only when records share a relevant time window, entity, and trustworthy source. Correlation is not presented as causation.")
    runs=api_get("/api/v1/activity",{"limit":500},quiet=True)
    rows=(runs or {}).get("runs",[])
    latest={}
    for row in rows:
        if row.get("status")=="success" and row.get("model_key") not in latest:
            latest[row["model_key"]]=row
    pairs=[("Crowd + Smart Parking",["crowd_prediction","smart_parking"],"No shared mall location identifier; crowd is a Würzburg street-counter proxy and parking expects one PKLot stall crop."),("Crowd + Sales",["crowd_prediction","sales_prediction"],"Sources and forecast periods differ: Würzburg pedestrian counts and UK Online Retail II sales."),("Crowd + Waste Management",["crowd_prediction","waste_detection"],"No shared mall zone or synchronized observation is recorded; waste output is generic object detection."),("Safety + Other Models",["fire_smoke","smart_parking","crowd_prediction"],"Safety classifications are benchmark image outputs and cannot be treated as confirmed mall incidents.")]
    ready=[]
    for title,keys,reason in pairs:
        evidence=[latest.get(key) for key in keys]
        usable=all(item is not None and not item.get("is_sample") for item in evidence)
        times=[]
        for item in evidence:
            try: times.append(datetime.fromisoformat(item["created_at"].replace("Z","+00:00")))
            except Exception: pass
        recent=bool(times) and (max(times)-min(times)<=timedelta(minutes=30))
        # These project adapters have no common mall entity, even when submitted close together.
        matched=usable and recent and all((item.get("input") or {}).get("mall_zone_id") for item in evidence)
        if matched: ready.append(title)
        with st.container(border=True):
            section(title)
            if matched:
                st.success("Compatible input records are available for review.")
                for item in evidence: st.write({"Model":model_name(item["model_key"]),"Time":item["created_at"],"Prediction ID":item["id"],"Result":item.get("result")})
                st.caption("The application reports this as a time-aligned observation set, not as a causal relationship.")
            else:
                st.info("No verified combined insight is available from the current records.")
                st.caption(reason)
                available=[item for item in evidence if item]
                if available:
                    st.dataframe(pd.DataFrame([{"Model":model_name(item["model_key"]),"Recorded at":item["created_at"],"Record type":"Bundled benchmark sample" if item.get("is_sample") else "Submitted model prediction","Prediction ID":item["id"]} for item in available]),width="stretch",hide_index=True)
                else: st.caption("No saved prediction records exist for these models yet.")
    st.caption(f"Verified combined findings ready: {len(ready)}. This project has no connected mall cameras, POS, counters, parking sensors, or shared zone IDs.")

def render_timeline():
    hero("Unified Activity Timeline","Filter and inspect saved predictions across all seven models.")
    c1,c2,c3,c4=st.columns([1.1,1.1,1.2,1])
    start=c1.date_input("From date",date.today()-timedelta(days=30),key="timeline_from")
    end=c2.date_input("To date",date.today(),key="timeline_to")
    selected=c3.selectbox("Model",["All models",*MODEL_PAGES.values()])
    status=c4.selectbox("Execution status",["All statuses","success","error"])
    if start>end:
        st.error("The start date must be on or before the end date.")
        return
    reverse={value:key for key,value in MODEL_PAGES.items()}
    params={"from_date":start.isoformat(),"to_date":end.isoformat(),"limit":500}
    if selected!="All models": params["model"]=reverse[selected]
    if status!="All statuses": params["status"]=status
    payload=api_get("/api/v1/activity",params,quiet=True)
    rows=(payload or {}).get("runs",[])
    kpi_cards([("Matching records",f"{len(rows):,}",f"{start.isoformat()} through {end.isoformat()}"),("Successful runs",f"{sum(row.get('status')=='success' for row in rows):,}","Model execution status"),("Benchmark samples",f"{sum(row.get('is_sample',False) for row in rows):,}","Clearly labeled bundled inputs"),("Models represented",str(len({row.get('model_key') for row in rows})),"Across matching activity")])
    if not rows:
        st.info("No records match these filters.")
        return
    st.dataframe(pd.DataFrame([{"Time":row["created_at"],"Prediction ID":row["id"],"Model":model_name(row["model_key"]),"Record type":"Bundled benchmark sample" if row.get("is_sample") else "Submitted input","Status":row["status"],"Source note":row.get("source_note") or "User-submitted model input"} for row in rows]),width="stretch",hide_index=True)
    section("Prediction Details")
    for row in rows:
        with st.expander(f"{model_name(row['model_key'])} · Run {row['id']} · {row['created_at']} · {row['status']}"):
            st.write({"Prediction ID":row["id"],"Model":model_name(row["model_key"]),"Status":row["status"],"Timestamp":row["created_at"],"Record type":"Bundled benchmark sample" if row.get("is_sample") else "Submitted model input","Source note":row.get("source_note")})
            st.json(row.get("result",{}))

def render_benchmarking(evaluations: list[dict]):
    hero("Model Benchmarking","Review verified metrics within their task families and original test protocols.")
    st.warning("Datasets, class labels, prediction horizons, and evaluation protocols differ. Do not rank these models using one combined score.")
    for task in ["Image classification","Regression / forecasting","Recommendation / ranking","Object detection","Text classification"]:
        group=[row for row in evaluations if row.get("task_type")==task]
        if not group: continue
        section(task)
        for ev in group:
            with st.container(border=True):
                st.markdown(f"### {ev['name']}")
                st.write(f"**Evaluation source:** {ev.get('dataset','Not recorded')}  \n**Evaluation sample count:** {ev.get('sample_count') or 'Not recorded'}  \n**Version:** {ev.get('version','Not recorded')}  \n**Evaluation date/protocol:** {ev.get('evaluated_at','Not recorded')}")
                render_evaluation(ev,compact=True)

def simple_report_rows(evaluations: list[dict]) -> list[dict]:
    metric_specs={
        "fire_smoke":[("accuracy_argmax","Accuracy"),("fire_recall_threshold","Fire recall")],
        "smart_parking":[("accuracy","Accuracy"),("recall_busy","Busy recall")],
        "sales_prediction":[("mae","MAE"),("wape","WAPE")],
        "crowd_prediction":[("mae","MAE"),("rmse","RMSE")],
        "recommendation":[("precision_at_10","Precision@10"),("recall_at_10","Recall@10")],
        "waste_detection":[("map50","mAP@0.5"),("recall","Recall")],
        "customer_sentiment":[("validation_accuracy","Validation accuracy"),("validation_f1","Validation F1")],
    }
    explanations={
        "fire_smoke":"Accuracy counts correct image labels. Fire recall measures how often fire images were found.",
        "smart_parking":"V2 found most busy stalls in the PKLot test set. It can still mark free stalls as busy.",
        "sales_prediction":"Average forecast error on UK retail data, not mall sales.",
        "crowd_prediction":"Average error on Würzburg street-counter data, not mall visitor counts.",
        "recommendation":"Top-10 recommendation results on Instacart customers, not a mall catalog.",
        "waste_detection":"Object detection quality on test images. This model does not measure bin fullness.",
        "customer_sentiment":"Validation metrics from the training log only; no independent test report is included. Neutral is a probability threshold, not a trained label.",
    }
    rows=[]
    for ev in evaluations:
        metrics=ev.get("metrics",{})
        summary="; ".join(f"{label} {format_metric(key,metrics[key])}" for key,label in metric_specs.get(ev["key"],[]) if key in metrics) or "No verified result"
        rows.append({"Model":ev["name"],"Evaluation source":ev.get("dataset","Not recorded"),"Main result":summary,"In plain English":explanations.get(ev["key"],"No plain-language interpretation is available.")})
    return rows

def render_reports(evaluations: list[dict], overview: dict | None, analytics: dict | None):
    hero("AI Performance Report","A short summary of the seven models, their available evaluation results, and what those results mean.")
    rows=simple_report_rows(evaluations)
    report_time=datetime.now(timezone.utc).isoformat()
    total_runs=(overview or {}).get("total_runs",0)
    runs_today=(overview or {}).get("runs_today",0)
    kpi_cards([("Models with evaluation evidence",f"{len(rows)} of {len(MODEL_ORDER)}","Validation-only results are labeled"),("Saved predictions",f"{total_runs:,}","Stored in the project database"),("Runs today",f"{runs_today:,}","Not model evaluation samples")])
    st.info("Evaluation sources and protocols differ. Customer sentiment values are training-log validation metrics, not independent test results. None of these metrics establishes real mall performance.")
    section("What Each Model Achieved")
    if rows: st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
    with st.expander("Quick guide to the metrics"):
        st.markdown("- **Accuracy:** share of test examples classified correctly.\n- **Recall:** share of relevant cases the model found.\n- **MAE / RMSE:** forecast error size; lower is better.\n- **Precision@10 / Recall@10:** recommendation quality among the top 10 items.\n- **mAP@0.5:** object-detection quality at the stated overlap threshold.")
    st.caption("Smart Parking uses V2 on 102,576 held-out crops. Fire results use 1,486 held-out images. Customer sentiment reports validation metrics only; see each model card for its source and limits.")
    if st.button("Generate AI Performance Report",type="primary",key="generate_report"):
        st.session_state["latest_ai_report"]={"generated_at":report_time,"rows":rows,"total_runs":total_runs,"runs_today":runs_today,"ai_summary":None}
        evidence=json.dumps({"prediction_runs":total_runs,"results":rows},ensure_ascii=True,separators=(",",":"))
        prompt=("In plain English, summarize this verified project report in no more than 3 short bullets. Explain what the results mean to a non-technical reader. Use only these facts, do not add numbers or claims, and state that the benchmarks do not represent live mall data.\n"+evidence)
        response=api_post("/api/v1/agent/chat",json_body={"message":prompt,"session_id":st.session_state.get("report_session"),"user_key":USER_KEY},timeout=180)
        if response:
            st.session_state["report_session"]=response["session_id"]
            st.session_state["latest_ai_report"]["ai_summary"]=response["reply"]
    report=st.session_state.get("latest_ai_report")
    if report:
        section("Generated Report")
        st.caption(f"Created at {report['generated_at']} · {report['total_runs']:,} saved predictions")
        if report.get("ai_summary"):
            st.markdown("**AI summary**")
            st.markdown(report["ai_summary"])
        else:
            st.caption("The verified report below is ready. A Gemini plain-language summary will appear here when the service responds.")
        st.markdown("**Verified model results**")
        st.dataframe(pd.DataFrame(report["rows"]),width="stretch",hide_index=True)
        st.markdown("**Important limitations**")
        st.markdown("- No live mall cameras, sales systems, parking sensors, or visitor counters are connected.\n- Crowd, sales, and recommendation models use public proxy datasets.\n- Waste detects generic objects; it does not measure bin fill level.")
        report_rows=report["rows"]
        headers=list(report_rows[0]) if report_rows else []
        table="\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+["| "+" | ".join(str(row.get(header," ")).replace("|","/") for header in headers)+" |" for row in report_rows])
        markdown="\n\n".join(["# Intelligent Mall AI Performance Report",f"Created at: {report['generated_at']}",f"Saved predictions: {report['total_runs']}","## AI summary\n\n"+(report.get("ai_summary") or "Gemini summary was unavailable when this report was created."),"## Verified model results",table,"## Important limitations\n\n- No live mall cameras, sales systems, parking sensors, or visitor counters are connected.\n- Public benchmark data does not establish mall performance.\n- Waste detection does not measure bin fill level."])
        st.download_button("Download Simple Report (Markdown)",markdown,file_name="intelligent_mall_ai_report.md",mime="text/markdown")

def render_assistant():
    hero("Intelligent Mall AI Assistant","Ask about verified model evaluations, saved prediction history, and system limitations.")
    st.caption("Gemini-powered and read-only. Replies follow your language; documented answers include source references.")
    knowledge=api_get("/api/v1/knowledge/status",quiet=True) or {}
    st.caption(f"Knowledge base: {knowledge.get('indexed_documents',0)} documents · {knowledge.get('indexed_chunks',0)} passages · {knowledge.get('retrieval_status','unavailable')}")
    sessions=(api_get("/api/v1/agent/sessions",{"user_key":USER_KEY,"limit":50},quiet=True) or {}).get("sessions",[])
    c1,c2=st.columns([3,1])
    session_labels={}
    session_options=[None]
    for item in sessions:
        session_id=item["session_id"]
        session_options.append(session_id)
        session_labels[session_id]=f"Conversation · {item['created_at'][:16]} · {item.get('message_count',0)} messages"
    current=st.session_state.get("chat_session")
    chosen=c1.selectbox("Conversation history",session_options,index=session_options.index(current) if current in session_options else 0,format_func=lambda value:"New conversation" if value is None else session_labels.get(value,"Saved conversation"))
    if c2.button("Start New Conversation",width="stretch"):
        st.session_state["chat_session"]=None
        st.rerun()
    st.session_state["chat_session"]=chosen
    session_id=st.session_state.get("chat_session")
    if session_id:
        payload=api_get(f"/api/v1/agent/sessions/{session_id}",{"user_key":USER_KEY},quiet=True)
        for index,message in enumerate((payload or {}).get("messages",[])):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("Sources Used"):
                        for source in message["sources"]:
                            page=f" · Page {source['page']}" if source.get("page") else ""
                            st.markdown(f"**{source.get('document','Project document')}** · {source.get('section','')} {page}\n\n`{source.get('file','')}`")
    else:
        with st.container(border=True):
            st.markdown("**Try a question**")
            st.write("What are the main limitations of the Smart Parking model?  ·  Summarize the latest recorded model runs.  ·  Explain how the evaluation metrics differ by task.")
    with st.form("assistant_message_form",clear_on_submit=True):
        question=st.text_area("Your question",height=95,placeholder="Ask about recorded results, model evaluation, or project limitations…")
        submit=st.form_submit_button("Send to AI Assistant",type="primary")
    if submit and question.strip():
        with st.spinner("Checking project data and preparing a response…"):
            response=api_post("/api/v1/agent/chat",json_body={"message":question.strip(),"session_id":session_id,"user_key":USER_KEY},timeout=180)
        if response:
            st.session_state["chat_session"]=response["session_id"]
            st.rerun()
        elif session_id is None and st.session_state.get("chat_session"):
            st.rerun()

def render_demo(evaluations: list[dict], overview: dict | None):
    hero("Guided Demo Mode","A repeatable walkthrough using saved benchmark inputs and real model inference.","PRESENTATION MODE · GUIDED WALKTHROUGH")
    steps=["Open the AI Analytics Overview","Review all seven model sections","Run Fire & Smoke sample","Run Smart Parking V2 sample","Run Sales and Crowd forecasts","Run Recommendation sample","Run Waste Detection sample","Run Customer Sentiment sample","Ask Gemini for a project summary"]
    current=int(st.session_state.get("demo_step",0))
    st.progress((current+1)/len(steps),text=f"Step {current+1} of {len(steps)} · {steps[current]}")
    if current==0:
        st.write("The overview combines verified benchmark evaluation records with activity saved in the database.")
        st.dataframe(pd.DataFrame([{"Model":model_name(k),"Evaluation":"Available" if any(ev["key"]==k for ev in evaluations) else "Unavailable"} for k in MODEL_ORDER]),width="stretch",hide_index=True)
    elif current==1:
        for ev in evaluations: st.write(f"**{ev['name']}** · {ev.get('task_type')} · {ev.get('dataset')}")
        st.caption("Each score remains tied to its task and test protocol.")
    elif current in {2,3,6,7}:
        key={2:"fire_smoke",3:"smart_parking",6:"waste_detection",7:"customer_sentiment"}[current]
        run_sample(key,f"guided_{current}")
    elif current==4:
        c1,c2=st.columns(2)
        with c1: run_sample("sales_prediction","guided_sales")
        with c2: run_sample("crowd_prediction","guided_crowd")
        st.caption("Sales and crowd samples use public benchmark data, not mall telemetry.")
    elif current==5:
        run_sample("recommendation","guided_recommendation")
        st.caption("Recommendations use the included Instacart example and catalog.")
    else:
        st.write("Ask the assistant to summarize the model results already recorded in this project.")
        if st.button("Ask Gemini for the Demo Summary",type="primary",key="demo_summary"):
            prompt="Give a concise English summary of the seven Intelligent Mall models, their available evaluation evidence, and their main limitations. Distinguish validation-only metrics from independent test results. Retrieve current recorded activity using your registered tools. Do not invent live mall data or combine incomparable metrics."
            response=api_post("/api/v1/agent/chat",json_body={"message":prompt,"session_id":st.session_state.get("demo_session"),"user_key":USER_KEY},timeout=180)
            if response:
                st.session_state["demo_session"]=response["session_id"]
                st.markdown(response["reply"])
    left,right=st.columns([1,1])
    with left:
        if current>0 and st.button("Previous Step",key="demo_prev"):
            st.session_state["demo_step"]=current-1; st.rerun()
    with right:
        if current<len(steps)-1 and st.button("Continue Demo",type="primary",key="demo_next"):
            st.session_state["demo_step"]=current+1; st.rerun()
        elif current==len(steps)-1 and st.button("Finish Demo",type="primary",key="demo_finish"):
            st.session_state["demo_step"]=0; st.session_state["guided_demo"]=False; st.rerun()

def render():
    with st.sidebar:
        st.markdown('<div class="brand">INTELLIGENT<span> MALL</span></div><div class="subtle">AI ANALYTICS & PERFORMANCE CENTER</div>',unsafe_allow_html=True)
        st.markdown("---")
        override=st.session_state.pop("page_override",None)
        selected=st.radio("Navigation",PAGES,index=PAGES.index(override) if override in PAGES else 0,key="main_navigation")
        health=api_get("/health",quiet=True)
        st.markdown("---")
        if health and health.get("status")=="ok": st.success("Backend and database connected")
        else: st.error("Backend unavailable")
        st.caption("Seven registered AI models")
        st.markdown("---")
        if st.button("Start Guided Demo",width="stretch"):
            st.session_state["guided_demo"]=True
            st.session_state["demo_step"]=0
            st.rerun()
    overview,analytics,evaluations=load_snapshot()
    if st.session_state.get("guided_demo"):
        render_demo(evaluations,overview)
    elif selected=="AI Analytics Overview": render_overview(overview,analytics,evaluations)
    elif selected in MODEL_PAGES.values(): render_model_page(next(key for key,value in MODEL_PAGES.items() if value==selected),evaluations,analytics)
    elif selected=="AI Reports": render_reports(evaluations,overview,analytics)
    elif selected=="AI Assistant": render_assistant()
    st.markdown("---")
    st.caption("Prototype only. Public benchmark predictions are not live mall conditions. Verify safety-related outputs through trained personnel.")

