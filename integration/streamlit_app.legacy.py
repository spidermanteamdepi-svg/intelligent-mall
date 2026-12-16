from __future__ import annotations

import json
import html
import os
from datetime import date

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__),".env"))
API=os.getenv("MALL_API_URL","http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="Intelligent Mall | Command Center",page_icon="🏬",layout="wide",initial_sidebar_state="collapsed")
st.markdown("""<style>
:root{--bg:#071225;--panel:#0b1933;--card:#102449;--up:#142c52;--blue:#2675f5;--cyan:#16c7f3;--violet:#8656f5;--green:#20d995;--amber:#ffb84d;--red:#ff5572;--text:#f1f5ff;--muted:#9baecc}
html,body,[class*="css"]{font-family:'Segoe UI',Arial,sans-serif;color:var(--text)}.stApp{background:radial-gradient(ellipse at 68% -10%,#142b55 0%,#071225 48%);}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"]{background:transparent;color:var(--text)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{max-width:1580px;margin:0 auto;padding:1.7rem clamp(1rem,3vw,3rem) 3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1933,#071225);border-right:1px solid #26395c}
[data-testid="stSidebar"] *{color:var(--text)}h1,h2,h3{font-family:'Segoe UI',Arial,sans-serif;letter-spacing:-.035em}
.brand{font:800 20px 'Segoe UI',Arial,sans-serif;color:#f1f5ff;letter-spacing:-.04em}.brand span{color:#16c7f3}.subtle{color:#9baecc;font-size:13px}
.hero{padding:24px 28px;border-radius:20px;background:linear-gradient(115deg,rgba(38,117,245,.23),rgba(134,86,245,.13) 65%,rgba(22,199,243,.08));border:1px solid #29436c;margin:2px 0 22px}
.hero h1{margin:0;font-size:30px;color:#f1f5ff}.hero p{margin:6px 0 0;color:#aebeda}.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:.16em;color:#70cfff;font-weight:700}
.kpi-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:0 0 14px}
.kpi-card{min-width:0;padding:16px 18px;border:1px solid #21395f;border-radius:16px;background:linear-gradient(145deg,#102449,#0c1c38);box-shadow:0 10px 35px rgba(0,0,0,.16)}
.kpi-label{color:#aebeda;font-size:13px;line-height:1.3;min-height:34px}.kpi-value{color:#f1f5ff;font-size:clamp(1.2rem,2vw,1.8rem);font-weight:700;line-height:1.2;overflow-wrap:anywhere}.kpi-foot{color:#9baecc;font-size:11px;margin-top:6px;line-height:1.3}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#9baecc!important}
[data-testid="stAlert"]{background:rgba(38,117,245,.10)!important;border:1px solid #29436c!important;border-radius:12px}
[data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#dce8ff!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#0b1933;border-color:#233a61;border-radius:16px}
.section{font:700 18px 'Segoe UI',Arial,sans-serif;margin:20px 0 12px;color:#eaf1ff}.pill{display:inline-block;border-radius:999px;padding:4px 10px;background:#122b50;color:#a9dbff;font-size:11px}
.stButton>button{border-radius:10px;border:1px solid #2a4775;background:#122749;color:#edf4ff}.stButton>button[kind="primary"]{background:linear-gradient(100deg,#2675f5,#4b62f4);border:0;color:#fff}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stDateInput"] input,[data-testid="stTextArea"] textarea{background:#0a1830!important;color:#eef4ff!important;border:1px solid #2b4268!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#102449!important;color:#eef4ff!important;border:1px solid #2b4268!important}
[data-testid="stFileUploader"]{background:#0a1830;border:1px dashed #38547e;border-radius:14px;padding:10px}
hr{border-color:#1c3153}.stAlert{border-radius:12px}
@media(max-width:900px){
 [data-testid="stMainBlockContainer"]{padding:1rem .9rem 2.5rem}
 .hero{padding:19px 20px;margin-bottom:16px}.hero h1{font-size:25px}
 .kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
 div[data-testid="stHorizontalBlock"]:not(:has([data-testid="stMetric"])){flex-wrap:wrap;gap:.8rem}
 div[data-testid="stHorizontalBlock"]:not(:has([data-testid="stMetric"]))>div[data-testid="column"]{flex:1 1 calc(50% - .8rem);min-width:0!important}
}
@media(max-width:560px){
 .kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
 div[data-testid="stHorizontalBlock"]:not(:has([data-testid="stMetric"]))>div[data-testid="column"]{flex-basis:100%;min-width:100%!important}
 .hero h1{font-size:22px}.section{font-size:16px}
}
</style>""",unsafe_allow_html=True)

def api_get(path,params=None):
    try:
        r=requests.get(API+path,params=params,timeout=5); r.raise_for_status(); return r.json()
    except Exception as e: st.error(f"Backend unavailable: {e}"); return None

def api_post(path,**kwargs):
    try:
        r=requests.post(API+path,timeout=180,**kwargs)
        if not r.ok: raise RuntimeError(r.json().get("detail",r.text))
        return r.json()
    except Exception as e: st.error(f"Request failed: {e}"); return None

def api_image(path):
    try:
        r=requests.get(API+path,timeout=20); r.raise_for_status(); return r.content
    except Exception as e: st.error(f"Sample image unavailable: {e}"); return None

with st.sidebar:
    st.markdown('<div class="brand">INTELLIGENT<span> MALL</span></div><div class="subtle">AI OPERATIONS COMMAND CENTER</div>',unsafe_allow_html=True)
    st.markdown("---")
    pages={"⌂  Mall Dashboard":"Dashboard","◈  Safety & Security":"Safety & Security","▦  Smart Parking":"Smart Parking","↗  Sales Intelligence":"Sales Intelligence","◌  Crowd Intelligence":"Crowd Intelligence","✳  Recommendation Center":"Recommendation Center","♻  Waste Management":"Waste Management","✦  AI Assistant":"AI Assistant"}
    page_values=list(pages.values())
    override=st.session_state.pop("page_override",None)
    nav_key="mall_navigation"
    if override in page_values: st.session_state[nav_key]=list(pages.keys())[page_values.index(override)]
    selected=st.radio("Navigation",list(pages),label_visibility="collapsed",key=nav_key)
    page=pages[selected]
    health=api_get("/health")
    st.markdown("---")
    if health and health.get("status")=="ok": st.success("●  Backend connected")
    else: st.error("●  Backend unavailable")
    st.caption("Six registered AI modules")

title=page
st.markdown(f'<div class="hero"><div class="eyebrow">INTELLIGENT MALL · LIVE OPERATIONS</div><h1>{title}</h1><p>Smarter Management. A Safer &amp; More Efficient Mall.</p></div>',unsafe_allow_html=True)

def model_run(model_key):
    if model_key in {"fire_smoke","smart_parking","waste_detection"}:
        samples=api_get("/api/v1/samples")
        sample_info=(samples or {}).get("samples",{}).get(model_key,{})
        st.markdown('<div class="section">Included Model Sample</div>',unsafe_allow_html=True)
        st.caption(sample_info.get("description","Included evaluation image from this project."))
        image=api_image(f"/api/v1/samples/{model_key}/image")
        if image: st.image(image,caption="Included benchmark image · not a live mall camera",width="stretch")
        if model_key=="smart_parking": st.caption("This model classifies one parking-stall crop. It does not locate stalls in a full camera frame.")
        if model_key=="waste_detection": st.caption("This model detects generic waste objects. It does not estimate bin fill level.")
        if st.button("Run Included Sample",key=f"sample_{model_key}",type="primary"):
            data=api_post(f"/api/v1/{model_key}/predict-sample")
            if data: st.success("Sample inference completed and saved."); st.json(data["result"])
    elif model_key=="sales_prediction":
        if st.button("Run Included Sales Sample",key="sample_sales",type="primary"):
            data=api_post("/api/v1/sales_prediction/predict-sample")
            if data: st.success("Sample forecast completed and saved."); st.json(data["result"])
        st.caption("The bundled model uses the included UK Online Retail II sales history, not mall point-of-sale data.")
        with st.form("form_sales"):
            days=st.slider("Forecast horizon (days)",1,60,7); asof=st.text_input("Historical cutoff (optional YYYY-MM-DD)")
            submit=st.form_submit_button("Generate forecast",type="primary")
        if submit:
            data=api_post("/api/v1/sales/predict",json={"days_ahead":days,"as_of":asof or None})
            if data: st.success("Forecast generated and saved."); st.json(data["result"])
    elif model_key=="crowd_prediction":
        if st.button("Run Included Crowd Sample",key="sample_crowd",type="primary"):
            data=api_post("/api/v1/crowd_prediction/predict-sample")
            if data: st.success("Sample forecast completed and saved."); st.json(data["result"])
        st.caption("The bundled model uses Würzburg street-counter data as a proxy, not live mall footfall.")
        with st.form("form_crowd"):
            c1,c2=st.columns(2); d=c1.date_input("Forecast date",date(2024,9,16)); hour=c2.slider("Hour",0,23,12)
            station=st.selectbox("Training station",["Schoenbornstrasse","Kaiserstrasse","Spiegelstrasse"])
            temp=st.number_input("Temperature °C",-20.,50.,20.); weather=st.text_input("Weather category","partly-cloudy-day"); incidents=st.text_input("Incident category","no_incident")
            submit=st.form_submit_button("Generate forecast",type="primary")
        if submit:
            data=api_post("/api/v1/crowd/predict",json={"date":d.isoformat(),"hour":hour,"streetname":station,"temperature":temp,"weather_condition":weather,"incidents":incidents})
            if data: st.success("Forecast generated and saved."); st.json(data["result"])
    else:
        if st.button("Run Included Recommendation Sample",key="sample_recommendation",type="primary"):
            data=api_post("/api/v1/recommendation/predict-sample")
            if data: st.success("Sample recommendations completed and saved."); st.dataframe(pd.DataFrame(data["result"].get("recommendations",[])),width="stretch",hide_index=True)
        st.caption("The bundled model uses an included Instacart order history and demo product catalog.")
        with st.form("form_recommendation"):
            raw=st.text_area("Order history (JSON: list of product ID lists)","[[24852, 13176], [24852, 21137, 47209]]")
            k=st.slider("Recommendations",1,20,10); discover=st.slider("Discover items",0,k,min(2,k))
            submit=st.form_submit_button("Generate recommendations",type="primary")
        if submit:
            try: history=json.loads(raw)
            except json.JSONDecodeError: st.error("Enter valid JSON."); return
            data=api_post("/api/v1/recommendations/predict",json={"order_history":history,"k":k,"n_discover":discover})
            if data: st.success("Recommendations generated and saved."); st.dataframe(pd.DataFrame(data["result"].get("recommendations",[])),width="stretch",hide_index=True)

MODEL_FOR_PAGE={"Safety & Security":"fire_smoke","Smart Parking":"smart_parking","Sales Intelligence":"sales_prediction","Crowd Intelligence":"crowd_prediction","Recommendation Center":"recommendation","Waste Management":"waste_detection"}
if page=="Dashboard":
    overview=api_get("/api/v1/dashboard/overview")
    analytics=api_get("/api/v1/dashboard/analytics",{"days":30})
    if overview:
        latest=overview["latest"]
        fire=latest.get("fire_smoke",{}).get("result",{}); park=latest.get("smart_parking",{}).get("result",{})
        crowd=latest.get("crowd_prediction",{}).get("result",{}); sales=latest.get("sales_prediction",{}).get("result",{}); waste=latest.get("waste_detection",{}).get("result",{})
        sec=(fire.get("predicted_class") or fire.get("label") or fire.get("class") or "No data")
        fc=sales.get("forecasts",[])
        cards=[
            ("Safety sample" if latest.get("fire_smoke",{}).get("sample_run") else "Latest safety classifier",str(sec).upper(),"Benchmark image prediction" if latest.get("fire_smoke",{}).get("sample_run") else "Unverified classifier output"),
            ("Parking sample" if latest.get("smart_parking",{}).get("sample_run") else "Latest stall crop",park.get("status","No data"),"One PKLot test crop" if latest.get("smart_parking",{}).get("sample_run") else "Single-stall classification"),
            ("Crowd sample · proxy" if latest.get("crowd_prediction",{}).get("sample_run") else "Forecast crowd · proxy",f"{crowd['predicted_visitors']:,}" if "predicted_visitors" in crowd else "No data","Würzburg benchmark prediction" if latest.get("crowd_prediction",{}).get("sample_run") else "Estimated pedestrians/hour"),
            ("Sales sample" if latest.get("sales_prediction",{}).get("sample_run") else "Sales forecast",f"{fc[0]['predicted_sales']:,.0f}" if fc else "No data","UK retail benchmark" if latest.get("sales_prediction",{}).get("sample_run") else "Next forecast day"),
            ("Waste sample objects" if latest.get("waste_detection",{}).get("sample_run") else "Waste objects",waste.get("detected_objects","No data"),"Detected objects · not bin fill"),
        ]
        markup='<div class="kpi-grid">'+''.join('<div class="kpi-card"><div class="kpi-label">'+html.escape(str(label))+'</div><div class="kpi-value">'+html.escape(str(value))+'</div><div class="kpi-foot">'+html.escape(str(foot))+'</div></div>' for label,value,foot in cards)+'</div>'
        st.markdown(markup,unsafe_allow_html=True)
        st.caption("Bundled sample results are real predictions from the included project datasets. They are not live mall telemetry. Parking classifies one crop; crowd and sales use public benchmark data; waste detections do not measure bin fill.")
        left,right=st.columns([1.45,1])
        with left:
            st.markdown('<div class="section">Mall Overview · Model Activity</div>',unsafe_allow_html=True)
            if analytics and analytics["daily_runs"]:
                chart=px.bar(pd.DataFrame(analytics["daily_runs"]),x="date",y="runs",color="success",color_continuous_scale=["#2675f5","#16c7f3"],template="plotly_dark")
                chart.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=8,r=8,t=8,b=8),height=300,showlegend=False)
                st.plotly_chart(chart,width="stretch")
            else: st.info("No activity recorded yet. Run a module to populate operational trends.")
        with right:
            st.markdown('<div class="section">Module Status</div>',unsafe_allow_html=True)
            if health:
                for m in overview["models"]:
                    good=health.get("models",{}).get(m["key"],{}).get("artifact_present",False)
                    st.write(("🟢" if good else "🟠")+"  **"+m["name"]+"**")
                    st.caption(m["source"])
        st.markdown('<div class="section">Recent Activity</div>',unsafe_allow_html=True)
        if overview["recent_runs"]:
            st.dataframe(pd.DataFrame([{"Time":x["created_at"],"Module":x["model_key"],"Run type":"Bundled sample" if x.get("sample_run") else "Submitted input","Status":x["status"],"Result":json.dumps(x["result"],ensure_ascii=False)[:220]} for x in overview["recent_runs"]]),width="stretch",hide_index=True)
            safety=[]
            for run in overview["recent_runs"]:
                result=run.get("result",{})
                label=result.get("predicted_class")
                if run["model_key"]=="fire_smoke" and not run.get("sample_run") and label in {"fire","smoke"}:
                    safety.append({"Time":run["created_at"],"Model output":label,"Confidence":result.get("confidence"),"Review":"Unverified classifier output — human review required"})
            st.markdown('<div class="section">Recent Safety Signals</div>',unsafe_allow_html=True)
            if safety: st.dataframe(pd.DataFrame(safety),width="stretch",hide_index=True)
            else: st.info("No submitted fire/smoke classifications are recorded. Bundled sample predictions are listed as samples above.")
        else: st.info("No predictions or alerts have been recorded. Camera feed is not connected.")
        st.markdown('<div class="section">AI Modules</div>',unsafe_allow_html=True)
        cols=st.columns(3)
        for i,m in enumerate(overview["models"]):
            with cols[i%3]:
                st.markdown(f"**{m['name']}**")
                st.caption(m["source"])
                if st.button("Open module →",key=f"open_{m['key']}"):
                    st.session_state["page_override"]={"fire_smoke":"Safety & Security","smart_parking":"Smart Parking","sales_prediction":"Sales Intelligence","crowd_prediction":"Crowd Intelligence","recommendation":"Recommendation Center","waste_detection":"Waste Management"}[m["key"]]
                    st.rerun()
elif page=="AI Assistant":
    st.markdown('<div class="section">Intelligent Mall Operations Agent</div>',unsafe_allow_html=True)
    st.caption("Read-only assistant. It retrieves recorded figures from backend tools and preserves conversation in SQLite.")
    if "chat_session" not in st.session_state: st.session_state.chat_session=None
    if st.session_state.chat_session:
        history=api_get(f"/api/v1/agent/sessions/{st.session_state.chat_session}",{"user_key":"local-manager"})
        if history:
            for m in history["messages"]:
                with st.chat_message(m["role"]): st.markdown(m["content"])
    prompt=st.chat_input("Ask about recorded operations, forecasts, or module activity…")
    if prompt:
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving current mall data…"):
                result=api_post("/api/v1/agent/chat",json={"message":prompt,"session_id":st.session_state.chat_session,"user_key":"local-manager"})
                if result: st.session_state.chat_session=result["session_id"]; st.markdown(result["reply"])
                else: st.info("Set GEMINI_API_KEY in the backend environment to enable the assistant.")
elif page in MODEL_FOR_PAGE:
    key=MODEL_FOR_PAGE[page]
    st.markdown('<div class="section">Model Inference</div>',unsafe_allow_html=True)
    model_run(key)
    hist=api_get("/api/v1/runs",{"model":key,"limit":20})
    if hist and hist["runs"]:
        st.markdown('<div class="section">Prediction History</div>',unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"Time":x["created_at"],"Status":x["status"],"Output":json.dumps(x["result"],ensure_ascii=False)} for x in hist["runs"]]),width="stretch",hide_index=True)
    if key in {"sales_prediction","crowd_prediction"}:
        data=api_get("/api/v1/dashboard/analytics",{"days":90})
        if data and data["forecast_runs"]:
            rows=[]
            for run in data["forecast_runs"]:
                result=run["result"]
                for f in result.get("forecasts",[]): rows.append({"date":f["date"],"value":f["predicted_sales"],"kind":"Forecast","metric":"Predicted sales"})
                if "predicted_visitors" in result: rows.append({"date":result.get("forecast_for",run["created_at"]),"value":result["predicted_visitors"],"kind":"Forecast","metric":"Predicted pedestrians/hour (proxy)"})
            if rows:
                st.markdown('<div class="section">Forecast History</div>',unsafe_allow_html=True)
                fig=px.line(pd.DataFrame(rows),x="date",y="value",color="metric",markers=True,template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=320)
                st.plotly_chart(fig,width="stretch")
elif page=="Dashboard": pass
st.markdown("---")
st.caption("Prototype only · Confirm safety events with trained personnel. Public benchmark predictions do not represent live mall conditions.")
