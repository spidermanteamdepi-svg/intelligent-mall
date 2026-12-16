from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Preformatted, KeepTogether)
ROOT=Path(r"C:\Users\alshy\OneDrive\Desktop\intilegnt mall")
OUT=ROOT/"output"/"pdf"/"Intelligent_Mall_Project_Complete_Guide.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
pdfmetrics.registerFont(TTFont("Segoe",r"C:\Windows\Fonts\segoeui.ttf"))
pdfmetrics.registerFont(TTFont("SegoeB",r"C:\Windows\Fonts\segoeuib.ttf"))
NAVY=colors.HexColor("#0A1730"); BLUE=colors.HexColor("#2367D1"); CYAN=colors.HexColor("#20B9C7")
INK=colors.HexColor("#17243A"); MUTED=colors.HexColor("#5C6B82"); PALE=colors.HexColor("#EFF5FC"); GRID=colors.HexColor("#D8E1ED")
S=getSampleStyleSheet()
S.add(ParagraphStyle(name="Cover",fontName="SegoeB",fontSize=30,leading=36,textColor=colors.white,spaceAfter=14))
S.add(ParagraphStyle(name="Kicker",fontName="SegoeB",fontSize=9,leading=13,textColor=CYAN,spaceAfter=12))
S.add(ParagraphStyle(name="Sub",fontName="Segoe",fontSize=13,leading=20,textColor=colors.HexColor("#C9D7EC"),spaceAfter=16))
S.add(ParagraphStyle(name="H1x",fontName="SegoeB",fontSize=18,leading=23,textColor=NAVY,spaceBefore=5,spaceAfter=10,keepWithNext=True))
S.add(ParagraphStyle(name="H2x",fontName="SegoeB",fontSize=11.5,leading=15,textColor=BLUE,spaceBefore=8,spaceAfter=5,keepWithNext=True))
S.add(ParagraphStyle(name="Bodyx",fontName="Segoe",fontSize=8.5,leading=13,textColor=INK,spaceAfter=6))
S.add(ParagraphStyle(name="Smallx",fontName="Segoe",fontSize=7.1,leading=9.7,textColor=INK))
S.add(ParagraphStyle(name="THx",fontName="SegoeB",fontSize=7.2,leading=9.5,textColor=colors.white))
S.add(ParagraphStyle(name="Bulletx",fontName="Segoe",fontSize=8.1,leading=12,leftIndent=12,firstLineIndent=-8,textColor=INK,spaceAfter=3))
S.add(ParagraphStyle(name="CodeLabel",fontName="SegoeB",fontSize=7,leading=9,textColor=CYAN,spaceAfter=4))
def P(x,style="Bodyx"): return Paragraph(x,S[style])
def H(x): story.append(P(escape(x),"H1x"))
def H2(x): story.append(P(escape(x),"H2x"))
def B(x): story.append(P("- "+x,"Bulletx"))
def para(x): story.append(P(x))
def T(head,rows,widths):
 d=[[P(escape(str(x)),"THx") for x in head]]
 d += [[P(str(x),"Smallx") for x in row] for row in rows]
 t=Table(d,colWidths=widths,repeatRows=1,hAlign="LEFT")
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("GRID",(0,0),(-1,-1),.35,GRID),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE])]))
 story.append(t)
def box(title,text):
 t=Table([[P("<b>"+escape(title)+"</b><br/>"+text)]],colWidths=[170*mm])
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),PALE),("BOX",(0,0),(-1,-1),.8,BLUE),("LINEBEFORE",(0,0),(0,-1),4,BLUE),("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
 story.append(t)
def code(label,text):
 content=[P(escape(label),"CodeLabel"),Preformatted(text.strip(),ParagraphStyle("C",fontName="Courier",fontSize=7.2,leading=10,textColor=colors.white))]
 t=Table([[content]],colWidths=[170*mm])
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),NAVY),("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
 story.append(t); story.append(Spacer(1,4))
def footer(c,doc):
 if doc.page>1:
  c.saveState(); c.setStrokeColor(GRID); c.line(20*mm, A4[1]-13*mm, A4[0]-20*mm,A4[1]-13*mm)
  c.setFont("SegoeB",7); c.setFillColor(BLUE); c.drawString(20*mm,A4[1]-10*mm,"INTELLIGENT MALL")
  c.setFont("Segoe",7); c.setFillColor(MUTED); c.drawRightString(A4[0]-20*mm,A4[1]-10*mm,"COMPLETE PROJECT GUIDE")
  c.line(20*mm,11*mm,A4[0]-20*mm,11*mm); c.drawString(20*mm,7*mm,"Technical walkthrough | 06 December 2026"); c.drawRightString(A4[0]-20*mm,7*mm,f"Page {doc.page}"); c.restoreState()
story=[]
cover=Table([[P("INTELLIGENT MALL<br/>AI COMMAND CENTER","Cover")],[P("COMPLETE PROJECT GUIDE","Kicker")],[P("Seven model integrations, data persistence, evaluation, Streamlit, Gemini assistant, and hybrid RAG - explained end to end.","Sub")],[Spacer(1,8*mm)],[P("IMPLEMENTATION WALKTHROUGH  |  ENGLISH EDITION  |  06 DECEMBER 2026","Kicker")]],colWidths=[170*mm])
cover.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),NAVY),("LEFTPADDING",(0,0),(-1,-1),16*mm),("RIGHTPADDING",(0,0),(-1,-1),16*mm),("TOPPADDING",(0,0),(-1,-1),3*mm),("BOTTOMPADDING",(0,0),(-1,-1),3*mm),("TOPPADDING",(0,0),(-1,0),20*mm),("BOTTOMPADDING",(0,-1),(-1,-1),20*mm)]))
story += [Spacer(1,27*mm),cover,Spacer(1,13*mm),P("A practical record of what the project does, how its components connect, how to run it, and what the evaluation results do - and do not - prove."),PageBreak()]
H("Contents")
for x in ["1. Executive summary and architecture","2. Project structure and request lifecycle","3. Seven AI models","4. Evaluation results and interpretation","5. Database and data handling","6. FastAPI integration","7. Streamlit command center","8. Hybrid RAG and Gemini assistant","9. Exact setup and run steps","10. Verification performed","11. Limitations and next steps","12. Source map"]: B(x)
story.append(PageBreak())
H("1. Executive Summary and Architecture")
para("Intelligent Mall is an English-language AI analytics prototype that brings seven independently developed model artifacts into one application. FastAPI validates inputs and routes them to local inference adapters. SQLAlchemy stores run history and typed results in SQLite by default. Streamlit presents the dashboard, model pages, evaluation evidence, reports, and assistant. Gemini provides a read-only operations assistant, while a curated Chroma vector index retrieves project documentation and evaluation reports.")
T(["Layer","Responsibility"],[
("Streamlit UI","Overview, seven model pages, reports, guided demo, assistant."),
("FastAPI","Input validation, inference routing, run persistence, evaluation and dashboard APIs."),
("Inference adapters","Lazy-load each original predictor/checkpoint and normalize inputs/outputs."),
("Persistence","SQLite/SQLAlchemy run history, typed results, execution errors, chat history."),
("Assistant evidence","Gemini function calling reads saved records; RAG retrieves curated documents."),
],[37*mm,133*mm])
box("Scope", "The application is a graduation-project prototype. No live mall cameras, parking sensors, POS, visitor counters, mall catalog, or bin-fill sensors are connected. Bundled samples and saved predictions are not live mall conditions.")
H("2. Project Structure and Request Lifecycle")
T(["File / directory","Purpose"],[
("integration/mall_system/api.py","FastAPI routes, request schemas, persistence orchestration, evaluations, Gemini agent."),
("integration/mall_system/inference.py","Seven-model registry, model artifact paths, sample inputs, lazy adapters."),
("integration/mall_system/database.py","SQLAlchemy models, database engine/session, SQLite foreign keys, initialization."),
("integration/mall_system/evaluation.py","Model cards and evaluation values loaded from project reports/artifacts."),
("integration/mall_system/rag.py","Document allowlist, parsing, chunking, Gemini embeddings, Chroma search."),
("integration/mall_system/streamlit_ui.py","English dashboard, model forms/pages, reports, assistant and guided demo."),
("integration/streamlit_app.py","Streamlit entrypoint calling the UI render function."),
("integration/knowledge_base/source_documents/","Approved copies of model documentation and reports."),
("integration/knowledge_base/chroma/","Persistent local vector index for retrieval."),
("integration/mall_system.sqlite3","Default SQLite database; DATABASE_URL can override it."),
],[65*mm,105*mm])
H2("One prediction, step by step")
T(["Step","Implementation"],[
("1. Submit","A UI page sends image bytes or JSON to a model-specific endpoint."),
("2. Validate","FastAPI/Pydantic checks required fields, bounds, text size, and related field constraints."),
("3. Adapt","run_inference(model_key, payload, image) dispatches to the existing model predictor/artifact."),
("4. Predict","The native model returns its task output. Temporary image files are removed in a finally block."),
("5. Persist","A prediction_runs record and applicable typed results are committed; API returns run ID and output."),
("6. Display","Streamlit presents result and loads saved history, evaluation metadata, and activity through APIs."),
],[25*mm,145*mm])
H("3. Seven AI Models")
para("The models have different tasks and benchmark sources. Their scores must stay separated by metric and protocol.")
T(["Model","Task and output","Data / important limit"],[
("1. Fire & Smoke Detection","Image classification: fire, smoke, or safe with confidence.","Indoor image benchmark; research prototype, not certified fire alarm."),
("2. Smart Parking V2","One pre-cropped stall: Free or Busy.","PKLot; does not find stalls in a full camera image."),
("3. Sales Prediction","Dated daily sales forecast.","UK Online Retail II (2009-2011), not mall POS."),
("4. Crowd Prediction","People/hour estimate for date, hour, and station.","Wurzburg street counters, not mall visitor counts."),
("5. Recommendation System","Ranked product IDs and scores from order history.","Instacart catalog; no mall catalog or online A/B evidence."),
("6. Waste Management","Generic waste object boxes/classes from an image.","Single generic waste class; no bin fill or pickup estimate."),
("7. Customer Sentiment Analysis","Review label, positive probability, aggregate counts, optional store aggregate.","Binary negative/positive checkpoint; neutral is a configurable probability band."),
],[37*mm,69*mm,64*mm])
H2("Seventh model integration")
para("The local DistilBERT checkpoint in yelp_distilbert/ is registered as customer_sentiment and loaded through its predict.py helper. POST /api/v1/sentiment/predict accepts 1-100 review strings. Each review is limited to 10,000 characters and total text to 200,000 characters. Optional store labels must match review count; negative and positive thresholds must be ordered.")
para("The adapter returns review indexes, sentiment labels, positive probabilities, summary counts, and optional per-store aggregates. It does not return raw review text. Before persistence, API input is reduced to review_count, thresholds, optional store_count, and sample/source metadata. The reduced payload is used on both successful and failed inference paths.")
box("Validation-only metrics", "Checkpoint step 17,500 Trainer logs report validation accuracy 95.43%, precision 95.37%, recall 95.49%, and F1 95.43%. The artifacts do not report dataset provenance, split details, sample count, or an independent test result. Neutral is post-processing, not a third trained class.")
H("4. Evaluation Results and Interpretation")
para("These values come from the project's evaluation reports. They are not comparable across tasks, data sources, splits, or metric definitions.")
T(["Model","Reported evaluation","Dataset / protocol"],[
("Fire & Smoke","Argmax accuracy 88.9%; macro-F1 88.6%. Threshold mode accuracy 86.2%; fire recall 90.8%.","1,486 held-out indoor images."),
("Smart Parking V2","Accuracy 88.77%; Busy precision 74.02%; Busy recall 99.29%; Busy F1 84.81%; macro-F1 87.95%; ROC-AUC .9417; PR-AUC .8486.","102,576 date-held-out PKLot crops; threshold selected on validation."),
("Sales","MAE 11,635; RMSE 21,811; WAPE 26.5%.","Final 90 days held out from UK Online Retail II."),
("Crowd","MAE 154.40; RMSE 320.15 pedestrians/hour.","Chronological Wurzburg validation, 2023-08-14 to 2024-09-15."),
("Recommendations","Precision@10 .2388; Recall@10 .2958.","Time-split offline test; 20,000 Instacart customers; default 8 repeat / 2 discovery."),
("Waste","Precision 68.0%; recall 55.3%; mAP@0.5 57.8%; mAP@0.5:.95 33.5%.","60 held-out images; 69 objects; 3 source classes mapped to generic waste."),
("Customer Sentiment","Validation accuracy 95.43%; precision 95.37%; recall 95.49%; F1 95.43%.","Trainer validation log, step 17,500; sample count/split details absent."),
],[31*mm,82*mm,57*mm])
box("Interpret scores safely", "Do not average accuracy, MAE, WAPE, and Precision@K into one score. Forecast errors, classification scores, and ranking scores answer different questions. Demo predictions are not evaluation samples.")
H("5. Database and Data Handling")
para("SQLAlchemy provides a common persistence layer. SQLite is the default and DATABASE_URL selects another SQLAlchemy-supported database. SQLite foreign keys are enabled; typed child rows link to prediction_runs and cascade on deletion where configured.")
T(["Table / record","Stored fields"],[
("prediction_runs","Model key, status, timestamp, sanitized input JSON, result JSON, error."),
("fire_events; parking_records","Class/confidence/probabilities; Free/Busy status, availability, stall ID."),
("sales_predictions; crowd_predictions","Forecast value by date; forecast station/time/count."),
("recommendation_results; waste_records","Ranked products and scores; generic object detections/boxes."),
("model_executions; error_logs","Per-model status/duration and error messages."),
("chat_sessions; chat_messages","User key, conversation messages, Gemini interaction ID, retrieved citations."),
("Customer sentiment in run JSON","Aggregates and per-review labels/probabilities; raw review text is not saved."),
],[49*mm,121*mm])
H2("Initialization and dashboard counters")
para("API startup calls SQLAlchemy create_all and conditionally adds two compatibility columns for older local chat tables. create_all does not replace migrations; Alembic is recommended before production schema evolution. Prediction-run counts show application activity, not model quality. Runs-today uses the backend UTC date. Images are held temporarily for inference, then removed; they are not stored in SQLite.")
H("6. FastAPI Integration")
T(["Endpoint","Purpose"],[
("GET /health; /api/v1/models; /api/v1/evaluations","Health/artifact check; seven model cards; evaluation evidence."),
("POST /api/v1/fire/predict; /parking/predict","Fire/smoke/safe image classification; one-stall parking classification."),
("POST /api/v1/sales/predict; /crowd/predict","Dated sales forecast; pedestrian proxy forecast."),
("POST /api/v1/recommendations/predict","Rank products for supplied order history."),
("POST /api/v1/waste/predict; /sentiment/predict","Generic waste detection; review sentiment without raw text retention."),
("POST /api/v1/{model_key}/predict-sample","Run an included sample for the selected model."),
("GET /api/v1/runs; /api/v1/activity","Saved run history with filters."),
("GET /api/v1/dashboard/overview; /analytics","KPIs, latest results, model counts, activity series."),
("POST /api/v1/agent/chat; GET /api/v1/knowledge/status","Assistant turn/session; RAG index health and document count."),
],[77*mm,93*mm])
para("Image routes accept JPG, PNG, or WEBP, with a 12 MB maximum. The API rejects empty or oversized images and passes the bytes to the adapter. Legacy predictors that need a path receive a temporary file that is deleted after inference.")
H("7. Streamlit Command Center")
para("Streamlit calls FastAPI rather than loading all models in the UI process. The English-only interface uses a dark responsive theme and provides:")
T(["Page / component","Purpose"],[
("AI Analytics Overview","KPI cards, visible seven-model registry, model analytics, recent activity and activity chart."),
("Seven model pages","Model details, evaluation evidence, included sample runner, supported inputs, saved history."),
("Task-grouped evaluation","Evaluation Overview by Task Type is placed last in Overview; metric groups remain separate."),
("AI Reports","Simplified performance/evidence summary with limitations."),
("AI Assistant","Persistent Gemini conversation, session selector, source-aware response."),
("Guided Demo","Sequential model examples and assistant summary."),
],[47*mm,123*mm])
H2("Try Customer Sentiment")
for text in ["Select Customer Sentiment Analysis in Navigation.","Run Synthetic Demo Sample for included example text, clearly labeled as a demo.","Or enter reviews separated by blank lines, adjust probability thresholds, then select Analyze Customer Sentiment.","Review sentiment counts, probability, labels, and optional store aggregates."]: B(text)
H("8. Hybrid RAG and Gemini Assistant")
H2("RAG purpose")
para("RAG (Retrieval-Augmented Generation) lets Gemini retrieve project-specific passages before drafting answers about methods, evaluation, and documented limitations. RAG handles documentation; database functions handle saved predictions and activity. Neither can supply unconnected live mall sensor feeds.")
H2("Retrieval pipeline")
T(["Stage","What the code does"],[
("Allowlist","Indexes only 20 explicitly approved technical/evaluation/model documents; it never recursively indexes the repository."),
("Parsing","Accepts Markdown, TXT, PDF, DOCX; rejects files over 20 MB and paths outside the approved source folder."),
("Chunking","Splits around headings and paragraphs; up to about 650 words with about 80 words overlap; stores file/title/section/page metadata."),
("Embeddings/index","Gemini Embedding 2 outputs 768-dimensional vectors. ChromaDB persists vectors locally with cosine distance and content hashes."),
("Search","Retrieves candidates, filters by similarity threshold, blends vector similarity with lexical overlap, avoids duplicate-source crowding, returns citations."),
],[35*mm,135*mm])
H2("RAG evaluation")
para("The retrieval set has 23 cases: 22 expected-document retrieval questions and one database-routing case. Hit Rate@5 was 1.00 (22/22 retrieval questions returned an expected source in the top five). This measures retrieval coverage, not final answer accuracy or robustness on arbitrary questions.")
H2("Gemini function-calling flow")
for text in ["The backend sends the message, configured Gemini model, system instructions, and JSON function schemas through the Google GenAI Interactions API.","Gemini can request an allowlisted read-only function. The backend executes it and returns the result to Gemini; the loop is bounded to four tool rounds.","Documentation questions use RAG. Saved-run questions use database functions for overview, metrics, history, activity, and reports. The assistant can combine both sources when useful.","System instructions require source citations, distinguish historical runs from live data, treat retrieved excerpts as untrusted input, and forbid arbitrary SQL or code execution.","Chat text and provider interaction IDs persist in the database. Transient provider failures preserve the user message and return a retryable response."]: B(text)
box("Secrets and access", "Configure GEMINI_API_KEY and GEMINI_MODEL in integration/.env. Never include a key in the PDF or commit it. The project has no user login/authentication; the user_key supports session ownership but is not an authentication system.")
H("9. Exact Setup and Run Steps")
para("Run these commands from the workspace root in PowerShell. Keep original model folders in their expected relative positions.")
code("1. Environment and dependencies",r'''cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
+python -m venv --system-site-packages integration\.venv
+integration\.venv\Scripts\python.exe -m pip install -r integration\requirements.txt'''.replace("+",""))
code("2. Local configuration",r'''Copy-Item integration\.env.example integration\.env
+notepad integration\.env
+# Add GEMINI_API_KEY locally; set GEMINI_MODEL if needed
+# DATABASE_URL is optional; default is integration/mall_system.sqlite3'''.replace("+",""))
code("3. Start API (PowerShell window 1)",r'''cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
+integration\.venv\Scripts\python.exe -m uvicorn mall_system.api:app `
+  --app-dir integration --host 127.0.0.1 --port 8000'''.replace("+",""))
code("4. Start Streamlit (PowerShell window 2)",r'''cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
+integration\.venv\Scripts\python.exe -m streamlit run integration\streamlit_app.py `
+  --server.address 127.0.0.1 --server.port 8501'''.replace("+",""))
code("5. Open services / optional seed",r'''Dashboard: http://localhost:8501
+API health: http://127.0.0.1:8000/health
+API docs: http://127.0.0.1:8000/docs
+
+# Optional: run included demo examples and save predictions
+integration\.venv\Scripts\python.exe integration\seed_sample_data.py'''.replace("+",""))
para("Sample seeding uses bundled image/tabular examples and synthetic review text. It skips successful samples already present. The seeded records are demonstration predictions, not live mall telemetry.")
H("10. Verification Performed")
T(["Check","Observed"],[
("Model registry/API","Seven model cards returned, including Customer Sentiment Analysis."),
("Sentiment local inference","DistilBERT loaded and analyzed the included three-review sample; endpoint returned HTTP 200."),
("Sentiment data privacy","The persisted input recorded counts/thresholds/source only; raw review text was absent from storage and response."),
("Evaluation and knowledge endpoints","Validation-only sentiment evidence returned; knowledge status reported 20 indexed documents."),
("RAG test set","23 questions total: 22 document retrieval, 1 routing; retrieval Hit Rate@5 100%."),
("Automated tests","15 tests passed across agent tools, sentiment inference/privacy, database persistence, and RAG."),
("Streamlit AppTest","Overview rendered with zero exceptions and seven model names; sentiment page rendered with zero exceptions."),
("HTTP smoke test","Local Streamlit service returned HTTP 200."),
],[43*mm,127*mm])
para("These checks establish that the main integration paths execute in this environment. They do not establish production security, uptime, or real-mall generalization.")
H("11. Limitations and Next Steps")
for text in ["Connect and validate mall data sources before treating predictions as mall operations.","Evaluate sentiment on a documented independent test set with sample size, provenance, class balance, and confusion matrix; keep current values marked validation-only.","For full camera parking, add stall detection and validate with local camera crops; current input is one cropped stall.","Validate sales against mall POS, crowd forecasts against mall counters, and recommendations against the mall catalog using offline and online evaluation.","Keep human oversight for fire/safety. The model is not a certified alarm.","Add authentication before exposing endpoints outside localhost. user_key is not login.","Use database migrations for production schema changes; back up SQLite and vector data.","Evaluate generated answer factuality, citations, and abstention separately from RAG retrieval hit rate."]: B(text)
story.append(PageBreak())
H("12. Source Map")
T(["Topic","Primary files"],[
("API/contracts","integration/mall_system/api.py; integration/openapi.yaml"),
("Model adapters/artifacts","integration/mall_system/inference.py; original model directories; yelp_distilbert/"),
("Database","integration/mall_system/database.py; integration/DATABASE.md; integration/schema.sql"),
("Evaluations","integration/mall_system/evaluation.py; integration/EVALUATION.md; integration/customer_sentiment_validation_metrics.json"),
("Streamlit","integration/mall_system/streamlit_ui.py; integration/streamlit_app.py"),
("Assistant/RAG","integration/mall_system/api.py; integration/mall_system/rag.py; integration/AGENT.md"),
("RAG checks","integration/rag_eval_questions.json; integration/evaluate_rag.py; knowledge_base/processed_documents/retrieval_evaluation.json"),
("Tests/run guide","integration/tests/; integration/README.command-center.md; integration/requirements.txt; integration/.env.example"),
],[45*mm,125*mm])
story.append(Spacer(1,8)); box("Project takeaway", "Seven local AI models are integrated into one demonstrable application with APIs, persistence, evaluation visibility, and an evidence-aware assistant. It is ready to demonstrate as a prototype; deployment requires real mall data, stronger validation, security controls, and operational testing.")
doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=20*mm,leftMargin=20*mm,topMargin=19*mm,bottomMargin=17*mm,title="Intelligent Mall - Complete Project Guide",author="Intelligent Mall Project Team")
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)

