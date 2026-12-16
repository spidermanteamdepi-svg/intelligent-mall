<div align="center">

# 🏬 Intelligent Mall

### One dashboard that helps a mall see problems early and act faster

Six AI models for **safety, operations and sales**, served through one API and one command-center dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/Transformers-DistilBERT-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting-0F9D58)
![SQLite](https://img.shields.io/badge/SQLite-Storage-003B57?logo=sqlite&logoColor=white)
![Status](https://img.shields.io/badge/Status-Prototype%20(TRL%204)-orange)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [The Problem](#-the-problem)
- [Target Users](#-target-users)
- [The Six Models](#-the-six-models)
- [System Architecture](#-system-architecture)
- [Model Details and Results](#-model-details-and-results)
- [Fire-Fighting Robot](#-fire-fighting-robot)
- [AI Assistant (Gemini + RAG)](#-ai-assistant-gemini--rag)
- [Why One Platform](#-why-one-platform)
- [Project Status](#-project-status)
- [Getting Started](#-getting-started)
- [Roadmap](#-roadmap)
- [Business Model](#-business-model-proposed)
- [Team](#-team)
- [License](#-license)

---

## 🔎 Overview

Traditional shopping malls depend on manual monitoring and reactive decisions. **Intelligent Mall** replaces scattered tools with a single command center that combines six AI models into one workflow: an input goes in, the right model runs, the result is saved, and the dashboard shows results, history and reports.

The platform covers three areas:

| Area | What it delivers |
|---|---|
| 🛡️ **Safety** | Fire and smoke detection, plus a fire-fighting robot prototype |
| ⚙️ **Operations** | Smart parking status and crowd forecasting |
| 📈 **Sales and customers** | Sales forecasting, review sentiment analysis and product recommendations |

> **Important:** Intelligent Mall **complements** certified fire systems. It does **not** replace them. The fire model is not a certified alarm.

---

## ❗ The Problem

Malls that rely on manual monitoring struggle to:

1. Detect potential safety risks early
2. Manage resources and operations efficiently
3. Understand customer needs and behavior
4. Anticipate demand and make informed decisions
5. Provide a personalized shopping experience

The result is operational inefficiency, delayed responses and missed opportunities to improve customer satisfaction.

---

## 👥 Target Users

- **Primary:** mall management and control-room operators
- Safety managers who protect visitors
- Store owners planning stock and offers
- Also: shoppers and drivers, tenants, civil-defense teams and insurers

**Starting market:** enclosed malls, with a pilot in Assiut, then Upper Egypt and Greater Cairo. The design assumes a 24/7 control room with 2–4 operators (an assumption still to be validated).

---

## 🤖 The Six Models

| # | Model | What it does | Technique | Business value |
|---|---|---|---|---|
| 1 | 🔥 **Fire & Smoke** | Classifies an image as fire, smoke or safe | Custom CNN | Earlier warning, less damage |
| 2 | 🅿️ **Smart Parking** | Says whether one stall is free or busy | CNN on a stall crop | Less searching, better visit |
| 3 | 💬 **Review Sentiment** | Labels reviews positive or negative | DistilBERT (NLP) | Spot unhappy customers fast |
| 4 | 💰 **Sales Forecast** | Predicts daily sales | XGBoost | Plan stock and offers |
| 5 | 👣 **Crowd Forecast** | Predicts people per hour | Regression on time and weather | Plan staff and security |
| 6 | 🛍️ **Recommendation** | Suggests 10 products per shopper | Purchase history + item-based CF | Grow baskets and loyalty |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Input<br/>image, reviews, or order and date data] --> B[FastAPI<br/>validates and routes]
    B --> C[Model<br/>runs inference]
    C --> D[(SQLite<br/>stores runs and results)]
    D --> E[Streamlit Dashboard<br/>results, history, reports]
    D --> F[Gemini Assistant<br/>read-only functions + RAG]
    F --> E
```

**Flow:** `Input → FastAPI → Model → SQLite → Streamlit`, with an assistant layer on top that reads saved results.

---

## 📊 Model Details and Results

### 🔥 Fire and Smoke Detection

- 96×96 input, 4 convolution blocks, **2.46M parameters**
- **9,906 images:** 2,253 fire, 3,369 smoke, 4,284 safe
- Test on 1,486 images: **88.9% accuracy** (default decision rule)
- Early stopping at epoch 21, weights restored from epoch 12

**Safety trade-off (threshold 0.2):** fire recall rises from **84.3% to 90.8%**, while safe images flagged as fire rise from **6.5% to 12.6%**.

**How the model evolved**

| Version | Approach | Outcome |
|---|---|---|
| **V1** | Whole-image CNN | Fast and accurate, but cannot say *where* the fire is |
| **V2** | R-CNN-style sliding windows | Finds location, but 10–183 s per image (25,006 windows, 61.6 s on one image) is too slow for live response |
| **V3** | YOLO detector | One pass returns a box and class per frame, so the robot gets the fire position at once |

Grid-cell batching, an HSV colour check and a 3-frame vote cut the pipeline to **under 0.5 s on a CPU**.

### 🅿️ Smart Parking

| Accuracy | Busy recall | Busy precision | Test crops |
|:---:|:---:|:---:|:---:|
| **88.77%** | **99.29%** | **74.02%** | **102,576** |

- CNN classifies one cropped stall as free or busy
- PKLot public dataset, with the test split separated by date
- Each stall is cropped first instead of sending the whole frame
- Tuned to rarely miss a busy stall, so some free stalls show as busy
- Stall positions must be defined for each camera

### 💬 Review Sentiment Analysis

| Validation accuracy | F1 |
|:---:|:---:|
| **95.43%** | **95.43%** |

- DistilBERT text classifier: review in, positive or negative out
- A configurable probability band can mark reviews as neutral
- Up to 100 reviews per request; raw review text is not stored
- Still needs an independent test set and testing on Arabic mall reviews

### 💰 Sales Forecasting

- About 1M clean rows turned into **739 daily totals**
- Features: past days, rolling averages, calendar
- Tested on the last 90 days
- Best for **1–7 days ahead**
- Trained on UK online retail data (2009–2011), so it is a demonstration only

### 👣 Crowd Forecasting

| MAE | RMSE |
|:---:|:---:|
| **154** people/hour | **320** people/hour |

- Inputs: date, hour, location, temperature, weather, incidents
- Output: expected people per hour
- Validated on a later period, Aug 2023 to Sep 2024
- Street data stands in for mall visitors; real mall counters are needed

### 🛍️ Recommendation System

- Returning shopper: purchase history + item-based collaborative filtering
- New shopper: most popular products
- Instacart data; each customer's last order is the test (20,000 customers)
- Mixes in new items on purpose: precision drops 2.6 points (26.5 to 23.9) so shoppers discover new products
- Online grocery data, offline test only

---

## 🤖 Fire-Fighting Robot

A prototype that turns detection into action:

1. Overhead camera sees the area
2. Model detects fire or smoke
3. BFS plans the shortest path on a map
4. ArUco marker tracks the robot
5. Arduino robot drives to the fire

**Status**

- Prototype at **TRL 4** (lab validation), moving to TRL 5 once the robot runs the full loop in the arena
- Safety rules built into the design: no water in electrical rooms, human supervision stays in the loop
- **403 automated tests** pass on Windows and Linux
- Four run modes: **simulation, live demo, live CCTV, robot hardware**
- Next: test on a physical camera and measure end-to-end response time

---

## 🧠 AI Assistant (Gemini + RAG)

- **Gemini assistant** reads saved results through read-only functions
- **RAG** answers questions from project documents with citations
- Retrieval test: the expected source appeared in the top 5 for **22 of 22** questions

---

## ⚖️ Why One Platform

| What the mall needs | Manual monitoring | Separate point systems | **Intelligent Mall** |
|---|---|---|---|
| Fire warning | Depends on who is watching | Smoke and heat sensors | Camera classification, adds a visual check |
| Parking status | Staff walk the lot | Bay sensors or dedicated system | Camera crops per stall |
| Forecasts | Experience and guesswork | Separate reporting tools | Sales and crowd in one place |
| Customer insight | Reading reviews by hand | A separate service | Sentiment and recommendations |
| One view and history | No | Several screens | One dashboard with saved runs |

---

## ✅ Project Status

| ✔️ Working today | ⚠️ Not yet |
|---|---|
| Models integrated through APIs | No live mall cameras, parking sensors or sales system |
| Dashboard with saved history | Sales, crowd and recommendations use public data |
| Evaluation reports | Fire model is not a certified alarm |
| Assistant with project RAG | No user login |

---

## 🚀 Getting Started

> Replace the placeholders below with your actual repository paths and entry points.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/intelligent-mall.git
cd intelligent-mall

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env             # add your Gemini API key

# 5. Start the API
uvicorn app.main:app --reload

# 6. Start the dashboard (in a second terminal)
streamlit run dashboard/app.py
```

---

## 🗺️ Roadmap

- [ ] Collect real mall data and retrain the models
- [ ] Detect parking stalls automatically in a full camera image
- [ ] Test the robot on a real camera feed and measure response time
- [ ] Add user login and security
- [ ] Validate sentiment model on Arabic mall reviews with an independent test set
- [ ] Pilot in one mall in Assiut

---

## 💼 Business Model (Proposed)

- **Who pays:** mall owners and operators, large commercial centers, and optionally tenants who want sales and review insights
- **How we earn:** one-time setup and camera integration, monthly subscription per module, support and model retraining on mall data
- **How we start:** pilot in one Assiut mall with one or two modules, measuring response time, false alarms and forecast error

Pricing and market size are still to be validated with mall managers.

---

## 👨‍💻 Team

**Team Spider Man** · Digital Egypt Pioneers
**Supervisor:** Mahmoud Talaat

| # | Member |
|---|---|
| 1 | Abdelrhman Mustafa Kolkela |
| 2 | AbdElhalim Ibrahim Farghaly |
| 3 | Abdelrhman Mahmoud Hussein |
| 4 | Nadine Ali Mohamed |
| 5 | Shaimaa Abdelhamid Abdelmonem |
| 6 | Engy Talaat Thabet |

---

## 🤝 Looking for a Pilot Mall

We are looking for a pilot mall to test Intelligent Mall on real data. If you operate a mall and want to try it, please open an issue or reach out to the team.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.

<div align="center">

**A smarter mall, one dashboard.**

</div>
