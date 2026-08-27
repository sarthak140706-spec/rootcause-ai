# RootCause AI

**Agentic AI-Powered Industrial Failure Investigation Platform**

RootCause AI is an intelligent industrial failure investigation platform designed to detect abnormal machine behaviour, identify probable root causes, explain diagnostic decisions, and recommend corrective actions.

The system combines anomaly detection, historical failure intelligence, evidence analysis, explainable AI, multi-agent orchestration, failure simulation, persistent investigation storage, and automated PDF reporting inside a complete React + FastAPI application.

## Live Application

**[Launch RootCause AI](https://rootcause-ai-frontend.onrender.com/)**

> **Note:** RootCause AI is deployed on Render. The backend service may require a short startup period after inactivity.

---

## Overview

Industrial monitoring systems can often detect that something is wrong, but they do not always explain **why the failure occurred**, which machine conditions contributed to it, or **what corrective action should be taken next**.

RootCause AI addresses this problem by providing an end-to-end AI-driven investigation pipeline that moves beyond basic anomaly detection toward explainable root-cause analysis and actionable decision support.

The platform processes industrial machine data through multiple analytical and intelligent components:

```text
Operational Data
      ↓
Data Preprocessing
      ↓
Anomaly Detection
      ↓
Evidence Generation
      ↓
Historical Failure Intelligence
      ↓
Root-Cause Ranking
      ↓
Explainable AI
      ↓
Multi-Agent Investigation
      ↓
Corrective Recommendations
      ↓
Persistent Investigation History
      ↓
PDF Investigation Report
```

Through this pipeline, RootCause AI transforms raw industrial machine data into structured failure investigations containing anomaly assessments, supporting evidence, historical failure comparisons, ranked root-cause hypotheses, explainable diagnostic insights, and recommended corrective actions.

---

## Deployment

RootCause AI is deployed as a full-stack web application with the frontend and backend hosted separately on Render.

| Component | Technology | Deployment |
|---|---|---|
| Frontend | React + TypeScript + Vite | Render Static Site |
| Backend | FastAPI + Python | Render Web Service |
| Machine Learning | Scikit-learn | Backend |
| Data Processing | Pandas + NumPy | Backend |
| Model Persistence | Joblib | Backend |
| Reporting | ReportLab | Backend |
| Investigation Storage | SQLite | Backend |

### Live Demo

**Application:** [https://rootcause-ai-frontend.onrender.com/](https://rootcause-ai-frontend.onrender.com/)

The deployed React frontend communicates with the FastAPI backend to execute the complete investigation workflow, including:

- Machine failure simulation
- Anomaly detection
- Evidence generation
- Historical failure analysis
- Root-cause identification and ranking
- Explainable AI analysis
- Multi-agent investigation
- Corrective action recommendations
- Investigation history
- Automated PDF report generation

---

## Application Architecture

RootCause AI follows a modular architecture that separates the user interface, API layer, AI agents, machine-learning components, investigation engines, and persistence layer.

```text
                    ┌─────────────────────────────┐
                    │        React Frontend       │
                    │   TypeScript + Vite UI      │
                    └──────────────┬──────────────┘
                                   │
                                   │ REST API
                                   ▼
                    ┌─────────────────────────────┐
                    │       FastAPI Backend       │
                    │     API & Orchestration     │
                    └──────────────┬──────────────┘
                                   │
             ┌─────────────────────┼─────────────────────┐
             │                     │                     │
             ▼                     ▼                     ▼
     ┌───────────────┐    ┌────────────────┐    ┌────────────────┐
     │ AI Agent Layer│    │ ML / Analytics │    │   Persistence  │
     └───────┬───────┘    └────────┬───────┘    └────────────────┘
             │                     │
             ▼                     ▼
     Multi-Agent RCA       Anomaly Detection
     Evidence Analysis     Historical Analysis
     Explainability        Root-Cause Engine
     Recommendations       Failure Simulation
             │                     │
             └──────────┬──────────┘
                        ▼
              ┌───────────────────┐
              │ Investigation     │
              │ Results & Reports │
              └───────────────────┘
```

The modular design allows each analytical component to operate independently while being coordinated through the investigation pipeline.

---

## Core Capabilities

RootCause AI provides a complete industrial failure investigation workflow rather than functioning only as an anomaly detector.

### Anomaly Detection

Machine operating conditions are evaluated using a trained Isolation Forest model to determine whether the current behaviour deviates significantly from normal operating patterns.

### Evidence Generation

Detected abnormalities are converted into structured evidence by analysing machine parameters and their relationships with normal operating behaviour.

### Historical Failure Intelligence

Current machine conditions are compared with historical failure profiles to identify similarities with previously observed failure patterns.

### Root-Cause Analysis

Evidence from anomaly detection, machine conditions, and historical intelligence is combined to rank probable root causes and produce structured diagnostic hypotheses.

### Explainable AI

The explainability layer provides information about which machine parameters contributed most strongly to the diagnostic result, improving transparency and interpretability.

### Multi-Agent Investigation

Specialized AI agents coordinate different stages of the investigation, including anomaly analysis, evidence interpretation, historical analysis, root-cause reasoning, explainability, and recommendation generation.

### Corrective Recommendations

The recommendation engine converts diagnostic findings into actionable corrective measures that can assist maintenance and operational decision-making.

### Failure Simulation

The system supports simulated industrial failure scenarios, allowing the complete investigation pipeline to be demonstrated and evaluated without requiring a live industrial machine.

### Persistent Investigation History

Completed investigations are stored so that previous diagnostic results can be retrieved and reviewed later.

### Automated PDF Reporting

RootCause AI automatically generates structured PDF investigation reports containing the important diagnostic findings and recommendations produced by the system.

---

## Technology Stack

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS

### Backend

- Python
- FastAPI
- Uvicorn
- Pydantic

### Machine Learning & Data Processing

- Scikit-learn
- Isolation Forest
- Pandas
- NumPy
- SciPy
- Joblib

### Reporting & Persistence

- ReportLab
- SQLite

### Deployment

- Render Web Service
- Render Static Site
- GitHub

---

## Live Application

You can explore the deployed version of RootCause AI here:

### **[Launch RootCause AI →](https://rootcause-ai-frontend.onrender.com/)**

The live application provides access to the complete user interface and allows the RootCause AI investigation workflow to be demonstrated directly from the browser.

---
