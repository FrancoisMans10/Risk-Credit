# Credit Risk Assessment Using Gaussian Mixture Models

> **Authors:** François Mansare & Marcellin Soukroumde  
> **Institution:** ENSIAS — Digital Engineering for Finance  
> **Academic Year:** 2025–2026

## 📌 Overview

This project applies **Gaussian Mixture Models (GMM)** to assess personal loan default risk — a core challenge in portfolio credit management. By segmenting borrowers into latent risk clusters based on financial profiles (income, leverage, spending behavior), the system quantifies approval probability through likelihood-based classification.

A comprehensive benchmarking framework evaluates the GMM against six supervised learning models using Precision, Recall, F1-Score and AUC-ROC, enabling informed model selection aligned with risk appetite. The interactive dashboard supports real-time scoring of new applicants, delivering interpretable probability estimates and component-level attribution — essential for regulatory transparency and sound credit allocation decisions.

## ✨ Key Features

- **Data Exploration** — Interactive overview of client demographics, financials, and target distribution
- **Exploratory Data Analysis** — Correlation heatmaps, categorical breakdowns, and boxplot summaries
- **GMM Training** — Dual Gaussian Mixture Model (one per class) with likelihood-based classification
- **Model Benchmarking** — Side-by-side comparison with Logistic Regression, Random Forest, Gradient Boosting, SVM, Naive Bayes, and Decision Tree
- **Final Report** — Executive summary with rankings, strengths/limitations analysis, and recommendations
- **Real-Time Prediction** — Score new applicants instantly with GMM component-level attribution

## 📁 Project Structure

```
Projet ML (GMM)/
├── backend/                          # Flask REST API (Python)
│   ├── app.py                        # Server entry point & route definitions
│   ├── requirements.txt              # Python dependencies
│   ├── services/                     # Business logic layer
│   │   ├── data_service.py           # Data loading, exploration & preprocessing
│   │   ├── model_service.py          # GMM training, benchmarking & reporting
│   │   └── prediction_service.py     # Real-time credit eligibility scoring
│   └── utils/
│       └── smote.py                  # Manual SMOTE implementation for class balancing
│
├── frontend/                         # React SPA
│   ├── package.json                  # Node.js dependencies
│   ├── tailwind.config.js            # Tailwind CSS configuration
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── index.js                  # React entry point
│       ├── index.css                 # Global styles (Tailwind)
│       ├── App.js                    # Root component with tab navigation
│       ├── api/
│       │   └── api.js                # HTTP client (Axios)
│       └── components/
│           ├── Header.jsx            # Application header
│           ├── Sidebar.jsx           # Workflow sidebar (step-by-step)
│           ├── Welcome.jsx           # Landing page
│           ├── DataExploration.jsx   # Data exploration tab
│           ├── EDA.jsx               # Exploratory data analysis tab
│           ├── GMMResults.jsx        # GMM results tab
│           ├── ModelComparison.jsx   # Model comparison tab
│           ├── FinalReport.jsx       # Final report tab
│           └── Prediction.jsx        # Credit eligibility prediction tab
│
├── Dockerfile.backend                # Backend Docker image
├── Dockerfile.frontend               # Frontend Docker image (multi-stage + nginx)
├── docker-compose.yml                # One-command orchestration
├── nginx.conf                        # Reverse proxy config
├── .dockerignore                     # Docker build exclusions
├── Bank_Personal_Loan_Modelling.xlsx # Sample dataset
└── README.md
```

## 🚀 Getting Started

### 🐳 Option 1 — Docker (Recommended for Live Demo)

Run the entire app with **one command** — no Python/Node install needed:

```bash
docker compose up --build
```

Then open **http://localhost:3000** and you're ready to go.

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | http://localhost:3000 | React dashboard (served via nginx) |
| Backend API | http://localhost:5000/api/status | Flask REST API (direct access) |

To stop:
```bash
docker compose down
```

To rebuild after code changes:
```bash
docker compose up --build --force-recreate
```

---

### 🔧 Option 2 — Manual Setup (Development)

#### Prerequisites
- **Python** 3.9+
- **Node.js** 18+
- **npm** (included with Node.js)

#### Step 1 — Start the Backend (Flask API)

```bash
cd backend
pip install -r requirements.txt
python app.py
```
The server starts at http://localhost:5000

#### Step 2 — Start the Frontend (React App)

```bash
cd frontend
npm install
npm start
```
The app opens at http://localhost:3000

#### Step 3 — Use the Application

1. Open **http://localhost:3000** in your browser
2. Upload your Excel dataset (`.xlsx`) through the sidebar
3. Follow the guided workflow: **Preprocessing → GMM Training → Benchmarking → Report → Prediction**

## 🛠️ Tech Stack

### Backend
- **Flask** — Lightweight REST API
- **scikit-learn** — ML models (GMM, Random Forest, Gradient Boosting, SVM, etc.)
- **pandas / numpy** — Data manipulation and numerical computation
- **Flask-CORS** — Cross-Origin Resource Sharing

### Frontend
- **React 18** — Reactive user interface
- **Tailwind CSS** — Modern, responsive styling
- **Recharts** — Interactive charts and data visualization
- **Axios** — HTTP client
- **Lucide React** — Modern icon library
- **React Dropzone** — Drag & drop file upload
- **React Hot Toast** — Toast notifications

## 📊 Models Evaluated

| Model | Type |
|---|---|
| Gaussian Mixture Model (GMM) | Probabilistic / Generative |
| Logistic Regression | Linear / Discriminative |
| Random Forest | Ensemble / Bagging |
| Gradient Boosting | Ensemble / Boosting |
| Support Vector Machine | Kernel-based |
| Naive Bayes | Probabilistic |
| Decision Tree | Tree-based |

## 📈 Metrics

- **Accuracy** — Overall correctness
- **Precision** — Positive predictive value
- **Recall** — Sensitivity / True Positive Rate
- **F1-Score** — Harmonic mean of Precision and Recall
- **AUC-ROC** — Area Under the Receiver Operating Characteristic Curve
- **Confusion Matrix** — Detailed classification breakdown

## 📜 License

This project was developed as part of the Machine Learning in Finance curriculum at ENSIAS.
