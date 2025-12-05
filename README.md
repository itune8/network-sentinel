# Network Sentinel

AI-powered Network Intrusion Detection System that uses machine learning to classify network traffic and detect cyber attacks in real-time.

## Features

- **Real-time Detection** — Classify network connections as Normal, DoS, Probe, R2L, or U2R attacks
- **Ensemble ML Model** — Random Forest + Gradient Boosting with automatic model selection
- **Interactive Dashboard** — Streamlit-based UI with live traffic visualization
- **Batch Analysis** — Upload CSV files for bulk traffic analysis

## Attack Categories

| Type | Description |
|------|-------------|
| **DoS** | Denial of Service — floods target to exhaust resources |
| **Probe** | Reconnaissance — scans network for vulnerabilities |
| **R2L** | Remote to Local — unauthorized remote access attempts |
| **U2R** | User to Root — privilege escalation attacks |

## Tech Stack

- Python, scikit-learn, Streamlit, Plotly, Pandas, NumPy

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
network-sentinel/
├── app.py                 # Streamlit web application
├── model/
│   ├── train.py           # Model training pipeline
│   └── detector.py        # Inference engine
├── data/
│   └── preprocess.py      # Data generation & preprocessing
├── utils/
│   └── visualize.py       # Plotly visualization helpers
└── requirements.txt
```
