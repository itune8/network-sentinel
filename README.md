# Network Sentinel

AI-powered Network Intrusion Detection System that uses machine learning to classify network traffic and detect cyber attacks in real-time.

## Features

- **Real-time Detection** — Classify network connections as Normal, DoS, Probe, R2L, or U2R attacks
- **Ensemble ML Model** — Random Forest + Gradient Boosting with automatic model selection
- **Interactive Dashboard** — Streamlit-based UI with live traffic visualization
- **Batch Analysis** — Upload CSV files for bulk traffic analysis
- **Threat Visualization** — Radar charts, confidence histograms, and feature importance plots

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
# Install dependencies
pip install -r requirements.txt

# Run the app (model trains automatically on first launch)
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

## How It Works

1. **Data Generation** — Generates synthetic network traffic based on NSL-KDD feature distributions across 5 attack categories
2. **Feature Engineering** — Encodes categorical features (protocol, service, flag) and scales numeric features
3. **Model Training** — Trains both Random Forest and Gradient Boosting classifiers, selects the best performer
4. **Detection** — Classifies new connections with confidence scores and threat level assessment

## Deployment

Deploy instantly on [Streamlit Cloud](https://streamlit.io/cloud):

1. Push to GitHub
2. Connect your repo on Streamlit Cloud
3. Set `app.py` as the main file
4. Deploy

## License

MIT

