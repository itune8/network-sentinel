"""Network Sentinel — AI-Powered Intrusion Detection System."""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.detector import IntrusionDetector

st.set_page_config(
    page_title="Network Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ATTACK_INFO = {
    "Normal": {
        "description": "Legitimate network traffic. No threat detected.",
        "icon": "✅",
    },
    "DoS": {
        "description": "Denial of Service — floods the target to exhaust resources and disrupt availability.",
        "icon": "🔴",
    },
    "Probe": {
        "description": "Reconnaissance — scans the network to gather information about hosts and services.",
        "icon": "🟡",
    },
    "R2L": {
        "description": "Remote to Local — unauthorized access from a remote machine to exploit user-level privileges.",
        "icon": "🟠",
    },
    "U2R": {
        "description": "User to Root — privilege escalation from a normal user account to root/admin access.",
        "icon": "⛔",
    },
}


@st.cache_resource
def load_detector():
    """Load or train the intrusion detection model."""
    from model.train import train_model
    artifacts_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "model", "artifacts.pkl"
    )
    if not os.path.exists(artifacts_path):
        with st.spinner("Training model on first launch (one-time)..."):
            train_model()
    return IntrusionDetector(artifacts_path)


def main():
    st.title("Network Sentinel")
    st.write("AI-Powered Network Intrusion Detection System")
    detector = load_detector()
    st.success(f"Model loaded: {detector.model_name} ({detector.accuracy:.1%} accuracy)")


if __name__ == "__main__":
    main()
