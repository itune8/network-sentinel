"""Network Sentinel — AI-Powered Intrusion Detection System."""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.detector import IntrusionDetector
from utils.visualize import (
    plot_threat_distribution,
    plot_confidence_histogram,
    plot_feature_importance,
    plot_traffic_timeline,
    plot_attack_radar,
)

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


def render_header():
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0;'>
        <h1 style='color: #2c3e50; margin-bottom: 0;'>Network Sentinel</h1>
        <p style='color: #7f8c8d; font-size: 1.2rem;'>
            AI-Powered Network Intrusion Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(detector):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model", detector.model_name)
    col2.metric("Accuracy", f"{detector.accuracy:.1%}")
    col3.metric("Attack Types", "4 Categories")
    col4.metric("Features", f"{len(detector.feature_cols)}")


def main():
    render_header()
    detector = load_detector()
    render_metrics(detector)

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "🔍 Single Analysis",
        "📊 Batch Analysis",
        "📡 Dashboard",
    ])

    with tab1:
        st.subheader("Single Connection Analysis")
        st.markdown("Configure network connection parameters to analyze for threats.")

        col1, col2, col3 = st.columns(3)

        with col1:
            protocol = st.selectbox("Protocol", ["tcp", "udp", "icmp"])
            service = st.selectbox(
                "Service",
                ["http", "smtp", "ftp", "ssh", "dns", "telnet",
                 "pop3", "https", "ftp_data", "imap4", "other"],
            )
            flag = st.selectbox(
                "Connection Flag",
                ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH"],
            )

        with col2:
            duration = st.number_input("Duration (seconds)", 0, 60000, 0)
            src_bytes = st.number_input("Source Bytes", 0, 1000000, 200)
            dst_bytes = st.number_input("Destination Bytes", 0, 1000000, 500)

        with col3:
            count = st.slider("Connection Count", 0, 511, 10)
            srv_count = st.slider("Service Count", 0, 511, 10)
            serror_rate = st.slider("SYN Error Rate", 0.0, 1.0, 0.0)

        with st.expander("Advanced Features"):
            adv1, adv2, adv3 = st.columns(3)
            with adv1:
                num_failed_logins = st.number_input("Failed Logins", 0, 10, 0)
                hot = st.number_input("Hot Indicators", 0, 30, 0)
                logged_in = st.selectbox("Logged In", [0, 1])
            with adv2:
                rerror_rate = st.slider("REJ Error Rate", 0.0, 1.0, 0.0)
                same_srv_rate = st.slider("Same Service Rate", 0.0, 1.0, 1.0)
                diff_srv_rate = st.slider("Different Service Rate", 0.0, 1.0, 0.0)
            with adv3:
                dst_host_count = st.slider("Dest Host Count", 0, 255, 100)
                dst_host_srv_count = st.slider("Dest Host Srv Count", 0, 255, 100)
                dst_host_serror_rate = st.slider("Dest Host SYN Error Rate", 0.0, 1.0, 0.0)

        if st.button("Analyze Connection", type="primary", use_container_width=True):
            features = {
                "duration": duration,
                "protocol_type": protocol,
                "service": service,
                "flag": flag,
                "src_bytes": src_bytes,
                "dst_bytes": dst_bytes,
                "land": 0,
                "wrong_fragment": 0,
                "urgent": 0,
                "hot": hot,
                "num_failed_logins": num_failed_logins,
                "logged_in": logged_in,
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": 0,
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": 0,
                "count": count,
                "srv_count": srv_count,
                "serror_rate": serror_rate,
                "srv_serror_rate": serror_rate,
                "rerror_rate": rerror_rate,
                "srv_rerror_rate": rerror_rate,
                "same_srv_rate": same_srv_rate,
                "diff_srv_rate": diff_srv_rate,
                "srv_diff_host_rate": 0.0,
                "dst_host_count": dst_host_count,
                "dst_host_srv_count": dst_host_srv_count,
                "dst_host_same_srv_rate": same_srv_rate,
                "dst_host_diff_srv_rate": diff_srv_rate,
                "dst_host_same_src_port_rate": 0.5,
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": dst_host_serror_rate,
                "dst_host_srv_serror_rate": dst_host_serror_rate,
                "dst_host_rerror_rate": rerror_rate,
                "dst_host_srv_rerror_rate": rerror_rate,
            }

            label, confidence, proba = detector.predict(features)
            threat_level, threat_color = detector.get_threat_level(label, confidence)
            info = ATTACK_INFO.get(label, {})

            st.divider()
            r1, r2 = st.columns([1, 1])

            with r1:
                st.markdown(f"""
                ### {info.get('icon', '❓')} Detection Result

                | Field | Value |
                |-------|-------|
                | **Classification** | {label} |
                | **Confidence** | {confidence:.1%} |
                | **Threat Level** | :{threat_color}[{threat_level}] |

                > {info.get('description', 'Unknown attack type.')}
                """)

            with r2:
                if proba:
                    st.plotly_chart(plot_attack_radar(proba), use_container_width=True)

    with tab2:
        st.subheader("Batch Traffic Analysis")
        st.markdown("Upload a CSV file with network traffic records for bulk analysis.")

        uploaded = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.write(f"Loaded **{len(df)}** records with **{len(df.columns)}** features.")

            with st.spinner("Analyzing traffic..."):
                results = detector.predict_batch(df)
                combined = pd.concat([df, results], axis=1)

            tab_r1, tab_r2, tab_r3 = st.tabs([
                "Results Table", "Threat Distribution", "Confidence Analysis",
            ])

            with tab_r1:
                threat_filter = st.multiselect(
                    "Filter by attack type",
                    options=results["prediction"].unique(),
                    default=results["prediction"].unique(),
                )
                filtered = combined[combined["prediction"].isin(threat_filter)]
                st.dataframe(filtered, use_container_width=True, height=400)

                csv = filtered.to_csv(index=False)
                st.download_button(
                    "Download Results CSV",
                    csv,
                    "sentinel_results.csv",
                    "text/csv",
                )

            with tab_r2:
                st.plotly_chart(
                    plot_threat_distribution(results), use_container_width=True,
                )

            with tab_r3:
                st.plotly_chart(
                    plot_confidence_histogram(results), use_container_width=True,
                )
        else:
            st.info("Upload a CSV file to begin batch analysis.")
            with st.expander("Generate sample CSV for testing"):
                if st.button("Generate Sample Data"):
                    from data.preprocess import generate_synthetic_dataset
                    sample = generate_synthetic_dataset(n_samples=200)
                    sample = sample.drop(columns=["label"])
                    csv = sample.to_csv(index=False)
                    st.download_button(
                        "Download Sample CSV",
                        csv,
                        "sample_traffic.csv",
                        "text/csv",
                    )

    with tab3:
        st.subheader("Live Monitoring Dashboard")

        st.plotly_chart(plot_traffic_timeline(), use_container_width=True)

        st.markdown("### Feature Importance")
        top_feats = detector.get_top_features(15)
        if top_feats:
            st.plotly_chart(
                plot_feature_importance(top_feats), use_container_width=True,
            )

        st.markdown("### Attack Type Reference")
        cols = st.columns(len(ATTACK_INFO))
        for col, (atype, info) in zip(cols, ATTACK_INFO.items()):
            with col:
                st.markdown(f"**{info['icon']} {atype}**")
                st.caption(info["description"])


    st.divider()
    st.caption("Network Sentinel v1.0 | Built with Streamlit & scikit-learn")


if __name__ == "__main__":
    main()

