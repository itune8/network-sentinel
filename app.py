"""Network Sentinel — AI-Powered Intrusion Detection System."""

import streamlit as st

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


def main():
    st.title("Network Sentinel")
    st.write("AI-Powered Network Intrusion Detection System")


if __name__ == "__main__":
    main()
