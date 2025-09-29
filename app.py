"""Network Sentinel — AI-Powered Intrusion Detection System."""

import streamlit as st

st.set_page_config(
    page_title="Network Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    st.title("Network Sentinel")
    st.write("AI-Powered Network Intrusion Detection System")


if __name__ == "__main__":
    main()
