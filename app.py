"""
Default Streamlit entrypoint.

This forwards to the most up-to-date UI implementation so existing commands
(`streamlit run app.py`) open the improved interface.
"""

from app_improved import *  # noqa: F401,F403
