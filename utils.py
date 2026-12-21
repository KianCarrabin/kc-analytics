"""
Streamlit helpers shared by every page of the app.

Kept separate from data.py so that data.py stays free of Streamlit and can be
run on its own (e.g. by backtest.py).
"""

# Standard library
import base64

# Third-party
import streamlit as st

# This project
from data import get_club_logo_path, load_data


@st.cache_data
def load_cached_data():
    """Load the season data once and reuse it across reruns and pages."""
    return load_data()


def club_from_team(team):
    """Club code from a short team name, e.g. 'COMO-1' -> 'COMO'."""
    return team.split('-')[0].strip()


def logo_data_uri(club):
    """
    A club's logo as an inline data URI (data:image/png;base64,...).

    Inline images work inside st.markdown, st.iframe and Plotly without
    serving the files separately. Returns None if the club has no logo.
    """
    path = get_club_logo_path(club)
    if not path:
        return None
    with open(path, 'rb') as f:
        data = base64.b64encode(f.read()).decode('utf-8')
    return f'data:image/png;base64,{data}'
