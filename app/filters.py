"""SmartBiz AI - Shared sidebar filters used by every page."""

from datetime import date

import streamlit as st

from src.services import analytics_service as svc


@st.cache_data(show_spinner=False)
def cached_options():
    return svc.get_filter_options()


def render_sidebar_filters():
    """Draw the filters and return them as a dictionary."""
    options = cached_options()
    first = date.fromisoformat(options["first_date"])
    last = date.fromisoformat(options["last_date"])

    st.sidebar.markdown("### Filters")
    picked = st.sidebar.date_input(
        "Date range", value=(first, last), min_value=first, max_value=last,
    )
    if isinstance(picked, tuple) and len(picked) == 2:
        start, end = picked
    else:
        start, end = first, last   # user has picked only one date so far

    categories = st.sidebar.multiselect("Category", options["categories"],
                                        placeholder="All categories")
    suppliers = st.sidebar.multiselect("Supplier", options["suppliers"],
                                       placeholder="All suppliers")
    st.sidebar.caption("Leave Category / Supplier empty to include everything.")

    return {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "categories": categories or None,
        "suppliers": suppliers or None,
    }