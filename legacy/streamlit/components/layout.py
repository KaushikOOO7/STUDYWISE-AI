from html import escape

import streamlit as st

from src.config import ROOT

NAVIGATION = {
    "Workspace": {
        "overview": ("Overview", "space_dashboard"),
        "analytics": ("Student Analytics", "monitoring"),
        "prediction": ("Grade Prediction", "function"),
        "risk": ("Risk Intelligence", "health_and_safety"),
    },
    "Intelligence": {
        "clustering": ("Behaviour Clustering", "bubble_chart"),
        "explainability": ("Explainable AI", "schema"),
        "recommendations": ("Smart Recommendations", "tips_and_updates"),
    },
    "Operations": {
        "models": ("Model Laboratory", "experiment"),
        "dataset": ("Dataset Explorer", "database"),
        "settings": ("System Settings", "settings"),
    },
}
ROUTES = {route: page for group in NAVIGATION.values() for route, page in group.items()}


def is_light() -> bool:
    theme = getattr(st.context, "theme", None)
    return getattr(theme, "type", "") == "light"


def apply_styles() -> None:
    st.html(ROOT / "assets" / "dashboard.css")
    if is_light():
        st.html('<span class="sw-light-mode" hidden></span>')


def symbol(name):
    return f'<span aria-hidden="true" class="sw-symbol">{name}</span>'


def go_to(route):
    st.query_params["page"] = route


def sidebar(route, model_ready, dataset_ready):
    with st.sidebar:
        st.html(
            f'<div class="sw-brand"><div class="sw-mark">{symbol("auto_graph")}</div>'
            '<div><strong>STUDYWISE AI</strong><small>Educational intelligence</small></div></div>'
        )
        for label, pages in NAVIGATION.items():
            st.html(f'<div class="sw-nav-group">{label}</div>')
            for slug, (name, icon) in pages.items():
                st.button(
                    name, icon=f":material/{icon}:", key=f"nav_{slug}", width="stretch",
                    type="primary" if slug == route else "secondary", on_click=go_to, args=(slug,),
                )
        dataset_status = "Dataset connected" if dataset_ready else "Dataset unavailable"
        model_status = "Models online" if model_ready else "Models unavailable"
        st.html(
            '<div class="sw-connection">'
            f'{status_line(dataset_status, dataset_ready)}{status_line(model_status, model_ready)}</div>'
        )


def status_line(label, online):
    style = "sw-status" if online else "sw-status sw-attention"
    return f'<span class="{style}"><span class="sw-dot"></span>{escape(label)}</span>'


def topbar(route, bundle, dataset_error, model_error):
    crumb, search, notifications, profile = st.columns([2.65, 2.15, 1.05, .95], vertical_alignment="center")
    crumb.html(
        f'<div class="sw-breadcrumb">Workspace &nbsp;/&nbsp; <strong>{escape(ROUTES[route][0])}</strong></div>'
    )

    def select_route():
        selected = st.session_state["workspace_search"]
        if selected:
            go_to(selected)
        st.session_state["workspace_search"] = None

    search.selectbox(
        "Find a page", options=list(ROUTES), index=None, key="workspace_search",
        format_func=lambda page: ROUTES[page][0], placeholder="Find a page…",
        label_visibility="collapsed", on_change=select_route, width="stretch",
    )
    with notifications:
        with st.popover("Status", icon=":material/notifications:", width="stretch"):
            st.html(status_line("All systems ready" if bundle and not dataset_error else "Attention needed",
                                bool(bundle and not dataset_error)))
            if dataset_error:
                st.caption(dataset_error)
            if model_error:
                st.caption(model_error)
            if bundle:
                st.caption(f"Active model {bundle['meta']['version']} · {bundle['meta']['trained_at']}")
    profile.button("Settings", icon=":material/tune:", width="stretch", on_click=go_to, args=("settings",), key="top_settings")


def heading(title, description, source=None):
    if source:
        st.html(
            f'<div class="sw-hero"><div class="sw-hero-source">{escape(source)}</div>'
            f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
        )
    else:
        st.html(f'<div class="sw-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def section(title, description=None):
    description = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="sw-section"><h2>{escape(title)}</h2>{description}</div>')


def metrics(cards):
    content = "".join(
        f'<article class="sw-kpi"><span class="sw-kpi-icon">{symbol(icon)}</span>'
        f'<strong class="sw-kpi-value">{escape(str(value))}</strong>'
        f'<span class="sw-kpi-name">{escape(label)}</span><span class="sw-kpi-detail">{escape(detail)}</span>'
        '</article>'
        for icon, label, value, detail in cards
    )
    st.html(f'<div class="sw-kpis" style="--sw-count: {len(cards)}">{content}</div>')


def insight(title, body):
    st.html(f'<div class="sw-insight"><strong>{escape(title)}</strong>{escape(body)}</div>')


def download(label, data, name, mime="text/csv"):
    st.download_button(label, data, name, mime, on_click="ignore", icon=":material/download:", key=f"download_{name}")
