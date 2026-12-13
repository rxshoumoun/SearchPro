import streamlit as st

# Page Configuration
PAGE_CONFIG = {
    "page_title": "SearchPro",
    "page_icon": "🤖",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# CSS Styles
CUSTOM_CSS = """
<style>
    :root {
        color-scheme: dark;
        --app-bg: #212121;
        --sidebar-bg: #171717;
        --surface: #2b2b2b;
        --surface-hover: #343434;
        --text-primary: #f4f4f4;
        --text-secondary: #a7a7a7;
        --border: #3a3a3a;
        --accent: #8ab4f8;
        --primary-color: #8ab4f8;
    }

    .stApp,
    [data-testid="stMain"] {
        background: var(--app-bg);
        color: var(--text-primary);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar-bg);
        border-right: 1px solid #292929;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 1rem 0.75rem;
    }

    .app-brand {
        padding: 0.2rem 0.3rem 1rem;
        color: var(--text-primary);
        font-size: 1.35rem;
        font-weight: 650;
        letter-spacing: -0.03em;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 900px;
        padding-top: 2.5rem;
        padding-bottom: 6rem;
    }

    h1, h2, h3, p, label {
        color: var(--text-primary);
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stMarkdownContainer"] small {
        color: var(--text-secondary);
    }

    .stButton button,
    .stDownloadButton button {
        width: 100%;
        border: 1px solid transparent;
        border-radius: 0.8rem;
        background: transparent;
        color: var(--text-primary);
        transition: background 120ms ease, border-color 120ms ease;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        background: var(--surface-hover);
        border-color: var(--border);
        color: #fff;
    }

    [data-testid="stChatInput"] {
        max-width: 790px;
        margin: 0 auto;
        border: 1px solid #414141;
        border-radius: 1.6rem;
        background: #2b2b2b;
        box-shadow: 0 8px 32px rgb(0 0 0 / 18%);
    }

    [data-testid="stChatInput"] textarea {
        color: var(--text-primary);
    }

    [data-testid="stForm"] {
        padding: 0;
        border: 0;
    }

    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        gap: 0;
        align-items: center;
    }

    [data-testid="stForm"] [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child {
        z-index: 1;
        flex: 0 0 4rem;
        margin-left: -4rem;
    }

    [data-testid="stForm"] [data-testid="stTextInput"] input {
        min-height: 3.2rem;
        padding-left: 1.2rem;
        padding-right: 4rem;
        border: 1px solid #414141;
        border-radius: 1.6rem;
        background: #2b2b2b;
        color: var(--text-primary);
        box-shadow: 0 8px 32px rgb(0 0 0 / 18%);
    }

    [data-testid="stFormSubmitButton"] button {
        width: 2.5rem;
        min-height: 2.5rem;
        margin: 0.35rem;
        border: 0;
        border-radius: 50%;
        background: #3a3a3a;
        color: #fff;
        font-size: 1.3rem;
    }

    [data-testid="stRadio"] input {
        accent-color: #9a9a9a;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid #303030;
        border-radius: 1.2rem;
        background: #252525;
        padding: 1rem 1.2rem;
    }

    .empty-state {
        min-height: 12vh;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        padding: 18vh 0 1rem;
        text-align: center;
    }

    .empty-state h1 {
        margin: 0;
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        font-weight: 500;
        letter-spacing: -0.04em;
    }

    .empty-state p {
        margin: 0.6rem 0 0;
        color: var(--text-secondary);
    }

    [data-testid="stMain"] .stButton button {
        min-height: 3rem;
        border: 1px solid var(--border);
        border-radius: 1rem;
        background: #252525;
        color: #ddd;
        text-align: left;
    }

    .report-meta {
        margin-bottom: 1rem;
        color: var(--text-secondary);
        font-size: 0.85rem;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 0.9rem;
        background: transparent;
    }

    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.2rem 1rem 5rem;
        }

        .empty-state {
            min-height: 8vh;
            padding-top: 12vh;
        }
    }
</style>
"""

def apply_custom_styling():
    """Apply custom styling to the Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def create_footer():
    """Create centered footer with attribution."""
    st.markdown("---")
    with st.container():
        col1, col2, col3 = st.columns(3)
        with col2:
            st.markdown(
                "<div style='text-align: center'>Made with ❤️ by Rxshomoun</div>", 
                unsafe_allow_html=True
            )