"""University Regulations Assistant: Streamlit frontend for the RAG backend.

Run:       streamlit run frontend/app.py
Configure: BACKEND_URL (default http://127.0.0.1:8000)
Requires:  streamlit>=1.63, requests
"""

import html
import os
import time
from datetime import datetime

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

ASK_TIMEOUT = 60      # Seconds. Long enough for a free-tier cold start.
STATUS_TIMEOUT = 8  
UPLOAD_TIMEOUT = 90  # Shorter, so a sleeping backend doesn't freeze page load.
DEFAULT_TOP_K = 4
PREVIEW_CHARS = 280   # Length of the chunk preview on a source card.

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/school:"

SUGGESTIONS = (
    "What are the TPC placement policies?",
    "What is the eligibility criteria for campus placements?",
    "What is the internal and external marks distribution?",
    "Summarize the key rules for placement drives",
)

# Translucent greys and inherited text colour keep this readable in both themes.
CUSTOM_CSS = """
<style>
:root {
    --ura-line: rgba(128, 128, 128, 0.25);
    --ura-wash: rgba(128, 128, 128, 0.07);
    --ura-accent: #5b7fb4;
    --ura-serif: "Source Serif", "Source Serif 4", Georgia, serif;
}
[data-testid="stMainBlockContainer"] { padding-top: 4rem; }

/* Sidebar */
.ura-brand { font-family: var(--ura-serif); font-size: 1.35rem; font-weight: 600; line-height: 1.25; }
.ura-tagline { font-size: 0.87rem; line-height: 1.5; opacity: 0.7; margin-top: 0.35rem; }
.ura-section {
    border-top: 1px solid var(--ura-line);
    padding-top: 0.9rem; margin-top: 0.4rem;
    font-size: 0.85rem; font-weight: 600;
}
.ura-status {
    display: inline-block; white-space: nowrap;
    padding: 0.25rem 0.7rem; font-size: 0.82rem;
    border: 1px solid var(--ura-line); border-radius: 999px; background: var(--ura-wash);
}
.ura-doc {
    display: flex; gap: 0.5rem; margin-bottom: 0.4rem;
    padding: 0.5rem 0.7rem; font-size: 0.83rem; line-height: 1.45; overflow-wrap: anywhere;
    border: 1px solid var(--ura-line); border-radius: 8px; background: var(--ura-wash);
}

/* Welcome screen */
.ura-welcome { text-align: center; margin: 9vh 0 1.5rem; }
.ura-title {
    font-family: var(--ura-serif); font-weight: 600; line-height: 1.2;
    font-size: clamp(1.6rem, 4vw, 2.2rem);
}
.ura-subtitle { opacity: 0.7; margin-top: 0.6rem; }
[class*="st-key-suggestion_"] button {
    min-height: 4.75rem; padding: 0.8rem 1rem; justify-content: flex-start;
    border: 1px solid var(--ura-line); border-radius: 12px; background: var(--ura-wash);
}
[class*="st-key-suggestion_"] button div { justify-content: flex-start; text-align: left; }
[class*="st-key-suggestion_"] button:hover { border-color: var(--ura-accent); color: inherit; }

/* Answer footer and source cards */
.ura-meta { font-size: 0.78rem; opacity: 0.65; margin-bottom: 0.25rem; }
.ura-source {
    margin-bottom: 0.6rem; padding: 0.7rem 0.85rem;
    border: 1px solid var(--ura-line); border-left: 3px solid var(--ura-accent);
    border-radius: 8px; background: var(--ura-wash);
}
.ura-source-head { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; }
.ura-source-name { margin-right: auto; font-size: 0.86rem; font-weight: 600; overflow-wrap: anywhere; }
.ura-chip {
    white-space: nowrap; padding: 0.05rem 0.55rem; font-size: 0.73rem;
    border: 1px solid var(--ura-line); border-radius: 999px;
}
.ura-source-text { margin-top: 0.4rem; font-size: 0.83rem; line-height: 1.55; opacity: 0.75; }
</style>
"""


# ---------------------------------------------------------------------------
# Backend client
# ---------------------------------------------------------------------------

class BackendError(Exception):
    """A failed request, described in words that can be shown to the user."""

    def __init__(self, title: str, detail: str, level: str = "error", offline: bool = False):
        super().__init__(detail)
        self.title = title
        self.detail = detail
        self.level = level        # "warning" (worth retrying) or "error"
        self.offline = offline    # True when the server could not be reached


def call_backend(method: str, path: str, timeout: float, **kwargs) -> dict:
    """Send one request and return the JSON object, or raise BackendError."""
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=timeout, **kwargs)
    except requests.Timeout:  # Must precede ConnectionError: ConnectTimeout is both.
        raise BackendError(
            "The server took too long to respond",
            "It may still be waking up. Wait a moment, then try again.",
            level="warning",
        ) from None
    except requests.ConnectionError:
        raise BackendError(
            "Can't reach the server",
            "Check your connection and that the backend is running, then try again.",
            offline=True,
        ) from None
    except requests.RequestException as exc:
        raise BackendError(
            "The request could not be sent",
            f"Check the BACKEND_URL setting ({type(exc).__name__}).",
            offline=True,
        ) from None

    if response.status_code == 429:
        wait = response.headers.get("Retry-After", "")
        when = f"in about {wait} seconds" if wait.isdigit() else "in a minute or so"
        raise BackendError(
            "You've reached the request limit",
            f"The assistant is receiving too many requests. Please try again {when}.",
            level="warning",
        )
    if response.status_code in (502, 503, 504):
        raise BackendError(
            "The server isn't ready yet",
            "It may be starting up. Please try again in a few seconds.",
            level="warning",
        )
    if not response.ok:
        raise BackendError(f"The server returned error {response.status_code}", error_detail(response))

    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise BackendError("Unreadable response", "The server did not send a valid JSON object.")
    return data


def error_detail(response: requests.Response) -> str:
    """Use FastAPI's `detail` message when it is plain text."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else "Please try again shortly."


def fetch_status() -> tuple[bool, list[str] | None]:
    """Return (api_online, documents). documents is None if it could not be loaded."""
    try:
        online = call_backend("GET", "/health", STATUS_TIMEOUT).get("status") == "ok"
    except BackendError:
        return False, None
    try:
        documents = call_backend("GET", "/documents", STATUS_TIMEOUT).get("documents")
    except BackendError:
        return online, None
    return online, [str(d) for d in documents] if isinstance(documents, list) else None

def upload_pdf_to_backend(uploaded_file) -> dict:
    """Upload a PDF to the backend for live indexing."""
    return call_backend(
        "POST",
        "/upload",
        UPLOAD_TIMEOUT,
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
    )


def ask_backend(question: str, top_k: int) -> dict:
    """Ask one question and return the assistant's chat message (answer or error).

    This must not draw anything: see answer_pending_question().
    """
    started = time.perf_counter()
    try:
        data = call_backend(
            "POST", "/ask", ASK_TIMEOUT, json={"question": question, "top_k": top_k}
        )
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise BackendError(
                "No answer came back", "Try rephrasing your question.", level="warning"
            )
    except BackendError as err:
        if err.offline:
            st.session_state.api_online = False
        return {
            "role": "assistant",
            "error": {"title": err.title, "detail": err.detail, "level": err.level},
        }

    # A successful answer proves the API is up. Reload the sidebar if it had failed.
    st.session_state.api_online = True if st.session_state.documents is not None else None
    sources = data.get("sources")
    return {
        "role": "assistant",
        "content": answer,
        "sources": [s for s in sources if isinstance(s, dict)] if isinstance(sources, list) else [],
        "latency": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def match_label(score) -> str | None:
    """Turn a 0-1 similarity score into '87% match'."""
    if not isinstance(score, (int, float)):
        return None
    return f"{max(0.0, min(float(score), 1.0)):.0%} match"


def truncate(text: str, limit: int = PREVIEW_CHARS) -> str:
    """Collapse whitespace and cut at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.-") + "…"


def escape_dollars(text: str) -> str:
    """Stop Streamlit from reading amounts such as $50 as LaTeX."""
    return text.replace("$", "\\$")


def html_block(markup: str) -> None:
    """Render trusted markup. Escape every dynamic value before passing it in."""
    st.markdown(markup, unsafe_allow_html=True)


def source_card(source: dict) -> str:
    """Build one source card. Kept on one line so Markdown treats it as pure HTML."""
    name = html.escape(" ".join(str(source.get("source") or "Unknown document").split()))
    chips = ""
    if source.get("page") is not None:
        chips += f'<span class="ura-chip">Page {html.escape(str(source["page"]))}</span>'
    if match := match_label(source.get("score")):
        chips += f'<span class="ura-chip">{match}</span>'
    preview = html.escape(truncate(str(source.get("text") or "")))
    return (
        '<div class="ura-source"><div class="ura-source-head">'
        f'<span class="ura-source-name">📄 {name}</span>{chips}</div>'
        f'<div class="ura-source-text">{preview}</div></div>'
    )


def build_chat_markdown(messages: list[dict]) -> str:
    """Export the conversation, including the full text of every source."""
    exported = datetime.now().astimezone().strftime("%d %b %Y, %H:%M %Z")
    lines = ["# University Regulations Assistant: chat export", "", f"Exported {exported}", ""]

    for message in messages:
        if message["role"] == "user":
            lines += ["---", "", "## Question", "", message["content"], ""]
        elif "error" in message:
            lines += [f"_No answer: {message['error']['title']}._", ""]
        else:
            lines += ["## Answer", "", message["content"], ""]
            lines += [f"_Answered in {message['latency']:.1f}s_", ""]
            if message["sources"]:
                lines += ["### Sources", ""]
            for number, source in enumerate(message["sources"], start=1):
                details = [f"**{number}. {source.get('source') or 'Unknown document'}**"]
                if source.get("page") is not None:
                    details.append(f"page {source['page']}")
                if match := match_label(source.get("score")):
                    details.append(match)
                quote = str(source.get("text") or "").strip().splitlines()
                lines += [", ".join(details), ""] + [f"> {line}" for line in quote] + [""]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Session state and callbacks
# ---------------------------------------------------------------------------

def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)     # Question awaiting an answer.
    st.session_state.setdefault("api_online", None)  # None means "check now".
    st.session_state.setdefault("documents", None)


def queue_question(question: str) -> None:
    """Add a question to the chat. It is answered during the run that follows."""
    question = question.strip()
    if question and st.session_state.pending is None:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.pending = question


def submit_chat_input() -> None:
    queue_question(st.session_state.chat_box or "")


def retry_last_question() -> None:
    messages = st.session_state.messages
    if len(messages) >= 2 and "error" in messages[-1]:
        messages.pop()
        st.session_state.pending = messages[-1]["content"]


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.pending = None


def request_status_check() -> None:
    st.session_state.api_online = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    html_block(f'<div class="ura-section">{title}</div>')


def render_sidebar() -> None:
    with st.sidebar:
        html_block(
            '<div class="ura-brand">University Regulations Assistant</div>'
            '<div class="ura-tagline">Answers from university documents, '
            "with page references.</div>"
        )

        if st.session_state.api_online is None:
            with st.spinner("Connecting..."):
                st.session_state.api_online, st.session_state.documents = fetch_status()

        render_status()
        render_documents()
        render_upload()

        section("Retrieval settings")
        st.slider("Sources to retrieve (top_k)", 2, 8, DEFAULT_TOP_K, key="top_k")

        render_chat_actions()


def render_status() -> None:
    online = st.session_state.api_online
    section("System status")
    badge, button = st.columns([3, 2], vertical_alignment="center")
    with badge:
        label = "🟢 API Online" if online else "🔴 API Offline"
        html_block(f'<span class="ura-status">{label}</span>')
    with button:
        st.button("Refresh", key="refresh", on_click=request_status_check, width="stretch")
    if not online:
        st.caption("A free-tier server can take a minute to wake up. Refresh to check again.")


def render_documents() -> None:
    documents = st.session_state.documents
    section("Indexed documents")
    if documents is None:
        st.caption("The document list couldn't be loaded.")
    elif not documents:
        st.caption("No documents are indexed yet.")
    else:
        html_block("".join(
            f'<div class="ura-doc"><span>📄</span><span>{html.escape(name)}</span></div>'
            for name in documents
        ))

def render_upload() -> None:
    section("Upload document")
    uploaded = st.file_uploader(
        "Add a university PDF",
        type=["pdf"],
        key="pdf_uploader",
        label_visibility="collapsed",
        disabled=not st.session_state.api_online,
    )
    if uploaded is not None:
        if st.button("Index PDF", key="index_pdf_btn", width="stretch"):
            with st.spinner(f"Indexing {uploaded.name}..."):
                try:
                    res = upload_pdf_to_backend(uploaded)
                except BackendError as err:
                    st.error(f"**{err.title}.** {err.detail}")
                    return
            st.session_state.api_online = None  # Refresh document list on rerun.
            st.toast(f"Indexed {res['filename']} ({res['chunks_added']} chunks)", icon="✅")
            st.rerun()


def render_chat_actions() -> None:
    messages = st.session_state.messages
    section("Chat actions")
    st.download_button(
        "Download Chat (.md)",
        data=build_chat_markdown(messages),
        file_name=f"regulations-chat-{datetime.now():%Y%m%d-%H%M}.md",
        mime="text/markdown",
        icon=":material/download:",
        disabled=not messages,
        on_click="ignore",  # Downloading shouldn't rerun the app.
        width="stretch",
    )
    st.button(
        "Clear Chat",
        on_click=clear_chat,
        icon=":material/delete:",
        disabled=not messages,
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

def render_welcome() -> None:
    html_block(
        '<div class="ura-welcome">'
        '<div class="ura-title" role="heading" aria-level="1">What would you like to know?</div>'
        '<div class="ura-subtitle">Ask about placements, eligibility, marks and other '
        "university rules.</div></div>"
    )
    for row in (SUGGESTIONS[:2], SUGGESTIONS[2:]):
        for column, question in zip(st.columns(2), row):
            column.button(
                question,
                key=f"suggestion_{SUGGESTIONS.index(question)}",
                on_click=queue_question,
                args=(question,),
                width="stretch",
                wrap=True,
            )


def render_answer(message: dict) -> None:
    st.markdown(escape_dollars(message["content"]))

    sources = message["sources"]
    noun = "source" if len(sources) == 1 else "sources"
    html_block(
        f'<div class="ura-meta">⚡ Answered in {message["latency"]:.1f}s • '
        f"{len(sources)} {noun} checked</div>"
    )
    if sources:
        with st.expander(f"📄 View Sources ({len(sources)})"):
            html_block("".join(source_card(s) for s in sources))


def render_error(error: dict, can_retry: bool) -> None:
    banner = st.warning if error["level"] == "warning" else st.error
    banner(f"**{error['title']}.** {error['detail']}")
    if can_retry:
        st.button("Try again", key="retry", on_click=retry_last_question)


def render_history() -> None:
    messages = st.session_state.messages
    for index, message in enumerate(messages):
        is_user = message["role"] == "user"
        avatar = USER_AVATAR if is_user else ASSISTANT_AVATAR
        with st.chat_message(message["role"], avatar=avatar):
            if is_user:
                st.markdown(escape_dollars(message["content"]))
            elif "error" in message:
                render_error(message["error"], can_retry=index == len(messages) - 1)
            else:
                render_answer(message)


def answer_pending_question() -> None:
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Searching university documents..."):
            reply = ask_backend(st.session_state.pending, st.session_state.top_k)
            # Save before the next st.* call. If the user touched a widget while
            # waiting, Streamlit stops this run at that call, and the reply (and
            # the request quota it used) would otherwise be lost.
            st.session_state.messages.append(reply)
            st.session_state.pending = None
    st.rerun()  # Redraw so the sidebar export and chat input are up to date.


def main() -> None:
    st.set_page_config(
        page_title="University Regulations Assistant", page_icon="🎓", layout="centered"
    )
    html_block(CUSTOM_CSS)
    init_state()
    render_sidebar()

    st.chat_input(
        "Ask about university regulations",
        key="chat_box",
        on_submit=submit_chat_input,
        disabled=st.session_state.pending is not None,
    )

    # A placeholder, so the welcome screen disappears as soon as a chat starts.
    welcome = st.empty()
    if not st.session_state.messages:
        with welcome.container():
            render_welcome()
        return

    render_history()
    if st.session_state.pending:
        answer_pending_question()


if __name__ == "__main__":
    main()