import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="University Regulations Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 University Regulations Assistant")
st.caption("Ask questions about your university syllabus, exam rules, and placement policies.")

# Sidebar: Show indexed documents and Clear Chat button
with st.sidebar:
    st.header("📚 Indexed Documents")
    try:
        res = requests.get(f"{BACKEND_URL}/documents", timeout=5)
        if res.status_code == 200:
            docs = res.json().get("documents", [])
            if docs:
                for d in docs:
                    st.markdown(f"- `{d}`")
            else:
                st.info("No documents found.")
        else:
            st.warning("Could not load documents.")
    except Exception:
        st.error("Backend server is not reachable.")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources Used"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** (Page {s['page']})")
                    st.caption(s["text"][:300] + "...")

# Chat input
if prompt := st.chat_input("e.g., What are the TPC placement policies?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": prompt, "top_k": 4},
                    timeout=30
                )
                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])

                    st.markdown(answer)
                    if sources:
                        with st.expander("📄 Sources Used"):
                            for s in sources:
                                st.markdown(f"**{s['source']}** (Page {s['page']})")
                                st.caption(s["text"][:300] + "...")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                else:
                    error_detail = response.json().get("detail", "Something went wrong.")
                    st.error(f"Error {response.status_code}: {error_detail}")
            except Exception as e:
                st.error(f"Could not connect to backend: {e}")