import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_SHARED_SECRET", "")

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄", layout="wide")

AVATARS = {"user": "🧑", "assistant": "📄"}


def _headers() -> dict:
    return {"X-API-Key": API_KEY}


def _init_state() -> None:
    st.session_state.setdefault("session_id", None)
    st.session_state.setdefault("messages", [])  # list of {role, content, citations, sources}


def ingest_file(uploaded_file) -> dict:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
    resp = requests.post(f"{BACKEND_URL}/api/v1/ingest", files=files, headers=_headers(), timeout=120)
    resp.raise_for_status()
    return resp.json()


def fetch_documents() -> list[dict]:
    resp = requests.get(f"{BACKEND_URL}/api/v1/documents", headers=_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()


def ask_backend(question: str) -> dict:
    payload = {"question": question, "session_id": st.session_state["session_id"]}
    resp = requests.post(f"{BACKEND_URL}/api/v1/ask", json=payload, headers=_headers(), timeout=60)
    resp.raise_for_status()
    return resp.json()


_init_state()

st.title("📄 Document Q&A Assistant")
st.caption("Ask questions grounded strictly in your uploaded documents — every answer is cited.")

with st.sidebar:
    st.header("Documents")

    uploaded_file = st.file_uploader(
        "Upload a PDF, TXT, or MD file", type=["pdf", "txt", "md"], accept_multiple_files=False
    )
    if uploaded_file is not None:
        if st.button("Ingest document", use_container_width=True):
            with st.spinner(f"Ingesting {uploaded_file.name}..."):
                try:
                    result = ingest_file(uploaded_file)
                    if result["already_existed"]:
                        st.info(f"'{result['source_filename']}' was already indexed — no changes made.")
                    else:
                        st.success(
                            f"Indexed '{result['source_filename']}' "
                            f"({result['chunks_added']} chunks added)."
                        )
                except requests.exceptions.HTTPError as e:
                    detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
                    st.error(f"Ingestion failed: {detail}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not reach backend: {e}")

    st.divider()
    st.subheader("Indexed documents")
    try:
        docs = fetch_documents()
        if not docs:
            st.caption("No documents indexed yet.")
        else:
            for d in docs:
                st.markdown(f"**{d['source_filename']}**  \n{d['chunk_count']} chunks · {d['page_count']} pages")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach backend: {e}")

    st.divider()
    if st.button("Start new conversation", use_container_width=True):
        st.session_state["session_id"] = None
        st.session_state["messages"] = []
        st.rerun()

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar=AVATARS.get(msg["role"])):
        st.write(msg["content"])
        if msg.get("citations"):
            citation_line = " · ".join(
                f"{c['source_filename']} (p. {c['page_number']})" for c in msg["citations"]
            )
            st.caption(f"Sources: {citation_line}")
        if msg.get("sources"):
            with st.expander("View source excerpts"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source_filename']} — page {s['page_number']}**")
                    st.text(s["snippet"])
                    st.divider()

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.write(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking..."):
            try:
                result = ask_backend(question)
                st.session_state["session_id"] = result["session_id"]
                st.write(result["answer"])
                if result["citations"]:
                    citation_line = " · ".join(
                        f"{c['source_filename']} (p. {c['page_number']})" for c in result["citations"]
                    )
                    st.caption(f"Sources: {citation_line}")
                if result["sources"]:
                    with st.expander("View source excerpts"):
                        for s in result["sources"]:
                            st.markdown(f"**{s['source_filename']} — page {s['page_number']}**")
                            st.text(s["snippet"])
                            st.divider()
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "citations": result["citations"],
                        "sources": result["sources"],
                    }
                )
            except requests.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 429:
                    msg = "Rate limit exceeded — please wait a moment before asking another question."
                else:
                    detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
                    msg = f"Request failed: {detail}"
                st.error(msg)
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach backend: {e}")
