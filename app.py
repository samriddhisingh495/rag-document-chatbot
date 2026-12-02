import os

import streamlit as st

from rag import VectorStore, generate_answer

st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄")
st.title("📄 RAG Document Chatbot")
st.caption("Ask questions about your PDF/TXT documents. Answers are generated only from the uploaded content.")

if "store" not in st.session_state:
    st.session_state.store = VectorStore()
    st.session_state.messages = []
    st.session_state.indexed = set()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("LLM API Key", type="password", value=os.getenv("LLM_API_KEY", ""))
    base_url = st.text_input("Base URL", value=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    model = st.text_input("Model", value=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"))
    top_k = st.slider("Top-K chunks", 1, 8, 4)

    st.header("📁 Documents")
    files = st.file_uploader("Upload PDF / TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Index documents") and files:
        new = {f.name: f.read() for f in files if f.name not in st.session_state.indexed}
        if not new:
            st.info("These files are already indexed.")
        else:
            with st.spinner("Chunking and embedding..."):
                try:
                    n = st.session_state.store.add_documents(new)
                    st.session_state.indexed.update(new.keys())
                    st.success(f"{n} chunks indexed successfully ✅")
                except Exception as e:
                    st.error(str(e))
    st.write(f"Indexed files: {len(st.session_state.indexed)}")

# ---------------- Chat ----------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(s)

if q := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        if not st.session_state.indexed:
            ans, srcs = "Please upload and index documents from the sidebar first.", []
            st.markdown(ans)
        elif not api_key:
            ans, srcs = "Please enter your LLM API key in the sidebar.", []
            st.markdown(ans)
        else:
            with st.spinner("Thinking..."):
                results = st.session_state.store.search(q, k=top_k)
                try:
                    ans = generate_answer(q, results, api_key, base_url, model)
                except Exception as e:
                    ans = f"LLM error: {e}"
            srcs = [
                f"**{c.source}** (page {c.page}, score {s:.2f})\n\n> {c.text[:300]}..."
                for c, s in results
            ]
            st.markdown(ans)
            with st.expander("Sources"):
                for s in srcs:
                    st.markdown(s)
    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": srcs})
