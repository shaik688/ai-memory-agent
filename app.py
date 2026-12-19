import streamlit as st
from agent import ask_agent, list_memories, clear_memories

st.set_page_config(page_title="Local Memory Agent", page_icon="🧠", layout="wide")
st.title("🧠 Persistent Memory AI Agent (Offline LLM)")
st.caption("Community experiment · Local Ollama LLM + SQLite vector memory · No financial advice")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Controls")
    save_mem = st.checkbox("Store inputs in memory", value=True)
    if st.button("Clear Memory DB"):
        clear_memories()
        st.session_state.messages = []
        st.success("Memory cleared.")
    st.divider()
    st.subheader("Stored Memories")
    mems = list_memories(50)
    st.write(f"Total recent memories: **{len(mems)}**")
    for mid, text, created in mems:
        st.markdown(f"- `#{mid}` {text[:90]}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Talk to the memory agent...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving memories & generating..."):
            reply = ask_agent(prompt, save_as_memory=save_mem)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
