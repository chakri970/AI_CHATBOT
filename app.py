import os
import sys
import time
import streamlit as st
from datetime import datetime
from models.llm import get_preferred_model
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from utils.rag import RAGStore
from utils.web_search import web_search, fetch_page_text
from config.config import settings

# Load environment variables
load_dotenv()

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../..')))


# ------------------ Helper ------------------
def fake_stream_response(chat_model, messages, placeholder, delay=0.02):
    """Simulate streaming output since wrappers use invoke()."""
    try:
        formatted_messages = []
        for msg in messages:
            if msg["role"] == "user":
                formatted_messages.append(HumanMessage(content=msg["content"]))
            else:
                formatted_messages.append(AIMessage(content=msg["content"]))

        response = chat_model.invoke(formatted_messages).content
        final_response = ""
        for char in response:
            final_response += char
            placeholder.markdown(
                f"""
                <div style="
                    background-color:#f5f5f5;
                    color:#000000;
                    padding:12px;
                    border-radius:15px;
                    margin:5px auto 5px 0;
                    max-width:70%;
                    font-family:sans-serif;
                    word-wrap: break-word;
                ">
                    <b>AI:</b> {final_response}
                </div>
                """,
                unsafe_allow_html=True,
            )
            time.sleep(delay)
        return response
    except Exception as e:
        return f"⚠️ Error streaming response: {str(e)}"


# ------------------ Instructions Page ------------------
def instructions_page():
    st.title("📘 The Chatbot Blueprint")
    st.markdown("""
    ## 🚀 How to Use
    - Organize chats into **folders** in the sidebar  
    - Use **➕ New Chat** to start fresh conversations  
    - Chats are automatically **named from your first message**  
    - Switch between chats with one click  
    - Choose your **LLM provider** from the dropdown  
    - Toggle between **Concise vs Detailed** responses  
    """)


# ------------------ Chat Page ------------------
def chat_page():
    st.title("🤖 AI ChatBot")

    # Load provider
    provider = st.session_state.get("provider", "groq")
    try:
        chat_model = get_preferred_model(provider)
    except Exception as e:
        st.error(f"⚠️ Failed to load model ({provider}): {str(e)}")
        return

    # Load response mode
    response_mode = st.session_state.get("response_mode", "Concise")

    # Load messages
    messages = []
    if st.session_state.active_chat:
        messages = st.session_state.folders[st.session_state.active_folder][
            st.session_state.active_chat
        ]

    # Display history
    for msg in messages:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div style="
                    background-color:#1a1a1a;
                    color:#ffffff;
                    padding:12px;
                    border-radius:15px;
                    margin:5px 0 5px auto;
                    max-width:70%;
                    font-family:sans-serif;
                    word-wrap: break-word;
                ">
                    <b>You:</b> {msg["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="
                    background-color:#f5f5f5;
                    color:#000000;
                    padding:12px;
                    border-radius:15px;
                    margin:5px auto 5px 0;
                    max-width:70%;
                    font-family:sans-serif;
                    word-wrap: break-word;
                ">
                    <b>AI:</b> {msg["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Chat input
    prompt = st.chat_input("Type your message here...")
    if prompt:
        if not st.session_state.active_chat:
            chat_name = "New Chat"
            st.session_state.folders[st.session_state.active_folder][chat_name] = [
            ]
            st.session_state.active_chat = chat_name

        # Append user msg
        messages = st.session_state.folders[st.session_state.active_folder][
            st.session_state.active_chat
        ]
        messages.append({"role": "user", "content": prompt})

        # Auto-rename chat
        if st.session_state.active_chat == "New Chat":
            new_name = prompt[:20] + ("..." if len(prompt) > 20 else "")
            st.session_state.folders[st.session_state.active_folder][new_name] = messages
            del st.session_state.folders[st.session_state.active_folder]["New Chat"]
            st.session_state.active_chat = new_name

        # --- Context Gathering (RAG + Web Search) ---
        rag = RAGStore("default")
        context_chunks = rag.search(prompt, top_k=settings.TOP_K)
        context_text = "\n".join([doc["content"] for doc, _ in context_chunks])

        if not context_text:
            search_results = web_search(prompt, max_results=2)
            pages_text = [fetch_page_text(r["href"])
                          for r in search_results if "href" in r]
            context_text = "\n".join(pages_text)

        # Add context instruction
        mode_instruction = (
            "Answer concisely in 2-3 sentences."
            if response_mode == "Concise"
            else "Provide a detailed and well-explained answer."
        )
        system_prompt = f"Use the following context to answer:\n{context_text}\n\n{mode_instruction}"

        # Generate AI response
        with st.spinner("💭 Thinking..."):
            placeholder = st.empty()
            final_messages = [
                {"role": "system", "content": system_prompt}] + messages
            response = fake_stream_response(
                chat_model, final_messages, placeholder)
            messages.append({"role": "assistant", "content": response})


# ------------------ Sidebar ------------------
def sidebar_ui():
    with st.sidebar:
        st.title("📂 Chat Manager")

        # Provider selection
        provider = st.selectbox("LLM Provider", ["groq", "openai", "gemini"],
                                index=["groq", "openai", "gemini"].index(
                                    st.session_state.get("provider", "groq")
        ))
        st.session_state.provider = provider

        # Response mode toggle
        response_mode = st.radio("Response Mode", ["Concise", "Detailed"],
                                 index=["Concise", "Detailed"].index(
                                     st.session_state.get(
                                         "response_mode", "Concise")
        ))
        st.session_state.response_mode = response_mode

        st.divider()

        # Folder selection
        folder_names = list(st.session_state.folders.keys())
        folder = st.selectbox("Select Folder", folder_names,
                              index=folder_names.index(st.session_state.active_folder))
        st.session_state.active_folder = folder

        # Create new folder
        new_folder = st.text_input("➕ New Folder")
        if st.button("Create Folder"):
            if new_folder and new_folder not in st.session_state.folders:
                st.session_state.folders[new_folder] = {}
                st.session_state.active_folder = new_folder

        st.divider()

        # Chats inside folder
        chats = st.session_state.folders[st.session_state.active_folder]
        if chats:
            selected_chat = st.radio(
                "Chats",
                list(chats.keys()),
                index=list(chats.keys()).index(st.session_state.active_chat)
                if st.session_state.active_chat in chats else 0,
            )
            st.session_state.active_chat = selected_chat
        else:
            st.info("No chats yet in this folder.")

        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.folders[st.session_state.active_folder]["New Chat"] = [
            ]
            st.session_state.active_chat = "New Chat"
            st.rerun()


# ------------------ Main ------------------
def main():
    st.set_page_config(
        page_title="AI ChatBot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "folders" not in st.session_state:
        st.session_state.folders = {"Default": {}}
        st.session_state.active_folder = "Default"
        st.session_state.active_chat = None
    if "provider" not in st.session_state:
        st.session_state.provider = os.getenv("PREFERRED_PROVIDER", "groq")
    if "response_mode" not in st.session_state:
        st.session_state.response_mode = "Concise"

    with st.sidebar:
        page = st.radio("Go to:", ["Chat", "Instructions"], index=0)

    if page == "Instructions":
        instructions_page()
    elif page == "Chat":
        sidebar_ui()
        chat_page()


# ------------------ Run ------------------
if __name__ == "__main__":
    main()
