
import os
import streamlit as st
from supabase import create_client

from cloud_agent import (
    create_gemini_client,
    save_memory,
    retrieve_memories,
    generate_reply,
    list_memories,
    delete_memory,
    clear_memories
)


st.set_page_config(
    page_title="RecallLayer",
    page_icon="🧠",
    layout="wide"
)


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")


st.title("RecallLayer")
st.caption("Local AI. Memory that stays.")
st.markdown(
    "An experimental persistent-memory AI assistant."
)


if not all([SUPABASE_URL, SUPABASE_KEY, GEMINI_API_KEY]):
    st.error(
        "Missing application credentials. "
        "Configure Streamlit Secrets before starting."
    )
    st.stop()


@st.cache_resource
def get_gemini(api_key):
    return create_gemini_client(api_key)


gemini = get_gemini(GEMINI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


def save_session(session):
    st.session_state["access_token"] = session.access_token
    st.session_state["refresh_token"] = session.refresh_token


def clear_session():
    st.session_state.pop("access_token", None)
    st.session_state.pop("refresh_token", None)
    st.session_state["chat_messages"] = []


def authentication_screen():
    st.subheader("Welcome to RecallLayer")

    sign_in_tab, sign_up_tab = st.tabs(
        ["Sign in", "Create account"]
    )

    with sign_in_tab:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input(
                "Password",
                type="password"
            )
            submitted = st.form_submit_button(
                "Sign in",
                use_container_width=True
            )

        if submitted:
            try:
                response = supabase.auth.sign_in_with_password({
                    "email": email.strip(),
                    "password": password
                })

                if response.session:
                    save_session(response.session)
                    st.session_state["chat_messages"] = []
                    st.rerun()
                else:
                    st.error("No login session was returned.")

            except Exception:
                st.error(
                    "Sign in failed. Check your email and password."
                )

    with sign_up_tab:
        with st.form("signup_form"):
            new_email = st.text_input("Email address")
            new_password = st.text_input(
                "Create password",
                type="password"
            )
            confirm_password = st.text_input(
                "Confirm password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Create account",
                use_container_width=True
            )

        if submitted:
            if new_password != confirm_password:
                st.error("Passwords do not match.")

            elif len(new_password) < 8:
                st.error("Use at least 8 characters.")

            else:
                try:
                    response = supabase.auth.sign_up({
                        "email": new_email.strip(),
                        "password": new_password
                    })

                    if response.session:
                        save_session(response.session)
                        st.session_state["chat_messages"] = []
                        st.success("Account created.")
                        st.rerun()
                    else:
                        st.success(
                            "Account created. Check your email "
                            "to verify it, then sign in."
                        )

                except Exception:
                    st.error(
                        "Account creation failed. "
                        "Check the email and try again."
                    )


# Restore authenticated session
authenticated_user = None
authenticated_client = None

access_token = st.session_state.get("access_token")
refresh_token = st.session_state.get("refresh_token")

if access_token and refresh_token:
    try:
        supabase.auth.set_session(
            access_token,
            refresh_token
        )

        current_session = supabase.auth.get_session()

        if current_session:
            save_session(current_session)

        user_response = supabase.auth.get_user()
        authenticated_user = user_response.user
        authenticated_client = supabase

    except Exception:
        clear_session()


if not authenticated_user:
    authentication_screen()
    st.stop()


user_id = authenticated_user.id


# Main application
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []


with st.sidebar:
    st.title("Memory controls")

    st.write(
        f"Signed in as: {authenticated_user.email}"
    )

    if st.button("Sign out", use_container_width=True):
        try:
            authenticated_client.auth.sign_out()
        except Exception:
            pass

        clear_session()
        st.rerun()

    st.divider()

    save_inputs = st.checkbox(
        "Remember my messages",
        value=True,
        help="When enabled, your messages are saved "
             "as memories in your private account."
    )

    st.subheader("Add a memory manually")

    with st.form("manual_memory_form"):
        manual_text = st.text_area(
            "What should RecallLayer remember?"
        )

        add_memory = st.form_submit_button("Save memory")

    if add_memory:
        if manual_text.strip():
            try:
                save_memory(
                    authenticated_client,
                    gemini,
                    user_id,
                    manual_text
                )
                st.success("Memory saved.")
                st.rerun()
            except Exception:
                st.error("Could not save memory.")

    st.divider()

    st.subheader("Your stored memories")

    try:
        memories = list_memories(
            authenticated_client,
            user_id,
            limit=50
        )

        st.caption(f"{len(memories)} recent memories")

        for memory in memories:
            with st.expander(
                memory["content"][:65]
            ):
                st.write(memory["content"])

                st.caption(
                    memory["created_at"]
                )

                if st.button(
                    "Delete this memory",
                    key=f"delete_{memory['id']}"
                ):
                    delete_memory(
                        authenticated_client,
                        user_id,
                        memory["id"]
                    )
                    st.rerun()

    except Exception:
        st.error("Could not load memories.")

    st.divider()

    confirm_clear = st.checkbox(
        "I understand that this deletes all my memories."
    )

    if st.button(
        "Delete all my memories",
        disabled=not confirm_clear,
        use_container_width=True
    ):
        try:
            clear_memories(
                authenticated_client,
                user_id
            )
            st.success("Your memories were deleted.")
            st.rerun()
        except Exception:
            st.error("Could not delete memories.")


# Chat interface
st.subheader("Your AI assistant")

st.caption(
    "Your saved memories are private to your account. "
    "You control whether messages are stored."
)

for message in st.session_state["chat_messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input(
    "Talk to RecallLayer..."
)


if prompt:
    history = st.session_state["chat_messages"][-8:]

    with st.spinner(
        "Searching memories and generating your response..."
    ):
        try:
            relevant_memories = retrieve_memories(
                authenticated_client,
                gemini,
                user_id,
                prompt,
                top_k=4
            )

            reply = generate_reply(
                gemini,
                prompt,
                relevant_memories,
                history
            )

            if save_inputs:
                try:
                    save_memory(
                        authenticated_client,
                        gemini,
                        user_id,
                        prompt
                    )
                except Exception:
                    st.warning(
                        "The reply was generated, but this "
                        "message could not be saved as a memory."
                    )

        except Exception as error:
            reply = (
                "I couldn't complete that request. "
                "Please check the application configuration "
                "and try again."
            )
            st.error(f"Application error: {error}")

    st.session_state["chat_messages"].append({
        "role": "user",
        "content": prompt
    })

    st.session_state["chat_messages"].append({
        "role": "assistant",
        "content": reply
    })

    st.rerun()
