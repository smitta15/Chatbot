import re
import uuid
from html import escape

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_rag_backend import (
    chatbot,
    create_user_conversation,
    delete_user_conversation,
    end_session,
    get_user_conversations,
    ingest_pdf,
    owns_conversation,
    register_user,
    rename_user_conversation,
    sign_in_user,
    thread_document_metadata,
    touch_user_conversation,
    user_for_session,
)


st.set_page_config(
    page_title="Clarity AI",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { color-scheme:dark;--side:#08090C;--main:#0D0F14;--panel:#151820;--input:#20232B;--line:#272B35;--blue:#3B82F6;--blue-hover:#5795ff;--white:#FFFFFF;--muted:#A1A1AA; }
      html,body,[class*="css"] { color:var(--white);font-family:'DM Sans',Inter,ui-sans-serif,system-ui,sans-serif; }
      .stApp { background:var(--main); }
      [data-testid="stAppViewContainer"] { background:var(--main); }
      [data-testid="stMainBlockContainer"] { max-width:1280px;padding:2.25rem 2.3rem 7rem; }
      [data-testid="stMain"] { overflow-y:auto!important; }
      [data-testid="stMainBlockContainer"] > div { min-height:0; }
      [data-testid="stHeader"] { background:rgba(13,15,20,.84);backdrop-filter:blur(14px); }
      [data-testid="stDecoration"],[data-testid="stBaseButton-header"],[data-testid="stMainMenuButton"],#MainMenu,footer { display:none!important;visibility:hidden;height:0; }
      [data-testid="stSidebar"] { background:var(--side);border-right:1px solid #1b1d23;min-width:278px; }
      [data-testid="stSidebar"] > div:first-child { background:var(--side);padding:1rem .8rem .9rem; }
      [data-testid="stSidebar"] * { color:var(--white); }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#a5a7b0; }
      .brand { display:flex;align-items:center;gap:11px;margin:0 0 1.15rem 3px;font:700 18px Manrope,'DM Sans',sans-serif;letter-spacing:-.5px; }
      .brand-mark { width:34px;height:34px;display:grid;place-items:center;flex:0 0 auto;border-radius:11px;background:var(--blue);color:white;font:700 20px Manrope,sans-serif;box-shadow:0 5px 18px #3b82f633; }
      .brand-word { display:flex;flex-direction:column;gap:1px; }
      .brand-word small { color:#858997;font:500 10px 'DM Sans',sans-serif;letter-spacing:1.2px;text-transform:uppercase; }
      .section-label { margin:1.45rem 0 .5rem 5px;color:#777d8a;font-size:10px;font-weight:700;letter-spacing:1.15px;text-transform:uppercase; }
      .stButton > button { min-height:39px;border-radius:10px;border:1px solid #2b2e37;background:#15171d;color:#e8eaf0;font-size:13px;font-weight:550;transition:background .16s,border-color .16s,transform .16s,box-shadow .16s; }
      .stButton > button:hover { background:#20232b;border-color:#3a3f4b;color:white;transform:translateY(-1px); }
      .stButton [data-testid="baseButton-primary"],.stButton > button[kind="primary"] { background:var(--blue);border-color:var(--blue);color:white;box-shadow:0 5px 15px #3b82f626; }
      .stButton [data-testid="baseButton-primary"]:hover,.stButton > button[kind="primary"]:hover { background:var(--blue-hover);border-color:var(--blue-hover);box-shadow:0 7px 18px #3b82f63b; }
      button[data-testid="stBaseButton-primaryFormSubmit"],button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-segmented_controlActive"] { background:var(--blue)!important;border-color:var(--blue)!important;color:#fff!important;box-shadow:0 5px 16px #3b82f62b; }
      button[data-testid="stBaseButton-primaryFormSubmit"] *,button[data-testid="stBaseButton-primary"] *,button[data-testid="stBaseButton-segmented_controlActive"] * { color:#fff!important;opacity:1!important; }
      button[data-testid="stBaseButton-primaryFormSubmit"]:hover,button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-segmented_controlActive"]:hover { background:var(--blue-hover)!important;border-color:var(--blue-hover)!important; }
      [data-testid="stSidebar"] .stButton > button { text-align:left; }
      [data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input { min-height:43px;background:#151820;border:1px solid #2a2e38;color:var(--white);border-radius:10px;transition:border-color .15s,box-shadow .15s; }
      [data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus { border-color:#454a55;box-shadow:none;outline:none; }
      /* Keep every Streamlit field neutral while focused, including browser and widget wrappers. */
      input:focus,textarea:focus,[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within,
      [data-testid="stTextInput"]:focus-within,[data-testid="stTextArea"]:focus-within,
      [data-testid="stNumberInput"]:focus-within { outline:none!important;box-shadow:none!important;border-color:#343945!important; }
      [data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus,
      [data-testid="stNumberInput"] input:focus { outline:none!important;box-shadow:none!important;border-color:#343945!important; }
      [data-testid="stTextInput"] input::placeholder,[data-testid="stChatInput"] textarea::placeholder { color:#737986; }
      [data-testid="stChatInput"] { max-width:850px;margin:0 auto; }
      [data-testid="stChatInput"] > div { background:var(--input);border:1px solid #343945;border-radius:20px;box-shadow:0 14px 40px #0005;transition:border-color .15s,box-shadow .15s; }
      [data-testid="stChatInput"] > div:focus-within { border-color:#454a55;box-shadow:0 14px 40px #0005; }
      [data-testid="stChatInput"] textarea { color:var(--white);font-size:15px; }
      [data-testid="stChatInput"] button { color:white;background:var(--blue);border-radius:12px;transition:background .16s,transform .16s; }
      [data-testid="stChatInput"] button:hover { background:var(--blue-hover);transform:scale(1.035); }
      [data-testid="stChatInput"] [data-testid*="file"] { color:#c9ced8; }
      /* Keep the document as the scroll owner so the first row is never under the header. */
      [data-testid="stMainBlockContainer"] { scroll-padding-top:2rem; }
      .chat-history { width:100%;max-width:1020px;margin:0 auto;padding:1.1rem 0 2rem; }
      .chat-history > div { margin-bottom:.45rem; }
      [data-testid="stChatMessage"] { max-width:850px;margin:0 auto;padding:1rem 1.15rem;border:0;background:transparent; }
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { line-height:1.78; }
      [data-testid="stChatMessage"] pre,pre { background:#090b10!important;border:1px solid #292d37;border-radius:12px; }
      [data-testid="stChatMessage"] code,code { color:#c5d8ff; }
      [data-testid="stExpander"] { background:#14171e;border:1px solid #2a2e38;border-radius:12px; }
      [data-testid="stPopover"] button { position:relative;background:transparent!important;border:0!important;box-shadow:none!important;width:32px;min-width:32px;padding:0!important;justify-content:center!important;gap:0!important;font-size:0!important; }
      /* Hide Streamlit's label and chevron icons, then draw one reliable ellipsis. */
      [data-testid="stPopover"] button > *,[data-testid="stPopover"] button svg { display:none!important; }
      [data-testid="stPopover"] button::after { content:'•••';display:block!important;font:700 12px/1 'DM Sans',sans-serif;letter-spacing:1px;color:#c8ced9; }
      [data-testid="stForm"] [data-testid="InputInstructions"],
      [data-testid="stTextInput"] [data-testid="InputInstructions"],
      [data-testid="stTextArea"] [data-testid="InputInstructions"],
      [data-testid="stNumberInput"] [data-testid="InputInstructions"] { display:none!important; }
      .app-header { max-width:1020px;margin:.05rem auto 1.2rem;display:flex;align-items:center;justify-content:space-between;padding:0 0 .8rem;border-bottom:1px solid #1d2028; }
      .app-heading { display:flex;align-items:center;gap:10px; }
      .app-title { font:650 14px Manrope,'DM Sans',sans-serif;letter-spacing:-.2px;color:#e9ebf1; }
      .app-subtitle { color:#777e8c;font-size:11px;margin-top:2px; }
      .model-pill { border:1px solid #292d37;background:#12151b;border-radius:999px;padding:6px 10px;color:#aeb4bf;font-size:11px; }
      .welcome { max-width:760px;margin:13vh auto 1.8rem;text-align:center; }
      .welcome h1 { margin:.9rem 0 .55rem;font:700 clamp(30px,4vw,43px)/1.15 Manrope,'DM Sans',sans-serif;letter-spacing:-1.65px;color:#f8f9fb; }
      .welcome p { max-width:550px;margin:0 auto;color:var(--muted);font-size:14px;line-height:1.7; }
      .welcome-icon { display:inline-grid;place-items:center;width:48px;height:48px;border:1px solid #356bc244;border-radius:15px;background:#12213c;color:#9fc4ff;font:700 26px Manrope,sans-serif; }
      [class*="st-key-suggestion-card-"] { min-height:114px;padding:.85rem 1rem;border:1px solid #252a34;border-radius:14px;background:#12151b;transition:border-color .16s,background .16s,transform .16s; }
      [class*="st-key-suggestion-card-"]:hover { border-color:#3b82f666;background:#151a23;transform:translateY(-2px); }
      [class*="st-key-suggestion-card-"] [data-testid="stMarkdownContainer"] p { margin:0;color:#8f96a4;font-size:12px;line-height:1.5; }
      [class*="st-key-suggestion-card-"] .stButton > button { min-height:28px;padding:.1rem 0;justify-content:flex-start;text-align:left;background:transparent;border:0;box-shadow:none;color:#e6e9f0;font-size:13px;font-weight:600; }
      [class*="st-key-suggestion-card-"] .stButton > button > div,[class*="st-key-suggestion-card-"] [data-testid="stMarkdownContainer"] { width:100%;justify-content:flex-start;text-align:left; }
      [class*="st-key-suggestion-card-"] .stButton > button:hover { color:#87b4ff;transform:none; }
      [class*="st-key-user-row-"] { width:100%;margin:0 0 .85rem; }
      [class*="st-key-user-row-"] [data-testid="stHorizontalBlock"] { display:flex!important;justify-content:flex-end!important;width:100%!important; }
      [class*="st-key-user-row-"] [data-testid="column"] { flex:0 1 78%!important;width:78%!important;min-width:0!important; }
      [class*="st-key-user-bubble-"] { width:100%;min-width:0;margin:0; }
      [class*="st-key-user-bubble-"] [data-testid="stVerticalBlockBorderWrapper"] { min-height:52px;padding:.8rem 1.1rem;border:1px solid #626b7b!important;border-radius:18px 18px 5px 18px;background:#303643!important;box-shadow:0 3px 14px #0003; }
      [data-testid="stMarkdownContainer"] .user-message-card { box-sizing:border-box;display:block;width:100%;min-height:52px;padding:12px 17px;border:1px solid #626b7b;border-radius:18px 18px 5px 18px;background:#303643;color:#fff!important;box-shadow:0 3px 14px #0003;font-size:15px;line-height:1.7;overflow-wrap:anywhere; }
      [data-testid="stMarkdownContainer"] .user-message-card p { margin:0;color:#fff!important; }
      .user-message-attachment { margin:0 0 7px;color:#d5dbe5;font-size:12px; }
      [class*="st-key-user-bubble-"] [data-testid="stMarkdownContainer"],[class*="st-key-user-bubble-"] [data-testid="stMarkdownContainer"] p { color:#fff!important;font-size:15px;line-height:1.7;overflow-wrap:anywhere; }
      [class*="st-key-assistant-message-"] { padding-top:.25rem; }
      [class*="st-key-assistant-message-"] [data-testid="stMarkdownContainer"] { color:#e6e8ed;overflow-wrap:anywhere; }
      .attachment { display:inline-flex;gap:8px;align-items:center;margin:0 0 8px;padding:7px 10px;border:1px solid #303541;border-radius:10px;background:#151820;color:#d6dae2;font-size:12px; }
      .fine-print { max-width:850px;color:#686f7c;text-align:center;font-size:10px;margin:.8rem auto .4rem; }
      [data-testid="stSidebar"] .st-key-profile { position:fixed;left:18px;bottom:10px;z-index:1000;width:250px;padding:.75rem .45rem .15rem;border-top:1px solid #1c1f26;background:var(--side); }
      .profile-name { font-size:13px;font-weight:650; }
      .profile-email { color:#777e8a;font-size:10px;overflow-wrap:anywhere; }
      .st-key-auth-card { max-width:420px;margin:4vh auto 0;padding:1.75rem 2rem;border:1px solid #252a33;border-radius:20px;background:#12151b;box-shadow:0 24px 72px #0005; }
      .st-key-auth-card h1 { margin:.85rem 0 .3rem;font:700 25px/1.25 Manrope,'DM Sans',sans-serif;letter-spacing:-.7px; }
      .st-key-auth-card [data-testid="stMarkdownContainer"] p { color:#9299a6;font-size:12px; }
      .st-key-auth-card [data-testid="stSegmentedControl"] { width:100%;margin:.7rem 0 1.15rem; }
      .st-key-auth-card [data-testid="stSegmentedControl"] button { min-height:39px;border-radius:9px; }
      .st-key-auth-card [data-testid="stForm"] { border:0;padding:0;background:transparent; }
      .st-key-auth-card [data-testid="stTextInput"] label { color:#c4c8d0;font-size:12px; }
      .st-key-auth-card .stButton > button { min-height:43px;margin-top:.3rem; }
      div[data-testid="stStatusWidget"] { border-radius:11px; }
      .st-key-profile .stButton > button { min-height:34px; }
      @media(max-width:800px) {
        [data-testid="stMainBlockContainer"] { padding:1.75rem 1rem 6.2rem; }
        .welcome { margin:9vh auto 1.3rem;padding:0 .65rem; }
        .welcome h1 { font-size:32px; }
        .app-header { margin-bottom:.8rem; }
        [data-testid="stChatInput"] { padding:0 .1rem; }
        .st-key-auth-card { margin:3vh auto 1rem;padding:1.4rem 1.2rem; }
        [class*="st-key-user-row-"] [data-testid="column"] { flex-basis:88%!important;width:88%!important; }
      }
      @media(max-width:520px) {
        [data-testid="stMainBlockContainer"] { padding:1.5rem .8rem 6rem; }
        .welcome { margin-top:2.5vh;margin-bottom:.8rem; }
        .welcome-icon { width:38px;height:38px;border-radius:12px;font-size:21px; }
        .welcome h1 { margin:.55rem 0 .3rem;font-size:25px;letter-spacing:-.85px; }
        .welcome p { font-size:12px;line-height:1.5; }
        [class*="st-key-suggestion-card-"] { min-height:62px;padding:.5rem .7rem; }
        [class*="st-key-suggestion-card-"] [data-testid="stCaptionContainer"] { display:none; }
        [class*="st-key-suggestion-card-2"],[class*="st-key-suggestion-card-3"] { display:none!important; }
        [class*="st-key-suggestion-card-"] .stButton > button { min-height:24px; }
        .fine-print { margin:.35rem auto; }
        .model-pill { display:none; }
        [class*="st-key-user-bubble-"] { margin-left:8%; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def new_thread_id():
    return str(uuid.uuid4())


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    result = []
    for msg in state.values.get("messages", []):
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            result.append({"role": "assistant", "content": readable_content(msg.content)})
    return result


def readable_content(content):
    """Turn model text blocks into readable chat text instead of Python reprs."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n\n".join(part for part in parts if part.strip())
    return str(content) if content else ""


def short_title(text):
    words = re.sub(r"\s+", " ", text).strip().split()
    title = " ".join(words[:6]).strip(".,!?;:")
    return (title[:42].rstrip() + "…") if len(title) > 42 else title or "New chat"


def settings_dialog(user):
    @st.dialog("Settings")
    def show_settings():
        st.markdown("### Account")
        st.write(f"**Name:** {user['name']}")
        st.write(f"**Email:** {user['email']}")
        st.caption("Your conversations and uploaded document indexes are stored in this app’s local SQLite and index files.")
    show_settings()


def validate_email(email):
    return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email.strip()))


if "auth_token" not in st.session_state:
    st.session_state.auth_token = None
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "Sign in"
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "message_history" not in st.session_state:
    st.session_state.message_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if st.session_state.auth_token:
    st.session_state.auth_user = user_for_session(st.session_state.auth_token)
    if st.session_state.auth_user is None:
        st.session_state.auth_token = None

user = st.session_state.auth_user


def start_new_chat():
    thread_id = new_thread_id()
    active_user = st.session_state.get("auth_user")
    if active_user is None:
        raise RuntimeError("Sign in before creating a conversation.")
    create_user_conversation(active_user["id"], thread_id)
    st.session_state.thread_id = thread_id
    st.session_state.message_history = []


def do_logout():
    end_session(st.session_state.auth_token)
    for key in ("auth_token", "auth_user", "thread_id", "message_history", "pending_prompt"):
        st.session_state[key] = None if key != "message_history" else []
    st.rerun()


if user is None:
    st.markdown(
        "<style>[data-testid='stSidebar']{display:none!important}[data-testid='stHeader']{display:none!important}"
        "[data-testid='stMainBlockContainer']{padding-top:1rem}</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="auth-card"):
        st.markdown(
            '<div class="brand"><span class="brand-mark">✳</span><span class="brand-word">Clarity AI<small>Think clearly. Move forward.</small></span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("# Welcome back" if st.session_state.auth_mode == "Sign in" else "# Create your account")
        mode = st.segmented_control(
            "Account access",
            ["Sign in", "Sign up"],
            key="auth_mode",
            label_visibility="collapsed",
            width="stretch",
        ) or "Sign in"
        with st.form("auth-form", clear_on_submit=False):
            if mode == "Sign up":
                name = st.text_input("Name", placeholder="Your name", max_chars=80, key="auth-name")
            email = st.text_input("Email", placeholder="you@example.com", autocomplete="email", key="auth-email")
            password = st.text_input(
                "Password",
                type="password",
                autocomplete="new-password" if mode == "Sign up" else "current-password",
                key="auth-password",
            )
            if mode == "Sign up":
                confirm = st.text_input(
                    "Confirm password",
                    type="password",
                    autocomplete="new-password",
                    key="auth-confirm-password",
                )
            submitted = st.form_submit_button(
                "Sign in" if mode == "Sign in" else "Create account",
                use_container_width=True,
                type="primary",
            )
        if submitted:
            try:
                if not validate_email(email):
                    raise ValueError("Enter a valid email address.")
                if mode == "Sign up":
                    if not name.strip():
                        raise ValueError("Enter your name.")
                    if len(password) < 12 or not any(char.isalpha() for char in password) or not any(char.isdigit() for char in password):
                        raise ValueError("Use at least 12 characters, including a letter and a number.")
                    if password != confirm:
                        raise ValueError("The passwords do not match.")
                    result = register_user(name, email, password)
                else:
                    if not password:
                        raise ValueError("Enter your password.")
                    result = sign_in_user(email, password)
                st.session_state.auth_user = result["user"]
                st.session_state.auth_token = result["token"]
                if not get_user_conversations(result["user"]["id"]):
                    start_new_chat()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.stop()


conversations = get_user_conversations(user["id"])
owned_ids = {conversation["thread_id"] for conversation in conversations}
if st.session_state.thread_id not in owned_ids:
    if conversations:
        st.session_state.thread_id = conversations[0]["thread_id"]
        st.session_state.message_history = load_conversation(st.session_state.thread_id)
    else:
        start_new_chat()

thread_key = st.session_state.thread_id
if not owns_conversation(user["id"], thread_key):
    st.error("This conversation is not available in your account.")
    start_new_chat()
    st.rerun()


with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">✳</span><span class="brand-word">Clarity AI<small>Personal assistant</small></span></div>',
        unsafe_allow_html=True,
    )
    if st.button("＋  New chat", key="new-chat", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    st.markdown('<div class="section-label">Previous conversations</div>', unsafe_allow_html=True)
    search_chats = st.text_input("Search conversations", placeholder="Search chats", label_visibility="collapsed", key="chat-search")
    conversations = get_user_conversations(user["id"])
    filtered = [item for item in conversations if search_chats.casefold() in item["title"].casefold()]
    if not filtered:
        st.caption("No matching conversations." if search_chats else "Your conversations will appear here.")
    for item in filtered:
        tid = item["thread_id"]
        chat_col, menu_col = st.columns([5, 1])
        with chat_col:
            short_name = short_title(item["title"])
            label = ("●  " if tid == thread_key else "  ") + short_name
            if st.button(label, key=f"open-{tid}", use_container_width=True, help=item["title"]):
                st.session_state.thread_id = tid
                st.session_state.message_history = load_conversation(tid)
                st.rerun()
        with menu_col:
            with st.popover("⋯", use_container_width=True):
                st.caption("Conversation options")
                rename_value = st.text_input("Rename", value=item["title"], key=f"rename-value-{tid}", max_chars=80)
                if st.button("Save name", key=f"rename-save-{tid}", use_container_width=True):
                    if rename_value.strip():
                        rename_user_conversation(user["id"], tid, rename_value)
                        st.rerun()
                if st.button("Delete conversation", key=f"delete-{tid}", use_container_width=True):
                    delete_user_conversation(user["id"], tid)
                    if tid == thread_key:
                        start_new_chat()
                    st.rerun()

    with st.container(key="profile"):
        profile_col, settings_col = st.columns([4, 1])
        with profile_col:
            st.markdown(f'<div class="profile-name">{escape(user["name"])}</div><div class="profile-email">{escape(user["email"])}</div>', unsafe_allow_html=True)
        with settings_col:
            if st.button("⚙", key="settings", help="Settings"):
                settings_dialog(user)
        if st.button("Log out", key="logout", use_container_width=True):
            do_logout()




def render_message(message, index):
    if message["role"] == "user":
        with st.container(key=f"user-row-{index}"):
            spacer, body = st.columns([1.15, 4.2], gap="small")
            with body:
                attachment_html = "".join(
                    f'<div class="user-message-attachment">▤ &nbsp; {escape(filename)}</div>'
                    for filename in message.get("attachments", [])
                )
                content_html = "<br>".join(escape(line) for line in str(message["content"]).splitlines())
                st.markdown(
                    f'<div class="user-message-card">{attachment_html}{content_html}</div>',
                    unsafe_allow_html=True,
                )
    else:
        icon, body, spacer = st.columns([0.45, 5.5, 0.35])
        with icon:
            st.markdown('<div class="brand-mark" style="width:29px;height:29px;font-size:17px">✳</div>', unsafe_allow_html=True)
        with body:
            with st.container(key=f"assistant-message-{index}"):
                st.markdown(message["content"])


doc_meta = thread_document_metadata(thread_key)
if not st.session_state.message_history:
    st.markdown(
        '<div class="welcome"><div class="welcome-icon">✳</div><h1>How can I help you today?</h1>'
        '<p>Ask a question, explore an idea, or add a PDF to get answers grounded in your documents.</p></div>',
        unsafe_allow_html=True,
    )
    prompt_cols = st.columns(2)
    prompts = [
        ("✧", "Explain a complex idea", "Break a difficult subject into simple steps.", "Explain a complex idea in simple, clear steps."),
        ("⌕", "Research a topic", "Find useful context and summarize the key points.", "Find the latest information about a topic and summarize the key points."),
        ("▤", "Work with a document", "Ask questions or get a concise summary of a PDF.", "Summarize the key ideas in the PDF I uploaded."),
        ("∑", "Help me calculate", "Work through a calculation with clear steps.", "Help me calculate a result and show the steps."),
    ]
    for index, (icon, label, description, prompt) in enumerate(prompts):
        with prompt_cols[index % 2]:
            with st.container(key=f"suggestion-card-{index}"):
                st.markdown(f"<span style='color:#78aaff;font-size:16px'>{icon}</span>", unsafe_allow_html=True)
                if st.button(label, key=f"suggestion-{index}", use_container_width=True):
                    st.session_state.pending_prompt = prompt
                    st.rerun()
                st.caption(description)
else:
    with st.container(key="chat-history"):
        for index, message in enumerate(st.session_state.message_history):
            render_message(message, index)

if doc_meta:
    st.markdown(
        f'<div class="chat-row"><div class="attachment">▤ &nbsp; {escape(doc_meta.get("filename", "PDF"))} · '
        f'{doc_meta.get("documents", 0)} pages · ready for questions</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<div class='fine-print'>Clarity can make mistakes. Verify important information.</div>", unsafe_allow_html=True)
chat_value = st.chat_input(
    "Message Clarity…",
    accept_file=True,
    file_type=["pdf"],
    max_upload_size=100,
    key="message-composer",
)

if st.session_state.pending_prompt:
    user_text = st.session_state.pending_prompt
    files = []
    st.session_state.pending_prompt = None
else:
    user_text = chat_value.text if chat_value is not None else ""
    files = chat_value.files if chat_value is not None else []

if chat_value is not None or user_text:
    if not user_text.strip() and not files:
        st.stop()
    attachment_names = []
    if files:
        try:
            for uploaded in files:
                file_bytes = uploaded.getvalue()
                if not file_bytes.startswith(b"%PDF-"):
                    raise ValueError(f"{uploaded.name} is not a valid PDF file.")
                with st.status(f"Indexing {uploaded.name}…", expanded=True) as status:
                    status.write("Reading PDF pages and preparing document passages…")
                    summary = ingest_pdf(file_bytes, thread_id=thread_key, filename=uploaded.name)
                    status.update(label=f"{uploaded.name} is ready", state="complete", expanded=False)
                attachment_names.append(uploaded.name)
                doc_meta = summary
        except Exception as exc:
            st.error(f"PDF processing failed: {exc}")
            st.stop()

    if not user_text.strip() and files:
        user_text = "Please summarize this PDF, identify its main points, and mention the pages you used."
    if user_text.strip():
        message_record = {"role": "user", "content": user_text.strip()}
        if attachment_names:
            message_record["attachments"] = attachment_names
        st.session_state.message_history.append(message_record)
        render_message(message_record, len(st.session_state.message_history) - 1)
        first_user_message = sum(1 for message in st.session_state.message_history if message["role"] == "user") == 1
        touch_user_conversation(user["id"], thread_key, user_text.strip() if first_user_message else None)

        config = {
            "configurable": {"thread_id": thread_key},
            "metadata": {"thread_id": thread_key, "user_id": user["id"]},
            "run_name": "chat_turn",
        }
        with st.container(key=f"assistant-message-{len(st.session_state.message_history)}"):
            icon, answer_col, empty = st.columns([0.45, 5.5, 0.35])
            with icon:
                st.markdown('<div class="brand-mark" style="width:29px;height:29px;font-size:17px">✳</div>', unsafe_allow_html=True)
            with answer_col:
                status_holder = {"box": None}

                def stream_assistant():
                    for chunk, _ in chatbot.stream(
                        {"messages": [HumanMessage(content=user_text.strip())]},
                        config=config,
                        stream_mode="messages",
                    ):
                        if isinstance(chunk, ToolMessage):
                            tool_name = getattr(chunk, "name", "tool")
                            labels = {
                                "duckduckgo_search": "Searching the web",
                                "calculator": "Calculating",
                                "rag_tool": "Searching your PDF",
                            }
                            label = labels.get(tool_name, f"Using {tool_name}")
                            if status_holder["box"] is None:
                                status_holder["box"] = st.status(f"{label}…", expanded=True)
                            else:
                                status_holder["box"].update(label=f"{label}…", state="running", expanded=True)
                        if isinstance(chunk, AIMessage) and chunk.content:
                            yield readable_content(chunk.content)

                try:
                    answer = st.write_stream(stream_assistant())
                    if status_holder["box"] is not None:
                        status_holder["box"].update(label="Complete", state="complete", expanded=False)
                    st.session_state.message_history.append({"role": "assistant", "content": answer})
                    touch_user_conversation(user["id"], thread_key)
                    st.rerun()
                except Exception as exc:
                    st.error(f"The response could not be completed: {exc}")
