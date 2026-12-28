from __future__ import annotations
import os
import json
import hashlib
import hmac
import secrets
import sqlite3
import threading
import tempfile
import time
import shutil
from typing import Annotated, Any, Dict, Optional, TypedDict
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

load_dotenv()

# -------------------
# 1. LLM + embeddings
# -------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

# -------------------
# 2. PDF retriever store (per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}
_INDEX_ROOT = os.environ.get(
    "CHAT_INDEX_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_indexes"),
)


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if not thread_id:
        return None
    thread_id = str(thread_id)
    if os.path.basename(thread_id) != thread_id or thread_id in {".", ".."}:
        return None
    if thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]

    index_path = os.path.join(_INDEX_ROOT, thread_id)
    metadata_path = os.path.join(index_path, "metadata.json")
    faiss_path = os.path.join(index_path, "index.faiss")
    if os.path.isfile(metadata_path) and os.path.isfile(faiss_path):
        try:
            store = FAISS.load_local(
                index_path,
                embeddings,
                allow_dangerous_deserialization=True,
            )
            _THREAD_RETRIEVERS[thread_id] = store.as_retriever(
                search_type="similarity", search_kwargs={"k": 4}
            )
            with open(metadata_path, encoding="utf-8") as metadata_file:
                _THREAD_METADATA[thread_id] = json.load(metadata_file)
            return _THREAD_RETRIEVERS[thread_id]
        except (OSError, ValueError, json.JSONDecodeError):
            return None
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        metadata = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        # Keep the per-chat index on disk so a restart does not detach the PDF
        # from its conversation. Thread IDs are generated UUIDs in the UI.
        index_path = os.path.join(_INDEX_ROOT, str(thread_id))
        os.makedirs(index_path, exist_ok=True)
        vector_store.save_local(index_path)
        with open(os.path.join(index_path, "metadata.json"), "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file)
        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = metadata

        return metadata
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass


# -------------------
# 3. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}



@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


tools = [search_tool, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For questions about the uploaded PDF, call "
            "the `rag_tool` and include the thread_id "
            f"`{thread_id}`. You can also use web search and "
            "calculator tools when helpful. If no document is available, ask the user "
            "to upload a PDF. When using retrieved PDF content, cite the page numbers "
            "available in the retrieved metadata, and say when the document does not "
            "contain enough information to answer."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Checkpointer
# -------------------
_DATABASE_PATH = os.environ.get("CHATBOT_DB_PATH", "chatbot.db")
conn = sqlite3.connect(database=_DATABASE_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
app_conn = sqlite3.connect(database=_DATABASE_PATH, check_same_thread=False)
app_conn.row_factory = sqlite3.Row
_DB_LOCK = threading.RLock()


def _initialize_app_tables():
    with _DB_LOCK:
        app_conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS app_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_conversations (
                thread_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS app_conversations_user_updated
                ON app_conversations(user_id, updated_at DESC);
            """
        )
        app_conn.commit()


_initialize_app_tables()


def _issue_session(user_id: int) -> str:
    token = secrets.token_urlsafe(40)
    now = int(time.time())
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _DB_LOCK:
        app_conn.execute(
            "INSERT INTO app_sessions(token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (token_hash, user_id, now + 60 * 60 * 24 * 30, now),
        )
        app_conn.commit()
    return token


def _adopt_legacy_conversations(user_id: int):
    """Give pre-authentication local chats to the first account created."""
    now = int(time.time())
    with _DB_LOCK:
        has_other_accounts = app_conn.execute(
            "SELECT 1 FROM app_users WHERE id != ? LIMIT 1", (user_id,)
        ).fetchone()
        if has_other_accounts:
            return
        for thread_id in retrieve_all_threads():
            app_conn.execute(
                "INSERT OR IGNORE INTO app_conversations(thread_id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, 'Previous conversation', ?, ?)",
                (str(thread_id), user_id, now, now),
            )
        app_conn.commit()


def register_user(name: str, email: str, password: str) -> dict:
    normalized_email = email.strip().lower()
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
    now = int(time.time())
    try:
        with _DB_LOCK:
            cursor = app_conn.execute(
                "INSERT INTO app_users(name, email, password_hash, password_salt, created_at) VALUES (?, ?, ?, ?, ?)",
                (name.strip(), normalized_email, password_hash.hex(), salt.hex(), now),
            )
            user_id = cursor.lastrowid
            app_conn.commit()
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc
    _adopt_legacy_conversations(user_id)
    return {"user": {"id": user_id, "name": name.strip(), "email": normalized_email}, "token": _issue_session(user_id)}


def sign_in_user(email: str, password: str) -> dict:
    with _DB_LOCK:
        row = app_conn.execute(
            "SELECT id, name, email, password_hash, password_salt FROM app_users WHERE email = ? COLLATE NOCASE",
            (email.strip(),),
        ).fetchone()
    if row is None:
        raise ValueError("Email or password is incorrect.")
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(row["password_salt"]), 310_000
    ).hex()
    if not hmac.compare_digest(candidate, row["password_hash"]):
        raise ValueError("Email or password is incorrect.")
    return {
        "user": {"id": row["id"], "name": row["name"], "email": row["email"]},
        "token": _issue_session(row["id"]),
    }


def user_for_session(token: Optional[str]) -> Optional[dict]:
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _DB_LOCK:
        row = app_conn.execute(
            "SELECT u.id, u.name, u.email FROM app_sessions s JOIN app_users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?",
            (token_hash, int(time.time())),
        ).fetchone()
    return dict(row) if row else None


def end_session(token: Optional[str]):
    if token:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with _DB_LOCK:
            app_conn.execute("DELETE FROM app_sessions WHERE token_hash = ?", (token_hash,))
            app_conn.commit()


def get_user_conversations(user_id: int) -> list[dict]:
    with _DB_LOCK:
        rows = app_conn.execute(
            "SELECT thread_id, title, updated_at FROM app_conversations WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_user_conversation(user_id: int, thread_id: str):
    now = int(time.time())
    with _DB_LOCK:
        app_conn.execute(
            "INSERT INTO app_conversations(thread_id, user_id, title, created_at, updated_at) VALUES (?, ?, 'New chat', ?, ?)",
            (str(thread_id), user_id, now, now),
        )
        app_conn.commit()


def owns_conversation(user_id: int, thread_id: str) -> bool:
    with _DB_LOCK:
        return app_conn.execute(
            "SELECT 1 FROM app_conversations WHERE user_id = ? AND thread_id = ?",
            (user_id, str(thread_id)),
        ).fetchone() is not None


def rename_user_conversation(user_id: int, thread_id: str, title: str):
    with _DB_LOCK:
        cursor = app_conn.execute(
            "UPDATE app_conversations SET title = ?, updated_at = ? WHERE user_id = ? AND thread_id = ?",
            (title.strip()[:80], int(time.time()), user_id, str(thread_id)),
        )
        app_conn.commit()
    if cursor.rowcount != 1:
        raise PermissionError("Conversation not found.")


def touch_user_conversation(user_id: int, thread_id: str, title: Optional[str] = None):
    with _DB_LOCK:
        if title:
            app_conn.execute(
                "UPDATE app_conversations SET title = ?, updated_at = ? WHERE user_id = ? AND thread_id = ?",
                (title.strip()[:80], int(time.time()), user_id, str(thread_id)),
            )
        else:
            app_conn.execute(
                "UPDATE app_conversations SET updated_at = ? WHERE user_id = ? AND thread_id = ?",
                (int(time.time()), user_id, str(thread_id)),
            )
        app_conn.commit()


def delete_user_conversation(user_id: int, thread_id: str):
    if not owns_conversation(user_id, thread_id):
        raise PermissionError("Conversation not found.")
    checkpointer.delete_thread(str(thread_id))
    with _DB_LOCK:
        app_conn.execute(
            "DELETE FROM app_conversations WHERE user_id = ? AND thread_id = ?",
            (user_id, str(thread_id)),
        )
        app_conn.commit()
    _THREAD_RETRIEVERS.pop(str(thread_id), None)
    _THREAD_METADATA.pop(str(thread_id), None)
    index_path = os.path.join(_INDEX_ROOT, str(thread_id))
    if os.path.basename(index_path) == str(thread_id) and os.path.isdir(index_path):
        shutil.rmtree(index_path)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def thread_has_document(thread_id: str) -> bool:
    return _get_retriever(str(thread_id)) is not None


def thread_document_metadata(thread_id: str) -> dict:
    if str(thread_id) not in _THREAD_METADATA:
        _get_retriever(str(thread_id))
    return _THREAD_METADATA.get(str(thread_id), {})
