import os, json, math, sqlite3, requests
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "memory.db")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
CHAT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "all-minilm")

def sanitize(text, max_len=800):
    if not text: return ""
    return "".join(ch for ch in str(text) if ch.isprintable()).strip()[:max_len]

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, embedding TEXT NOT NULL, created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS chat_log (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)")
    conn.commit()
    return conn

def get_embedding(text):
    text = sanitize(text, 1000)
    try:
        r = requests.post(f"{OLLAMA_BASE}/api/embed", json={"model": EMBED_MODEL, "input": text}, timeout=30)
        if r.status_code == 200:
            data = r.json()
            if data.get("embeddings"): return data["embeddings"][0]
            if data.get("embedding"): return data["embedding"]
    except Exception:
        pass
    # Fallback: simple deterministic vector if Ollama is not running
    vec = [0.0] * 32
    for ch in text.lower(): vec[ord(ch) % 32] += 1.0
    norm = math.sqrt(sum(v*v for v in vec)) or 1.0
    return [v/norm for v in vec]

def cosine_sim(a, b):
    if not a or not b or len(a) != len(b): return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0.0

def save_memory(text):
    clean = sanitize(text)
    if not clean: return None
    emb = get_embedding(clean)
    now = datetime.now(timezone.utc).isoformat()
    conn = init_db()
    cur = conn.execute("INSERT INTO memories(text, embedding, created_at) VALUES (?, ?, ?)", (clean, json.dumps(emb), now))
    conn.commit(); mem_id = cur.lastrowid; conn.close()
    return mem_id

def retrieve_memories(query, top_k=4):
    clean_q = sanitize(query)
    if not clean_q: return []
    q_emb = get_embedding(clean_q)
    conn = init_db()
    rows = conn.execute("SELECT id, text, embedding, created_at FROM memories").fetchall()
    conn.close()
    scored = []
    for mid, text, emb_json, created in rows:
        try: emb = json.loads(emb_json)
        except Exception: emb = []
        scored.append((cosine_sim(q_emb, emb), mid, text, created))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def list_memories(limit=100):
    conn = init_db()
    rows = conn.execute("SELECT id, text, created_at FROM memories ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close(); return rows

def clear_memories():
    conn = init_db()
    conn.execute("DELETE FROM memories"); conn.execute("DELETE FROM chat_log")
    conn.commit(); conn.close()

def log_chat(role, content):
    conn = init_db()
    conn.execute("INSERT INTO chat_log(role, content, created_at) VALUES (?, ?, ?)", (sanitize(role, 30), sanitize(content, 4000), datetime.now(timezone.utc).isoformat()))
    conn.commit(); conn.close()

def call_ollama(prompt):
    try:
        r = requests.post(f"{OLLAMA_BASE}/api/generate", json={"model": CHAT_MODEL, "prompt": prompt, "stream": False}, timeout=120)
        return r.json().get("response", "").strip() if r.status_code == 200 else f"[Ollama Error {r.status_code}] {r.text[:300]}"
    except Exception as e:
        return f"[Connection Error] Make sure Ollama is running: {e}"

def ask_agent(user_input, save_as_memory=True):
    clean = sanitize(user_input, 1000)
    if not clean: return "Empty input."
    if save_as_memory: save_memory(clean)
    memories = retrieve_memories(clean, top_k=4)
    context = "\n".join(f"- {m[2]}" for m in memories if m[2] != clean) or "No prior memories."
    prompt = ("You are an autonomous persistent-memory AI agent experiment.\nUse stored context if relevant. Never give financial advice or price predictions.\n\n"
              f"Stored Memory Context:\n{context}\n\nUser:\n{clean}\n\nAssistant:")
    reply = call_ollama(prompt)
    log_chat("user", clean); log_chat("assistant", reply)
    return reply
