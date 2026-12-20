
import math
from google import genai
from google.genai import types

CHAT_MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768


def create_gemini_client(api_key):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=120000)
    )

def sanitize(text, max_len=10000):
    if not text:
        return ""
    return "".join(
        char for char in str(text) if char.isprintable()
    ).strip()[:max_len]


def get_embedding(client, text, task_type="RETRIEVAL_DOCUMENT"):
    clean = sanitize(text)

    if not clean:
        raise ValueError("Cannot embed empty text.")

    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=clean,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIMENSIONS
        )
    )

    if not response.embeddings:
        raise RuntimeError("Gemini returned no embedding.")

    return [
        float(value)
        for value in response.embeddings[0].values
    ]


def cosine_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if not norm_a or not norm_b:
        return 0.0

    return dot / (norm_a * norm_b)


def save_memory(supabase, gemini, user_id, text):
    clean = sanitize(text)

    if not clean:
        return

    embedding = get_embedding(
        gemini,
        clean,
        "RETRIEVAL_DOCUMENT"
    )

    record = {
        "user_id": user_id,
        "content": clean,
        "embedding": embedding,
        "embedding_model": EMBED_MODEL
    }

    supabase.table("memories").upsert(
        record,
        on_conflict="user_id,content"
    ).execute()


def retrieve_memories(
    supabase,
    gemini,
    user_id,
    query,
    top_k=4,
    threshold=0.35
):
    clean = sanitize(query)

    if not clean:
        return []

    query_embedding = get_embedding(
        gemini,
        clean,
        "RETRIEVAL_QUERY"
    )

    result = (
        supabase.table("memories")
        .select("id,content,embedding,created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .limit(500)
        .execute()
    )

    scored = []

    for memory in result.data or []:
        embedding = memory.get("embedding")

        if not isinstance(embedding, list):
            continue

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        if similarity >= threshold:
            scored.append({
                "id": memory["id"],
                "content": memory["content"],
                "similarity": similarity,
                "created_at": memory["created_at"]
            })

    scored.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return scored[:top_k]


def list_memories(supabase, user_id, limit=50):
    result = (
        supabase.table("memories")
        .select("id,content,created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )

    return result.data or []


def delete_memory(supabase, user_id, memory_id):
    (
        supabase.table("memories")
        .delete()
        .eq("id", memory_id)
        .eq("user_id", user_id)
        .execute()
    )


def clear_memories(supabase, user_id):
    (
        supabase.table("memories")
        .delete()
        .eq("user_id", user_id)
        .execute()
    )


import time

def generate_reply(gemini, question, memories, history=None):
    memory_context = "\n".join(
        f"- {item['content']}"
        for item in memories
    )

    if not memory_context:
        memory_context = "No relevant stored memories found."

    conversation = ""

    for message in (history or [])[-8:]:
        role = message["role"].upper()
        content = sanitize(message["content"], 4000)
        conversation += f"\n{role}: {content}\n"

    system_instruction = """
You are RecallLayer, a helpful AI assistant with persistent memory.

1. Answer the user's current question clearly.
2. Use retrieved memories only when relevant.
3. Never invent memories.
4. Respect user privacy.
5. Be honest when you do not know something.
"""

    prompt = f"""
RETRIEVED USER MEMORIES:
{memory_context}

RECENT CONVERSATION:
{conversation}

CURRENT USER MESSAGE:
{sanitize(question)}

Respond helpfully and naturally.
"""

    for attempt in range(3):
        try:
            response = gemini.models.generate_content(
                model=CHAT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.4,
                    max_output_tokens=512
                )
            )

            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")

            return response.text.strip()

        except Exception as error:
            error_text = str(error).lower()

            temporary_error = any(term in error_text for term in [
                "503", "unavailable", "overloaded",
                "429", "resource_exhausted",
                "500", "502", "504",
                "timeout", "deadline"
            ])

            if not temporary_error or attempt == 2:
                raise RuntimeError(
                    f"Gemini reply failed: {error}"
                ) from error

            time.sleep(2 ** (attempt + 1))

    raise RuntimeError("Gemini could not generate a reply.")
    return response.text.strip()
