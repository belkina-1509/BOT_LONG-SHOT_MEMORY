"""
Объединённый бот: длинная память (ответы только из загруженного файла) + короткая память (последние 10 сообщений диалога).
- Длинная память: PDF/TXT/DOCX → ChromaDB, ответы строго по документу.
- Короткая память: история чата в оперативке (последние 10 сообщений) для контекста диалога.
Токены из ENV: BOT_TOKEN, OPENAI_API_KEY. PROXI по умолчанию.
"""

import asyncio
import logging
import os
import tempfile
import uuid
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

# --- Конфигурация ---
BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1")
CHROMA_PATH = "./memory"
MAX_HISTORY_MESSAGES = 10   # короткая память: последние N сообщений в чате
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
MAX_COMPLETION_TOKENS = 1000
TOP_K_CHUNKS = 18
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".doc"}

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN не найден. Задайте BOT_TOKEN в .env")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не найден. Задайте OPENAI_API_KEY в .env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# --- Клиент OpenAI (PROXI) ---
_openai_client: Optional[AsyncOpenAI] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_collection = None


def get_openai_client() -> AsyncOpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    return _openai_client


def get_chroma_collection():
    global _chroma_client, _chroma_collection
    if _chroma_client is None:
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    if _chroma_collection is None:
        _chroma_collection = _chroma_client.get_or_create_collection(
            name="documents", metadata={"description": "chunks by user"},
        )
    return _chroma_collection


# ============== КОРОТКАЯ ПАМЯТЬ (история чата) ==============
user_history: Dict[int, deque] = {}


def get_history(user_id: int) -> List[dict]:
    if user_id not in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    return list(user_history[user_id])


def append_to_history(user_id: int, role: str, content: str) -> None:
    if user_id not in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    user_history[user_id].append({"role": role, "content": content})


# ============== ДЛИННАЯ ПАМЯТЬ (документ → ChromaDB) ==============

def load_document(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Установите pypdf: pip install pypdf")
        reader = PdfReader(file_path)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if suffix in (".docx", ".doc"):
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("Установите python-docx: pip install python-docx")
        doc = DocxDocument(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError(f"Неподдерживаемый формат: {suffix}. Используйте .pdf, .txt или .docx")


def _chunk_text(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if end < len(text):
            last_break = max(chunk.rfind("\n"), chunk.rfind(" "))
            if last_break > CHUNK_SIZE // 2:
                end = start + last_break + 1
                chunk = text[start:end]
        chunks.append(chunk.strip())
        if not chunk:
            break
        start = end - CHUNK_OVERLAP
        if start <= 0:
            start = end
    return [c for c in chunks if c]


async def embed_chunks(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    client = get_openai_client()
    response = await client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


async def retrieve_context(user_id: int, question: str, top_k: int = TOP_K_CHUNKS) -> str:
    coll = get_chroma_collection()
    q_embeddings = await embed_chunks([question])
    if not q_embeddings:
        return ""
    results = coll.query(
        query_embeddings=[q_embeddings[0]],
        n_results=top_k,
        where={"user_id": str(user_id)},
        include=["documents", "metadatas"],
    )
    if not results or not results.get("documents") or not results["documents"][0]:
        return ""
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = (results.get("metadatas") or [[]])[0]
    chunks_with_order = []
    for i, cid in enumerate(ids):
        doc = (docs[i] or "").strip()
        if not doc:
            continue
        meta = (metas[i] if i < len(metas) else None) or {}
        idx = meta.get("chunk_index", 999) if isinstance(meta, dict) else 999
        chunks_with_order.append((idx, doc, cid))
    chunks_with_order.sort(key=lambda x: (x[0], x[2]))
    return "\n\n---\n\n".join(text for _, text, _ in chunks_with_order)


# ============== Бот ==============
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
router = Router()

WELCOME_MESSAGE = (
    "Привет!\n\n"
    "У меня две памяти:\n"
    "📄 Длинная — ответы только из загруженного файла (PDF, TXT, DOCX). Загрузи документ, потом задавай вопросы.\n"
    "💬 Короткая — помню последние 10 сообщений нашего диалога (контекст чата).\n\n"
    "Сначала загрузи документ, затем спрашивай по нему."
)

SYSTEM_DOCUMENT_ONLY = (
    "Ты отвечаешь строго на основе контекста из документа ниже. "
    "Вся информация (название, факты) может быть в любом месте контекста. "
    "Учитывай историю диалога для уточняющих вопросов, но факты бери только из документа. "
    "Если в документе нет ответа — так и скажи. Не придумывай."
)

SYSTEM_CHAT_ONLY = (
    "Ты полезный ассистент. Отвечай кратко. "
    "Пользователь ещё не загрузил документ — общайся в общем режиме."
)


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    if user_id in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    await message.answer("История диалога (короткая память) очищена. Документ не трогал.")


@router.message(F.text)
async def on_text(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    user_text = (message.text or "").strip()
    if not user_text:
        await message.answer("Напиши сообщение или загрузи документ.")
        return
    if user_text.lower() in ("start", "\\start", "/start"):
        await message.answer(WELCOME_MESSAGE)
        return

    doc_context = await retrieve_context(user_id, user_text)
    history = get_history(user_id)

    client = get_openai_client()
    if doc_context.strip():
        # Есть документ: ответ только из документа + контекст диалога (короткая память)
        last_user_content = (
            "Контекст из документа:\n\n" + doc_context + "\n\n---\nТекущий вопрос: " + user_text
        )
        messages: List[dict] = [
            {"role": "system", "content": SYSTEM_DOCUMENT_ONLY},
            *history,
            {"role": "user", "content": last_user_content},
        ]
    else:
        # Нет документа: только короткая память (обычный чат)
        messages = [
            {"role": "system", "content": SYSTEM_CHAT_ONLY},
            *history,
            {"role": "user", "content": user_text},
        ]

    try:
        response = await client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
        assistant_text = response.choices[0].message.content or ""
    except Exception as e:
        logger.exception("Ошибка API: %s", e)
        assistant_text = f"Ошибка: {e}"

    append_to_history(user_id, "user", user_text)
    append_to_history(user_id, "assistant", assistant_text)
    await message.answer(assistant_text)


@router.message(F.document)
async def on_document(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    doc = message.document
    if not doc.file_name:
        await message.answer("Файл без имени не принимается.")
        return
    ext = Path(doc.file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        await message.answer("Поддерживаются только PDF, TXT и DOCX.")
        return

    await message.answer("Обрабатываю документ…")
    try:
        file = await bot.get_file(doc.file_id)
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            await bot.download_file(file.file_path, tmp.name)
            tmp_path = tmp.name
        try:
            text = load_document(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if not text.strip():
            await message.answer("В файле не удалось извлечь текст.")
            return
        chunks = _chunk_text(text)
        if not chunks:
            await message.answer("Текст пустой или слишком короткий.")
            return
        embeddings = await embed_chunks(chunks)
        coll = get_chroma_collection()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"user_id": str(user_id), "chunk_index": i} for i in range(len(chunks))]
        coll.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        await message.answer(
            f"Документ сохранён в длинной памяти ({len(chunks)} фрагментов). "
            "Задавай вопросы — буду отвечать только из него. Контекст чата (10 сообщений) тоже помню."
        )
    except Exception as e:
        logger.exception("Ошибка обработки документа: %s", e)
        await message.answer(f"Ошибка: {e}")


async def main() -> None:
    dp.include_router(router)
    logger.info(
        "Бот запущен: длинная память (ChromaDB %s), короткая память (%s сообщений)",
        CHROMA_PATH, MAX_HISTORY_MESSAGES,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
