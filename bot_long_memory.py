"""
Telegram-бот с долгой памятью: документ → эмбеддинги → ChromaDB.
Пользователь загружает PDF/TXT/DOCX, бот индексирует в векторную БД.
На вопросы отвечает по содержимому документа (OpenAI Embeddings + ChatCompletion).
Один файл, запуск без правок. Токены из ENV: BOT_TOKEN, OPENAI_API_KEY.

Зависимости: pip install aiogram openai chromadb pypdf python-docx python-dotenv
(или: pip install -r requirements_long_memory.txt)
"""

import asyncio
import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional

import chromadb
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Загрузка .env
load_dotenv()

# --- Конфигурация ---
BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# PROXI API (обход блокировки региона), как в TESTPROXI
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1")
CHROMA_PATH = "./memory"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
MAX_COMPLETION_TOKENS = 1000
# Сколько фрагментов документа передавать модели. Мало — модель «не видит» часть текста (напр. название компании).
TOP_K_CHUNKS = 18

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

# --- Клиенты (инициализация при первом обращении) ---
_openai_client: Optional[AsyncOpenAI] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_collection = None


def get_openai_client() -> AsyncOpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
        )
    return _openai_client


def get_chroma_collection():
    """Persistent ChromaDB: коллекция с документами пользователей (metadata user_id)."""
    global _chroma_client, _chroma_collection
    if _chroma_client is None:
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    if _chroma_collection is None:
        _chroma_collection = _chroma_client.get_or_create_collection(
            name="documents",
            metadata={"description": "chunks by user"},
        )
    return _chroma_collection


# ---------------------------------------------------------------------------
# load_document(file_path: str) -> str
# Извлекает текст из PDF, TXT или DOCX. По расширению выбирает парсер.
# ---------------------------------------------------------------------------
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
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)

    if suffix in (".docx", ".doc"):
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("Установите python-docx: pip install python-docx")
        doc = DocxDocument(file_path)
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError(f"Неподдерживаемый формат: {suffix}. Используйте .pdf, .txt или .docx")


# ---------------------------------------------------------------------------
# Разбиение текста на чанки (~ CHUNK_SIZE символов, с перекрытием)
# ---------------------------------------------------------------------------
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
            # ищем последний перенос или пробел, чтобы не резать слово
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


# ---------------------------------------------------------------------------
# embed_chunks(texts: List[str]) -> List[List[float]]
# Получение эмбеддингов через OpenAI API для списка текстов.
# ---------------------------------------------------------------------------
async def embed_chunks(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    client = get_openai_client()
    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


# ---------------------------------------------------------------------------
# retrieve_context(user_id: int, question: str, top_k: int = TOP_K_CHUNKS) -> str
# Поиск по релевантности. Передаём модели достаточно фрагментов (top_k), чтобы
# она «видела» весь документ — иначе ответы теряют факты (название, детали и т.д.).
# chunk_index только для сортировки по порядку в документе.
# ---------------------------------------------------------------------------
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
    # (chunk_index для сортировки по порядку в документе; если нет — оставляем как есть)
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


# ---------------------------------------------------------------------------
# answer_question(context: str, question: str) -> str
# Ответ модели только на основе переданного контекста (без выдумывания).
# ---------------------------------------------------------------------------
async def answer_question(context: str, question: str) -> str:
    if not context.strip():
        return "Сначала загрузи документ (PDF, TXT или DOCX), затем задавай вопросы по нему."

    client = get_openai_client()
    system = (
        "Ты отвечаешь строго на основе приведённого ниже контекста из документа. "
        "Вся нужная информация (название, факты, цифры) может быть в любом месте контекста. "
        "Если в контексте нет ответа — так и скажи. Не придумывай факты."
    )
    user_content = f"Контекст из документа:\n\n{context}\n\nВопрос: {question}"

    response = await client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )
    return (response.choices[0].message.content or "").strip()


# --- Бот ---
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
router = Router()

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".doc"}


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Бот с долгой памятью по документам.\n\n"
        "1) Загрузи файл: PDF, TXT или DOCX — я сохраню и проиндексирую его.\n"
        "2) Задай вопрос текстом — отвечу по содержимому твоих документов."
    )


@router.message(F.document)
async def on_document(message: Message) -> None:
    """Приём файла: сохранение → извлечение текста → чанки → эмбеддинги → ChromaDB."""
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
        # Скачивание во временный файл
        file = await bot.get_file(doc.file_id)
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            await bot.download_file(file.file_path, tmp.name)
            tmp_path = tmp.name

        try:
            # Загрузка текста из файла
            text = load_document(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not text.strip():
            await message.answer("В файле не удалось извлечь текст.")
            return

        # Разбиение на чанки
        chunks = _chunk_text(text)
        if not chunks:
            await message.answer("Текст пустой или слишком короткий.")
            return

        # Эмбеддинги и запись в ChromaDB
        embeddings = await embed_chunks(chunks)
        coll = get_chroma_collection()
        ids = [str(uuid.uuid4()) for _ in chunks]
        # chunk_index — порядок в документе (0 = первая строка/начало), чтобы всегда включать начало и отвечать про «первую строчку»
        metadatas = [{"user_id": str(user_id), "chunk_index": i} for i in range(len(chunks))]
        coll.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)

        await message.answer(
            f"Документ сохранён и проиндексирован ({len(chunks)} фрагментов). Можешь задавать вопросы."
        )
    except Exception as e:
        logger.exception("Ошибка обработки документа: %s", e)
        await message.answer(f"Ошибка: {e}")


@router.message(F.text)
async def on_text(message: Message) -> None:
    """Вопрос по документам: поиск контекста в ChromaDB → ответ через OpenAI."""
    user_id = message.from_user.id if message.from_user else 0
    question = (message.text or "").strip()
    if not question:
        await message.answer("Напиши вопрос или загрузи документ.")
        return

    await message.answer("Ищу ответ по твоим документам…")

    try:
        context = await retrieve_context(user_id, question)
        answer = await answer_question(context, question)
        await message.answer(answer)
    except Exception as e:
        logger.exception("Ошибка ответа: %s", e)
        await message.answer(f"Ошибка: {e}")


async def main() -> None:
    dp.include_router(router)
    logger.info("Бот долгой памяти запущен. ChromaDB: %s", CHROMA_PATH)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
