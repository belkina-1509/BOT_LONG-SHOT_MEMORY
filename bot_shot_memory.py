"""
Telegram-бот с короткой памятью (history buffer).
Использует aiogram 3.x и PROXI API (gpt-4.1-mini).
История хранится в оперативной памяти: последние 10 сообщений на каждого user_id.
"""

import asyncio
import logging
import os
from collections import deque
from typing import Dict, List

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Загружаем переменные из .env
load_dotenv()

# --- Конфигурация ---
BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# PROXI API (настройки как в TESTPROXI)
PROXI_BASE_URL = "https://api.proxyapi.ru/openai/v1"
MODEL_NAME = "gpt-4.1-mini"
MAX_HISTORY_MESSAGES = 10  # сколько последних сообщений хранить на пользователя
MAX_COMPLETION_TOKENS = 1000

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN не найден. Задайте BOT_TOKEN в .env")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не найден. Задайте OPENAI_API_KEY в .env")

# Логирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# --- Память диалогов (в оперативке) ---
# user_id -> deque из последних N сообщений {"role": "user"|"assistant", "content": str}
user_history: Dict[int, deque] = {}


def get_history(user_id: int) -> List[dict]:
    """Возвращает список последних сообщений для user_id (до MAX_HISTORY_MESSAGES)."""
    if user_id not in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    return list(user_history[user_id])


def append_to_history(user_id: int, role: str, content: str) -> None:
    """Добавляет сообщение в историю пользователя и обрезает до MAX_HISTORY_MESSAGES."""
    if user_id not in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    user_history[user_id].append({"role": role, "content": content})


# --- Клиент PROXI (OpenAI-совместимый API) ---
openai_client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=PROXI_BASE_URL,
)

# --- Aiogram 3: бот и диспетчер ---
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
router = Router()


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    """Приветствие по команде /start."""
    await message.answer(
        "Привет! Я бот с короткой памятью: помню последние 10 сообщений нашего диалога. "
        "Просто напиши сообщение — отвечу с учётом контекста."
    )


@router.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Очистка истории диалога для этого пользователя."""
    user_id = message.from_user.id if message.from_user else 0
    if user_id in user_history:
        user_history[user_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    await message.answer("История диалога очищена. Можешь начать с новой темы.")


@router.message(F.text)
async def on_text_message(message: Message) -> None:
    """
    Обработчик текстовых сообщений.
    Берёт историю пользователя, добавляет текущее сообщение, отправляет в модель,
    отвечает пользователю и сохраняет оба сообщения в историю.
    """
    user_id = message.from_user.id if message.from_user else 0
    user_text = (message.text or "").strip()

    if not user_text:
        await message.answer("Напишите текст сообщения.")
        return

    # Собираем сообщения для модели: история + текущее сообщение пользователя
    history = get_history(user_id)
    messages_for_api: List[dict] = [
        {"role": "system", "content": "Ты полезный и дружелюбный ассистент. Отвечай кратко и по делу."}
    ]
    messages_for_api.extend(history)
    messages_for_api.append({"role": "user", "content": user_text})

    # Отправляем в PROXI API (gpt-4.1-mini)
    try:
        response = await openai_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages_for_api,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
        assistant_text = response.choices[0].message.content or ""
    except Exception as e:
        logger.exception("Ошибка PROXI API: %s", e)
        assistant_text = f"Ошибка при обращении к модели: {e}"

    # Сохраняем в историю: сообщение пользователя и ответ ассистента
    append_to_history(user_id, "user", user_text)
    append_to_history(user_id, "assistant", assistant_text)

    await message.answer(assistant_text)


async def main() -> None:
    """Запуск бота (long polling)."""
    dp.include_router(router)
    logger.info("Бот запущен (memory buffer: %s сообщений на пользователя)", MAX_HISTORY_MESSAGES)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
