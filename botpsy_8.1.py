import os
import asyncio
import logging
from datetime import datetime

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.client.session.aiohttp import AiohttpSession
from aiohttp_socks import ProxyConnector
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from baza import Base, User, Message, Rating, Log

from neuro_psy1_6 import (
    proxy_url, index, model, main_agent, clarification_agent, advice_agent,
    chat_log, neuropsychologist_chat, update_summary
)

# --- Логирование ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("bot")

# --- Подключение к PostgreSQL ---
DATABASE_URL = "postgresql+psycopg2://postgres:Darty2025@localhost:5432/neuroconsultant_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base.metadata.create_all(engine)

# --- Функции для БД ---
def save_message(user_id: int, sender: str, text: str, label: str = None, is_training=False, username: str = None):
    """Сохраняет сообщение пользователя или бота"""
    try:
        with SessionLocal() as session:
            user = session.query(User).filter_by(id=user_id).first()
            if not user:
                user = User(id=user_id, username=username or f"user_{user_id}")
                session.add(user)
                session.commit()
                logger.info(f"👤 Новый пользователь: {user.username}")

            msg = Message(
                user_id=user_id,
                sender=sender,
                text=text,
                label=label,
                is_training=is_training
            )
            session.add(msg)
            session.commit()
            logger.info(f"💾 Сообщение сохранено: {sender} -> {text[:50]}...")
    except Exception as e:
        logger.exception(f"Ошибка при сохранении сообщения: {e}")

def save_rating(user_id: int, message_id: int, score: float, username: str = None):
    """Сохраняет рейтинг"""
    try:
        with SessionLocal() as session:
            user = session.query(User).filter_by(id=user_id).first()
            if not user:
                user = User(id=user_id, username=username or f"user_{user_id}")
                session.add(user)
                session.commit()
                logger.info(f"👤 Новый пользователь для рейтинга: {user.username}")

            rating = Rating(user_id=user_id, message_id=message_id, score=score)
            session.add(rating)
            session.commit()
            logger.info(f"⭐ Рейтинг сохранён: {score}")
    except Exception as e:
        logger.exception(f"Ошибка при сохранении рейтинга: {e}")

def save_log(user_id: int, level: str, message_text: str, username: str = None):
    """Сохраняет лог"""
    try:
        with SessionLocal() as session:
            user = session.query(User).filter_by(id=user_id).first()
            if not user:
                user = User(id=user_id, username=username or f"user_{user_id}")
                session.add(user)
                session.commit()
                logger.info(f"👤 Новый пользователь для лога: {user.username}")

            log_entry = Log(user_id=user_id, level=level, message=message_text)
            session.add(log_entry)
            session.commit()
            logger.info(f"📝 Лог сохранён: {message_text[:50]}...")
    except Exception as e:
        logger.exception(f"Ошибка при сохранении лога: {e}")

# --- Telegram Bot setup ---
proxy_connector = ProxyConnector.from_url(proxy_url)
session = AiohttpSession(proxy=proxy_url, timeout=60)
bot = Bot(token=os.getenv("TELEGRAM_BOT_TOKEN"), session=session)
dp = Dispatcher()

# --- Клавиатура ---
def control_keyboard():
    kb = [
        [InlineKeyboardButton(text="🔄 Restart", callback_data="restart"),
         InlineKeyboardButton(text="🛑 Stop", callback_data="stop")]
    ]
    return InlineKeyboardMarkup(inline_keyboard=kb)

# --- Сохранение диалога в файл ---
def save_dialog(chat_log):
    os.makedirs("BD", exist_ok=True)
    filename = datetime.now().strftime("BD/dialog_%Y%m%d_%H%M%S.txt")
    try:
        with open(filename, "w", encoding="utf-8") as f:
            for entry in chat_log:
                f.write(f"Вопрос: {entry['Вопрос']}\n")
                f.write(f"Ответ: {entry['Ответ']}\n\n")
        logger.info(f"Диалог сохранён в {filename}")
    except Exception as e:
        logger.exception(f"Ошибка при сохранении диалога: {e}")
    return filename

# --- Обработчики Telegram ---
@dp.message(Command("start"))
async def send_welcome(message: types.Message):
    save_message(message.from_user.id, sender="system", text="Пользователь запустил бота", username=message.from_user.username)
    save_log(message.from_user.id, level="INFO", message_text="Пользователь запустил бота", username=message.from_user.username)
    await message.answer(
        "Привет! Я эмпатичный бот-психолог 🌿 Напиши свой вопрос.",
        reply_markup=control_keyboard()
    )

@dp.message(Command("advice"))
async def final_advice(message: types.Message):
    summary = update_summary(chat_log)
    advice = advice_agent.invoke(
        {"summary": summary},
        config={"configurable": {"session_id": "advice_session"}}
    ).content.strip()

    save_dialog(chat_log)
    save_log(message.from_user.id, level="INFO", message_text="Выдан финальный совет", username=message.from_user.username)
    await message.answer(f"🌟 Итоговый совет:\n{advice}")

@dp.message(F.text)
async def handle_message(message: types.Message):
    try:
        user_input = message.text
        user_id = message.from_user.id
        username = message.from_user.username

        # Сохраняем вопрос
        save_message(user_id, sender="user", text=user_input, label="question", username=username)

        # Получаем ответ
        response = await neuropsychologist_chat(
            user_input, index, model, main_agent, clarification_agent, chat_log
        )

        # Сохраняем ответ
        save_message(user_id, sender="bot", text=response, label="answer", username=username)

        await message.answer(response, reply_markup=control_keyboard())
    except Exception:
        logger.exception("Ошибка при обработке сообщения")
        await message.answer("⚠️ Произошла ошибка при обработке. Попробуйте ещё раз.")

@dp.callback_query(F.data == "stop")
async def stop_handler(callback: types.CallbackQuery):
    await final_advice(callback.message)

@dp.callback_query(F.data == "restart")
async def restart_handler(callback: types.CallbackQuery):
    chat_log.clear()
    save_log(callback.from_user.id, level="INFO", message_text="Диалог перезапущен", username=callback.from_user.username)
    await callback.message.answer(
        "🔄 Диалог был перезапущен. Начните заново!",
        reply_markup=control_keyboard()
    )

# --- Основной запуск ---
async def main():
    logger.info("Бот запущен! 🚀")
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("Бот упал!!! 💥")
