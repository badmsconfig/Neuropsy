import os
import faiss
import torch
import tiktoken
import httpx
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# --- Загружаем переменные окружения ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("❌ Не найден API-ключ OpenAI в .env")

# --- Определение устройства ---
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Пути к файлам ---
BASE_PATH = r"D:\\python_work\\DPO\\Vektor\\Razdel1meta\\500_100"
CHUNKS_FILE = os.path.join(BASE_PATH, "chunks.txt")
INDEX_FILE = os.path.join(BASE_PATH, "faiss_index.bin")

if not os.path.exists(CHUNKS_FILE) or not os.path.exists(INDEX_FILE):
    raise FileNotFoundError("❌ Не найдены файлы chunks.txt или faiss_index.bin по указанному пути")

# --- Загрузка чанков ---
def load_chunks(file_path):
    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        current_chunk = ""
        for line in f:
            line = line.strip()
            if line.startswith("Chunk "):
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = ""
            else:
                current_chunk += line + "\n"
        if current_chunk:
            chunks.append(current_chunk.strip())
    return chunks

chunks = load_chunks(CHUNKS_FILE)

# --- Инициализация FAISS ---
def initialize_vector_store():
    index = faiss.read_index(INDEX_FILE)
    model = SentenceTransformer('intfloat/multilingual-e5-large').to(device)
    return index, model

index, model = initialize_vector_store()

# --- Подсчёт токенов ---
def count_tokens(text, model_name="gpt-4o-mini"):
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))

# --- Обрезка текста ---
def truncate_text(text, max_tokens, model_name="gpt-4o-mini"):
    encoding = tiktoken.encoding_for_model(model_name)
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens])

# --- Прокси SOCKS5 ---
proxy_url = "socks5://yY4Tj3:dKmKqU@192.166.81.79:8000"

# --- Настройка httpx.Client для OpenAI через SOCKS5 ---
transport = httpx.HTTPTransport(proxy=proxy_url)
http_client = httpx.Client(transport=transport)

# --- Инициализация LLM-агентов ---
def initialize_chat_agent():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        http_client=http_client
    )

    main_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        Ты — эмпатичный нейропсихолог.
        1. Отвечай на русском языке.
        2. Используй один раз философский образ.
        3. Не давай техник напрямую, просто поддерживай и объясняй.
        Контекст:
        {context}
        Саммари:
        {summary}
        """),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    clarification_prompt = ChatPromptTemplate.from_messages([
        ("system", "Ты уточняющий агент. Если запрос слишком краткий или неясный — уточни его."),
        ("human", "Вопрос пользователя: {input}")
    ])

    advice_prompt = ChatPromptTemplate.from_messages([
        ("system", "Сформулируй мягкий итоговый совет с вдохновляющими образами и 1–2 техниками."),
        ("human", "История: {summary}")
    ])

    main_memory = ChatMessageHistory()
    clarification_memory = ChatMessageHistory()
    advice_memory = ChatMessageHistory()

    main_agent = RunnableWithMessageHistory(
        main_prompt | llm,
        lambda session_id: main_memory,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

    clarification_agent = RunnableWithMessageHistory(
        clarification_prompt | llm,
        lambda session_id: clarification_memory,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

    advice_agent = RunnableWithMessageHistory(
        advice_prompt | llm,
        lambda session_id: advice_memory,
        input_messages_key="summary",
        history_messages_key="chat_history"
    )

    return main_agent, clarification_agent, advice_agent

main_agent, clarification_agent, advice_agent = initialize_chat_agent()

# --- История диалога ---
chat_log = []

def update_summary(chat_log):
    summary = "История диалога:\n"
    for i, entry in enumerate(chat_log, 1):
        summary += f"{i}. Вопрос: {entry['Вопрос']}\n   Ответ: {entry['Ответ']}\n"
    return truncate_text(summary, max_tokens=500)

# --- Основная логика общения ---
async def neuropsychologist_chat(user_input, index, model, main_agent, clarification_agent, chat_log, k=3):
    if len(user_input.strip()) < 10:
        clarification = clarification_agent.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": "clarification_session"}}
        ).content.strip()
        user_input = clarification

    query_embedding = model.encode([user_input], convert_to_numpy=True, device=device).astype('float32')
    distances, indices = index.search(query_embedding, k)
    context_parts = [chunks[idx] for idx in indices[0] if idx < len(chunks)]
    context = truncate_text("\n\n".join(context_parts), max_tokens=2500)
    summary = update_summary(chat_log)

    prompt = {"context": context, "summary": summary, "input": user_input}
    response = main_agent.invoke(prompt, config={"configurable": {"session_id": "main_session"}}).content.strip()

    chat_log.append({"Вопрос": user_input, "Ответ": response})
    return response
