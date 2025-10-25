from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, BigInteger, String, Text, DateTime, Boolean, ForeignKey, Float
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()

# --- Таблица пользователей ---
class User(Base):
    __tablename__ = "users"

    id = Column(BigInteger, primary_key=True)  # <-- заменено с Integer
    username = Column(String(100), nullable=False)
    email = Column(String(120), unique=True, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    messages = relationship("Message", back_populates="user", cascade="all, delete")
    ratings = relationship("Rating", back_populates="user", cascade="all, delete")
    logs = relationship("Log", back_populates="user", cascade="all, delete")

# --- Таблица сообщений ---
class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True)
    user_id = Column(BigInteger, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    sender = Column(String(20), nullable=False)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    label = Column(String(50), nullable=True)
    is_training = Column(Boolean, default=False)

    user = relationship("User", back_populates="messages")
    ratings = relationship("Rating", back_populates="message", cascade="all, delete")

# --- Таблица оценок ---
class Rating(Base):
    __tablename__ = "ratings"

    id = Column(Integer, primary_key=True)
    user_id = Column(BigInteger, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False)
    score = Column(Float, nullable=False)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="ratings")
    message = relationship("Message", back_populates="ratings")

# --- Таблица логов ---
class Log(Base):
    __tablename__ = "logs"

    id = Column(Integer, primary_key=True)
    level = Column(String(20), nullable=False)
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    user_id = Column(BigInteger, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)

    user = relationship("User", back_populates="logs")

# --- Подключение ---
DATABASE_URL = "postgresql+psycopg2://postgres:Darty2025@localhost:5432/neuroconsultant_db"
engine = create_engine(DATABASE_URL, echo=False)

Base.metadata.create_all(engine)

SessionLocal = sessionmaker(bind=engine)
session = SessionLocal()
