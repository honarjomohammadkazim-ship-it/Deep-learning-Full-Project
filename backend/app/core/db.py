"""Database tables: patients, studies (one analysis each) and an audit log."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, ForeignKey, Integer, String, Text, create_engine)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from .config import DB_URL

engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


def now():
    return datetime.now(timezone.utc)


class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True)
    mrn = Column(String(64), unique=True, nullable=False)        # hospital record number or study code
    display_name = Column(String(128), default="")
    sex = Column(String(8), default="")
    birth_year = Column(Integer, nullable=True)
    notes = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=now)
    studies = relationship("Study", back_populates="patient", cascade="all, delete-orphan")


class Study(Base):
    __tablename__ = "studies"
    id = Column(Integer, primary_key=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=True)
    modality = Column(String(16), nullable=False)                 # ECG, CXR, CT, VITALS
    status = Column(String(16), default="queued")                 # queued, running, done, failed
    input_name = Column(String(256), default="")
    summary = Column(JSON, default=dict)
    error = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=now)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    review_status = Column(String(16), default="pending")         # pending, confirmed, corrected
    review_note = Column(Text, default="")
    reviewer = Column(String(128), default="")
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    flagged = Column(Boolean, default=False)                      # any finding needing attention
    patient = relationship("Patient", back_populates="studies")


class AuditEvent(Base):
    __tablename__ = "audit"
    id = Column(Integer, primary_key=True)
    at = Column(DateTime(timezone=True), default=now)
    action = Column(String(64))
    patient_id = Column(Integer, nullable=True)
    study_id = Column(Integer, nullable=True)
    detail = Column(Text, default="")


def init_db():
    Base.metadata.create_all(engine)


def get_session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def audit(session, action: str, detail: str = "", patient_id=None, study_id=None):
    session.add(AuditEvent(action=action, detail=detail, patient_id=patient_id, study_id=study_id))
    session.commit()
