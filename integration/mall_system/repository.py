"""Small database repository helpers used by API routes and maintenance tasks."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from .database import PredictionRun

def create_run(db: Session, *, model_key: str, status: str, input_data: dict, result_data: dict, error: str | None = None) -> PredictionRun:
    row=PredictionRun(model_key=model_key,status=status,input_data=input_data,result_data=result_data,error=error)
    db.add(row); db.flush(); return row

def get_run(db: Session, run_id: int) -> PredictionRun | None:
    return db.get(PredictionRun,run_id)

def list_runs(db: Session, *, model_key: str | None = None, limit: int = 100) -> list[PredictionRun]:
    query=select(PredictionRun).order_by(PredictionRun.created_at.desc()).limit(max(1,min(limit,200)))
    if model_key: query=select(PredictionRun).where(PredictionRun.model_key==model_key).order_by(PredictionRun.created_at.desc()).limit(max(1,min(limit,200)))
    return list(db.scalars(query).all())

def update_run_status(db: Session, run_id: int, *, status: str, error: str | None = None) -> PredictionRun | None:
    row=db.get(PredictionRun,run_id)
    if row is None: return None
    row.status=status; row.error=error; db.flush(); return row

def delete_run(db: Session, run_id: int) -> bool:
    row=db.get(PredictionRun,run_id)
    if row is None: return False
    db.delete(row); db.flush(); return True
