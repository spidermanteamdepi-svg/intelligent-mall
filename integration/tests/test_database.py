"""SQLite schema, repository CRUD, relationship and persistence checks."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mall_system.database import Base, FireEvent, PredictionRun
from mall_system.repository import create_run, delete_run, get_run, list_runs, update_run_status

class DatabaseTests(unittest.TestCase):
    def setUp(self):
        handle,self.db_path=tempfile.mkstemp(suffix=".sqlite3"); os.close(handle)
        self.engine=create_engine(f"sqlite:///{self.db_path}")
        @event.listens_for(self.engine,"connect")
        def fk(connection,_):
            cur=connection.cursor(); cur.execute("PRAGMA foreign_keys=ON"); cur.close()
        Base.metadata.create_all(self.engine)
        self.Session=sessionmaker(bind=self.engine,expire_on_commit=False)

    def tearDown(self):
        self.engine.dispose(); Path(self.db_path).unlink(missing_ok=True)

    def test_run_crud_typed_child_and_restart_persistence(self):
        with self.Session() as db:
            row=create_run(db,model_key="fire_smoke",status="success",input_data={"asset_id":"cam-1"},result_data={"predicted_class":"safe"})
            db.add(FireEvent(run_id=row.id,label="safe",confidence=.99,probabilities={"safe":.99})); db.commit(); run_id=row.id
            self.assertEqual(get_run(db,run_id).result_data["predicted_class"],"safe")
            self.assertEqual(len(list_runs(db,model_key="fire_smoke")),1)
            self.assertEqual(update_run_status(db,run_id,status="error",error="test update").status,"error")
            db.commit()
        # New session simulates a service restart and reads the persistent record.
        with self.Session() as db:
            self.assertEqual(get_run(db,run_id).error,"test update")
            self.assertTrue(delete_run(db,run_id)); db.commit()
            self.assertIsNone(get_run(db,run_id))
            self.assertIsNone(db.scalar(select(FireEvent).where(FireEvent.run_id==run_id)))

if __name__=="__main__": unittest.main(verbosity=2)
