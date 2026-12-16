"""Initialize the configured SQLAlchemy database and print created table names."""
from mall_system.database import Base, init_db

if __name__ == "__main__":
    init_db()
    print("Initialized database tables:", ", ".join(sorted(Base.metadata.tables)))
