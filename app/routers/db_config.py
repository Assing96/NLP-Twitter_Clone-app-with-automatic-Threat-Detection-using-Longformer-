from sqlalchemy import create_engine

DATABASE = "database.db"
PATH = f"sqlite:///{DATABASE}"

connect_args = {"check_same_thread": False}
engine = create_engine(PATH, echo=True, connect_args=connect_args)