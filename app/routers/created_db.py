from sqlalchemy import create_engine
from app.routers.db_config import engine
from app.routers.tweets.models import Tweet
from app.routers.users.models import User

def create_db_and_tables():
    Tweet.metadata.create_all(engine)
    User.metadata.create_all(engine)
