from sqlalchemy import create_engine
from app.routers.tweets.models import Tweet
from app.routers.tweets.config import engine

def create_db_and_tables():
    Tweet.metadata.create_all(engine)
