from sqlmodel import select, Session
from fastapi import APIRouter, Request
from app.routers.tweets.models import Tweet
from app.routers.db_config import engine
from fastapi.responses import HTMLResponse
from datetime import datetime
from typing import List
from app.routers.users.models import User

tweet_router = APIRouter(prefix="/tweets")

def get_tweets():
    with Session(engine) as session:
        tweets = session.exec(select(Tweet, User).join(User).order_by(Tweet.date.desc())).all()
    return tweets

def get_tweets_by_user(username: str):
    with Session(engine) as session:
        stmt = select(Tweet, User).join(User).where(Tweet.user == username).order_by(Tweet.date.desc()).all()
        tweets = session.exec(stmt)
    return tweets

@tweet_router.post("/{username}/submit_tweet")
async def create_tweet(tweet: Tweet, username: str):
    with Session(engine) as session:
        tweet = Tweet(text=tweet.text, date=datetime.now(), user=username)
        session.add(tweet)
        session.commit()
        return {"status": "success"}

@tweet_router.get("/get_tweets", response_model=List[Tweet])
async def read_tweets(request: Request):
    return get_tweets()

@tweet_router.get("/{username}/get_tweets", response_model=List[Tweet])
async def read_tweets_by_user(request: Request, username: str):
    return get_tweets_by_user(username=username)