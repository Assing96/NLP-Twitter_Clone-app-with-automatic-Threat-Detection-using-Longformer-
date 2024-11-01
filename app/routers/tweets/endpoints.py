from sqlmodel import select, Session
from fastapi import APIRouter, Request
from app.routers.tweets.models import Tweet
from app.routers.tweets.config import engine
from fastapi.responses import HTMLResponse
from datetime import datetime
from typing import List

tweet_router = APIRouter(prefix="/tweets")

def get_tweets():
    with Session(engine) as session:
        tweets = session.exec(select(Tweet).order_by(Tweet.date.desc())).all()
    return tweets

@tweet_router.post("/submit_tweet")
async def create_tweet(tweet: Tweet):
    with Session(engine) as session:
        tweet = Tweet(text=tweet.text, date=datetime.now())
        session.add(tweet)
        session.commit()
        return {"status": "success"}

@tweet_router.get("/get_tweets", response_model=List[Tweet])
async def read_tweets(request: Request):
    return get_tweets()