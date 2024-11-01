from ml_pipeline.prediction import Prediction
from pydantic import BaseModel
from datetime import datetime

from app.routers.tweets.endpoints import tweet_router
from app.routers.prediction.endpoints import predict_router
from app.routers.tweets.init_db import create_db_and_tables
from app.routers.tweets.endpoints import get_tweets

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles 
from fastapi.templating import Jinja2Templates

app = FastAPI(title="NLP Threat Detection app")
app.include_router(tweet_router)
app.include_router(predict_router)
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

mock_user = "Hououin Kyouma"

@app.on_event("startup")
def on_startup():
    create_db_and_tables()

@app.get("/home")
async def home_page(request: Request):
    tweets = get_tweets()
    return templates.TemplateResponse(
        request=request,
        name='home.html',
        context={"tweets": tweets, 'default_user': mock_user}
    )
    

