from app.routers.tweets.endpoints import tweet_router
from app.routers.prediction.endpoints import predict_router
from app.routers.users.endpoints import user_router
from app.routers.users.models import User
from app.routers.created_db import create_db_and_tables
from app.routers.tweets.endpoints import get_tweets
from app.routers.db_config import engine

from fastapi import FastAPI, Request, Depends
from fastapi.staticfiles import StaticFiles 
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware 

from sqlmodel import Session, select

from typing import Annotated 
import requests

app = FastAPI(title="NLP Threat Detection app")
app.include_router(tweet_router)
app.include_router(predict_router)
app.include_router(user_router)

origins = [
    'http://localhost:8000/',
    'http://localhost'
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

mock_user = "Hououin Kyouma"

@app.on_event("startup")
def on_startup():
    create_db_and_tables()
    
@app.get("/login")
async def login_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name='login.html',
        context={"login_api": "/user/get_user", "register_link": "register"}
    )

@app.get("/register")
async def registration_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name='register.html',
        context={"register_api": "user/register_user", "login_link": "login"}
    )

@app.get("/{username}/home")
async def home_page(request: Request, username: str):
    with Session(engine) as session:
        stmt = select(User).where(User.username == username)
        user = session.exec(stmt).all()[0]
        
    tweets = get_tweets()
    return templates.TemplateResponse(
        request=request,
        name='home.html',
        context={"tweets": tweets, 'user': user}
    )

@app.get("/{username}/account")
async def account_page(request: Request, username: str):
    with Session(engine) as session:
        stmt = select(User).where(User.username == username)
        user = session.exec(stmt).all()[0]

    return templates.TemplateResponse(
        request=request,
        name='account.html',
        context={"user": user}
    )

