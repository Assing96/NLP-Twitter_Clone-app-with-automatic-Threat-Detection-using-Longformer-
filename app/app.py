from app.routers.tweets.endpoints import tweet_router
from app.routers.prediction.endpoints import predict_router
from app.routers.users.endpoints import user_router
from app.routers.users.models import User
from app.routers.created_db import create_db_and_tables
from app.routers.tweets.endpoints import get_tweets
from app.routers.db_config import engine

from fastapi import FastAPI, Request, Depends, HTTPException, status, Cookie
from fastapi.staticfiles import StaticFiles 
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware 

from sqlmodel import Session, select

from typing import Annotated 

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

@app.on_event("startup")
def on_startup():
    create_db_and_tables()
    
@app.get("/login")
async def login_page(request: Request, access_token: Annotated[str | None, Cookie()] = None):
    if access_token is not None:
        return RedirectResponse(
            url=f"/{access_token}/home"
        )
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

async def get_current_user(username: str):
    with Session(engine) as session:
        stmt = select(User).where(User.username == username)
        user = session.exec(stmt).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user

@app.get("/{username}/home")
async def home_page(request: Request, username: str, access_token: Annotated[str | None, Cookie()] = None):
    current_user = await get_current_user(username)
    if current_user.username != access_token:
       return RedirectResponse(
            url="http://localhost:8000/login",
            status_code=302
       )
    tweets = get_tweets()
    return templates.TemplateResponse(
        request=request,
        name='home.html',
        context={"tweets": tweets, 'user': current_user}
    )

@app.get("/{username}/account")
async def account_page(request: Request, username: str, access_token: Annotated[str | None, Cookie()] = None):
    current_user = await get_current_user(username)
    if current_user.username != access_token:
         return RedirectResponse(
            url="http://localhost:8000/login",
            status_code=302
       )

    return templates.TemplateResponse(
        request=request,
        name='account.html',
        context={"user": current_user}
    )

