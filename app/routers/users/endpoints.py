from app.routers.db_config import engine
from app.routers.users.models import User, UserRegister, UserPublic

from fastapi import APIRouter, Request, HTTPException, Depends, Form, File, UploadFile
from fastapi.security import OAuth2PasswordRequestForm

from sqlmodel import select, Session
from typing import Annotated
import hashlib
import os
import shutil

user_router = APIRouter(prefix="/user")

def hash_password(password: str) -> str:
    salt = b'thisismydefaultsalt'
    password_salt_combo = password.encode('utf-8') + salt
    hashed = hashlib.pbkdf2_hmac('sha256', password_salt_combo, salt, 100000)
    return hashed.hex()


@user_router.post("/get_user")
async def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]):
    with Session(engine) as session:
        statement = select(User).where(User.username == form_data.username)
        results = session.exec(statement).all()
        if results:
            user = results[0]
        else:
            raise HTTPException(status_code=400, detail="Incorrect username")
        
        verified_user = user
        hashed_password = hash_password(form_data.password)
        if not hashed_password == verified_user.hashed_password:
            raise HTTPException(status_code=400, detail="Incorrect password")

        public_user = UserPublic(
            username=verified_user.username, 
            full_name=verified_user.full_name,
            pic=verified_user.pic,
            email=verified_user.email,
            warnings=verified_user.warnings,
            banned=verified_user.banned,
        )
        
    return {"access_token": public_user.username, "token_type": "bearer"}
        
@user_router.post("/register_user")
async def register(register_form: Annotated[UserRegister, Form()]):
    username = register_form.username 
    full_name = register_form.full_name
    password = register_form.password 
    email = register_form.email 
    hashed_password = hash_password(password)
    pic = register_form.pic
    
    directory = f"static/{username}"
    os.makedirs(directory, exist_ok=True)
    image_url = f"/static/{username}/{pic.filename}"
    
    with open(f"{directory}/{pic.filename}", "wb") as buffer:
        shutil.copyfileobj(pic.file, buffer)
    
    with Session(engine) as session:
        statement = select(User).where(User.username == username)
        results = session.exec(statement).all()
        if results:
            raise HTTPException(status_code=400, detail="User already exists")
        
        new_user = User(
            username=username,
            full_name=full_name,
            pic=image_url,
            email=email,
            hashed_password=hashed_password,
        )
        session.add(new_user)
        session.commit()
        
    return {"detail": "succes"}

@user_router.put("/{username}/update_warning_ban")
async def update_warnings_ban(request: Request, username: str):
    with Session(engine) as session:
        stmt = select(User).where(User.username == username)
        user = session.exec(stmt).first()
        user.warnings += 1 
        if user.warnings > 3:
            user.banned = 'Yes'
        session.add(user)
        session.commit()
    
    return {"detail": "User updated"}