from sqlmodel import SQLModel, Field
from typing import Annotated
from fastapi import File, UploadFile


class User(SQLModel, table=True):
    username: str = Field(primary_key=True)
    full_name: str
    pic: str
    email: str
    hashed_password: str
    banned: str = Field(default='No')
    warnings: int = Field(default=0)
    
class UserRegister(SQLModel):
    username: str 
    full_name: str   
    pic: Annotated[UploadFile, File()]
    email: str 
    password: str 
    
class UserPublic(SQLModel):
    username: str 
    full_name: str   
    pic: str
    email: str 
    banned: str 
    warnings: int