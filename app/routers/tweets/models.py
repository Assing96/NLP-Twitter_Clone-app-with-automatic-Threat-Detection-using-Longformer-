import sqlite3
from sqlmodel import SQLModel, Field
from datetime import datetime

class Tweet(SQLModel, table=True):
    id: int = Field(alias='id', primary_key=True)
    name: str = Field(default='Hououin Kyouma')
    date: datetime
    text: str
    
    def format_date(self) -> str:
        return self.date.strftime("%Y-%m-%d %H:%M:%S")

class ResponseModel(SQLModel):
    toxic: float 
    severe_toxic: float 
    obscene: float 
    threat: float 
    insult: float 
    identity_hate: float
    status: str = None
    reason: str = None

