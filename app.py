from prediction import Prediction
from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime

class TextMessage(BaseModel):
    person_name: str 
    date: datetime
    message: str
    
class ResponseModel(BaseModel):
    person_name: str
    toxic: float 
    severe_toxic: float 
    obscene: float 
    threat: float 
    insult: float 
    identity_hate: float

app = FastAPI()

@app.post("/predict", response_model=ResponseModel)
async def get_prediction(text: TextMessage):
    predictor = Prediction(config_path="config.yaml")
    prediction = predictor.predict(text.message)
    
    toxic = prediction[0][0]['score']
    severe_toxic = prediction[0][1]['score']
    obscene = prediction[0][2]['score']
    threat = prediction[0][3]['score']
    insult = prediction[0][4]['score']
    identity_hate = prediction[0][5]['score']
    
    response = ResponseModel(
        person_name=text.person_name,
        toxic=toxic,
        severe_toxic=severe_toxic,
        obscene=obscene,
        threat=threat,
        insult=insult,
        identity_hate=identity_hate
    )
    
    return response