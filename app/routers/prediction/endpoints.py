from fastapi import APIRouter
from app.routers.tweets.models import ResponseModel, Tweet
from ml_pipeline.prediction import Prediction

predict_router = APIRouter(prefix="/predict")

@predict_router.post("/check_toxicity", response_model=ResponseModel)
async def get_prediction(tweet: Tweet):
    predictor = Prediction(config_path="D:\Threat-Detection-master\ml_pipeline\config.yaml")
    prediction = predictor.predict(tweet.text)
    
    toxic = prediction[0][0]['score']
    severe_toxic = prediction[0][1]['score']
    obscene = prediction[0][2]['score']
    threat = prediction[0][3]['score']
    insult = prediction[0][4]['score']
    identity_hate = prediction[0][5]['score']
    
    if (toxic > 0.5 or severe_toxic > 0.5 or obscene > 0.5 or 
        threat > 0.5 or insult > 0.5 or identity_hate > 0.5):
        
        reason = []
        start = "This post is rejected because it contains the following violations: "
        if toxic > 0.5:
            reason.append("toxic content")
        if severe_toxic > 0.5:
            reason.append("severe toxicity")
        if obscene > 0.5:
            reason.append("obscene content")
        if threat > 0.5:
            reason.append("threatening language")
        if insult > 0.5:
            reason.append("insulting language")
        if identity_hate > 0.5:
            reason.append("identity hate speech")

        if len(reason) == 1:
            reject_reason = start + reason[0] + "."
        else:
            reject_reason = start + ", ".join(reason) + "."
            
        return ResponseModel(
            toxic=toxic,
            severe_toxic=severe_toxic,
            obscene=obscene,
            threat=threat,
            insult=insult,
            identity_hate=identity_hate,
            status="Rejected",
            reason=reject_reason  # Join the reasons into a single string
        )

    # If no scores are above 0.5, return the scores with a success status
    return ResponseModel(
        toxic=toxic,
        severe_toxic=severe_toxic,
        obscene=obscene,
        threat=threat,
        insult=insult,
        identity_hate=identity_hate,
        status="Approved",
        reason="No Reason"
    )