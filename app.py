from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional
from src.predict import predict_one,RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
import pandas as pd

app=FastAPI(title="Swiggy Care Copilot",version="1.0.0")
sessions={}
class RiskInput(BaseModel):
    customer_id:str
    order_id:str
    order_date:str
    order_hour:int
    city:str
    city_tier:str
    cuisine_category:str
    membership_level:str
    payment_mode:str
    weather:str
    items_count:int
    order_value_inr:float
    delivery_distance_km:float
    promised_eta_min:int
    actual_delivery_min:int
    restaurant_rating:float
    customer_age:float
    customer_tenure_days:int
    orders_last_90d:int
    avg_order_value_inr:float
    is_high_value_order:Optional[bool]=False
class TriageInput(BaseModel):
    text:str=Field(min_length=1,max_length=5000)
class AskInput(BaseModel):
    message:str=Field(min_length=1,max_length=5000)
    session_id:str=Field(min_length=1,max_length=128)

@app.get("/health")
def health(): return {"status":"ok","model_version":"v2"}
@app.post("/predict-risk")
def predict_risk(payload:RiskInput):
    try:
        p=predict_one(payload.model_dump())
        return {"risk_probability":p,"threshold":RISK_THRESHOLD,"flag":p>=RISK_THRESHOLD}
    except Exception as e: raise HTTPException(status_code=422,detail=str(e))
@app.post("/triage")
def triage(payload:TriageInput):
    try:
        cat,conf=classify_ticket(payload.text)
        return {"category":cat,"confidence":conf}
    except Exception as e: raise HTTPException(status_code=422,detail=str(e))
@app.post("/ask")
def ask(payload:AskInput):
    try:
        session=sessions.setdefault(payload.session_id,Memory())
        return run_agent(payload.message,session)
    except Exception as e: raise HTTPException(status_code=422,detail=str(e))

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR / "frontend" / "index.html"

@app.get("/", response_class=HTMLResponse)
def frontend():
    if not FRONTEND_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend file not found: {FRONTEND_FILE}"
        )

    return FRONTEND_FILE.read_text(encoding="utf-8")
