from fastapi import FastAPI
from bot import get_response

app = FastAPI()

app = FastAPI()

@app.post("/chat")
def chat(message: str):

    return get_response(message)