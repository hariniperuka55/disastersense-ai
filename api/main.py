from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "DisasterSense AI is running"}