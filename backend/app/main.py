from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.routes.analyze import router

app = FastAPI(title="Fake News Detector API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(router, prefix="/api")

@app.get("/")
def root():
    return {"status": "running", "model": "RoBERTa Combined", "docs": "/docs"}