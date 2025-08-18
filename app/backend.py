# app/backend.py
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from src.inference import LLMInference

# Define request schema
class PromptRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9

# Initialize FastAPI app
app = FastAPI(title="Fine-Tuned LLM API", version="1.0")

# Load model once at startup
llm = LLMInference(model_path="models/finetuned-llm")

@app.post("/generate")
def generate_text(request: PromptRequest):
    response = llm.generate(
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p
    )
    return {"response": response}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
