from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel, Field
import tempfile
import os

from app import robomunch_chat, generate_image, image_to_base64, get_asr_pipeline

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    history: list = Field(default_factory=list)


class ImageRequest(BaseModel):
    prompt: str


@app.get("/")
def home():
    return {"status": "RoboMunch Local Backend is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    new_history, _ = robomunch_chat(request.message, request.history)

    bot_reply = ""
    if len(new_history) > 0 and new_history[-1]["role"] == "assistant":
        bot_reply = new_history[-1]["content"]

    return {
        "reply": bot_reply,
        "history": new_history
    }


@app.post("/generate-image")
def create_image(request: ImageRequest):
    image_path, status = generate_image(request.prompt)

    if image_path is None:
        return {
            "success": False,
            "status": status,
            "image_path": None,
            "image_base64": None
        }

    image_base64 = image_to_base64(image_path)

    return {
        "success": True,
        "status": status,
        "image_path": image_path,
        "image_base64": image_base64
    }


@app.post("/speech-to-text")
async def speech_to_text(file: UploadFile = File(...)):
    temp_path = None

    try:
        suffix = os.path.splitext(file.filename)[1]
        if not suffix:
            suffix = ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        asr = get_asr_pipeline()
        result = asr(temp_path)

        if isinstance(result, dict):
            text = result.get("text", "").strip()
        else:
            text = str(result).strip()

        return {
            "success": True,
            "text": text
        }

    except Exception as e:
        print("Speech-to-text failed:", e)
        return {
            "success": False,
            "text": "",
            "error": "Speech-to-text failed. Check terminal log."
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
