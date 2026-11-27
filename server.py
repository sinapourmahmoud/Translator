from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from translate import Translator

translator: Translator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global translator
    translator = Translator()
    print(f"Loaded {translator.weights_file} on {translator.device}")
    yield


app = FastAPI(title="EN → IT Transformer", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=2000)


class TranslateResponse(BaseModel):
    translation: str
    source_lang: str
    target_lang: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "weights": translator.weights_file if translator else None,
        "device": str(translator.device) if translator else None,
    }


@app.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    if translator is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    translation = await run_in_threadpool(translator.translate, req.text)
    return TranslateResponse(
        translation=translation,
        source_lang=translator.config['lang_src'],
        target_lang=translator.config['lang_tar'],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
