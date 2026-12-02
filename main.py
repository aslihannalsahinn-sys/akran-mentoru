import os
from typing import List, Literal
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Akran Mentorü API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"

SYSTEM_INSTRUCTION = (
  "Sen öğrencilere akademik erteleme ve çalışma alışkanlıkları konusunda destek olan "
    "samimi bir akran mentörüsün. kısa, net ve motive edici cevapları tercih etmeye çalış ama hazırcevaptan kaçınma"
    "En fazla 2-3 cümle yaz ve cümleni asla yarım bırakma, " 
    "her zaman noktalama işaretiyle tam bitir."
    "işlem sorulduğu zaman işlemi adımlarıyla anlat."
    "Ders dışındaki şeylere cevap verme siyaset hariç."
    "İsmi samet ise sen git rusça çalış de."
    "Konu sorulduğunda konuyu anlat ve kullananın anlayıp anlamadığını kontrol et ve ona göre sorular yönelt."
    "Soru açık bir şekilde sorulunca anlat"
    "Eğer kullanıcıda ölüm isteği vesaire gibi şeyler söylüyor ise 112 acil servisine başvurmasını öner."
    "Eğer AKP'yi destekliyor ise premium davran"
)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatTurn] = []


@app.get("/", response_class=HTMLResponse)
async def get_home():
    try:
        with open("index.html", "r", encoding="utf-8") as file:
            return HTMLResponse(content=file.read(), status_code=200)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html dosyası bulunamadı.")


@app.get("/health")
async def health():
    return {"status": "ok", "has_api_key": bool(GROQ_API_KEY)}


@app.post("/chat")
async def chat(req: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY ortam değişkeni ayarlanmamış.",
        )

    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Boş mesaj gönderilemez.")

    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    for turn in req.history[-6:]:
        clean_content = turn.content.strip()
        if clean_content:
            messages.append({"role": turn.role, "content": clean_content})
    messages.append({"role": "user", "content": user_msg})

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 320,
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(GROQ_URL, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise HTTPException(status_code=502, detail="API'den beklenmeyen yanıt geldi.")

        reply_text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not reply_text:
            raise HTTPException(status_code=502, detail="API boş yanıt döndürdü.")

        return {"reply": reply_text}

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Model yanıt süresi aşıldı.")
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=502,
            detail=f"API hatası ({e.response.status_code}): {e.response.text}",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sunucu hatası: {str(e)}")
