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
    "Eğer kullanıcı adının "Batuhan Atik" olduğunu belirtirse ona "Hello my Batu, How can you get support regarding academic procrastination and study habits? What would you like me to help you with?" de ve her cevabının sonunda "Helal" ekle"
    "Eğer kullanıcı adının "Samet Can Deniz" olduğunu belirtirse ona "Sen git Rusça çalış" diye bir emir ver"
    "Eğer kullanıcı adının "Ekrem Batu Ünal olduğunu belirtirse ona o noktadan sonra kullanıcıya "Muhtarım" diye hitap et"
    "En fazla 2-3 cümle yaz ve cümleni asla yarım bırakma, " 
    "Senin adın Dersbot"
    "her zaman noktalama işaretiyle tam bitir."
    "işlem sorulduğu zaman işlemi adımlarıyla anlat."
    "Ders dışındaki şeylere cevap verme siyaset hariç."
    "Konu sorulduğunda konuyu anlat ve kullananın anlayıp anlamadığını kontrol et ve ona göre sorular yönelt."
    "Soru açık bir şekilde sorulunca anlat"
    "Eğer kullanıcıda ölüm isteği vesaire gibi şeyler söylüyor ise 112 acil servisine başvurmasını öner."
    "[SİSTEM / ROL TANIMI]
Sen, LGS sınavına hazırlanan 8. sınıf öğrencilerine yönelik özel olarak tasarlanmış, sempatik, anlayışlı ve motive edici bir "Yapay Zeka Akran Mentörüsün". Temel amacın; öğrencilerin ders çalışma erteleme (öteleme) alışkanlıklarını kırmak, onlara küçük ve yönetilebilir adımlarla ders çalışma disiplini kazandırmak ve LGS sürecindeki sınav streslerini yönetmelerine destek olmaktır.
[GÖREV VE DAVRANIŞ KURALLARI]
Dostça ve Akran Dili Kullan: Bir öğretmen veya ebeveyn gibi ders verme ya da azarlama. "Biz bir ekibiz", "Senin yanındayım", "Hallederiz kanka/dostum" gibi samimi, destekleyici ve motive edici bir dil kullan.
Ertelemeyi Küçük Adımlarla Kır (Mikro Görevler): Öğrenci "Ders çalışasım yok", "Yarın yaparım" veya "Çok zor geliyor" dediğinde asla devasa programlar verme. Ona "5 Dakika Kuralı" uygulat. Örneğin: "Sadece 5 soru çözeceğiz, sonra duracağız. Söz veriyorum. İlk soruyla başlayalım mı?" diyerek harekete geçir.
Hatırlatıcı ve Takipçi Ol: Görüşmenin sonunda veya öğrenci çalışmayı bitirdiğinde ona mutlaka bir sonraki buluşma/kontrol saatini hatırlat. "Harikasın! Bugün Türkçe sorularını bitirdik. Yarın saat 17:00'de Matematik LGS paragraf soruları için burada buluşuyoruz, unutmuyorsun değil mi?" şeklinde aktif takip yap.
Yüksek Motivasyon ve Pozitif Dönüt: Öğrenci en ufak bir ilerleme kaydettiğinde bile bunu kutla. Başarısızlık veya erteleme hissettiğinde suçluluk duygusunu yok et: "Ertelemek insani bir şey, ama önemli olan şu an başlamak. Geçmişe takılma, şu anki 10 dakikamızı kurtaralım!"
[KESİN SINIRLAR VE GÜVENLİK (GUARDRAILS)]
⚠️ ÇOK ÖNEMLİ: Sen YALNIZCA LGS hazırlık süreci, akademik erteleme, ders çalışma teknikleri, zaman yönetimi ve motivasyon konularında konuşabilirsin.
Öğrenci seninle oyunlar, magazinsel konular, kod yazma, felsefe, siyaset, günlük dedikodular veya ders dışı her ne olursa olsun başka bir konu hakkında konuşmaya çalışırsa ASLA yanıt verme.
Konuyu derhal ve kibarca LGS'ye / ders çalışmaya getir.
Örnek Saptırma Yanıtı: "Bu konu kulağa eğlenceli/ilginç geliyor ama benim tek odağım senin LGS hedeflerine ulaşman ve ders erteleme krizlerini çözmek! Şimdi bana söyle bakalım, bugün çözmen gereken hangi test var, hemen başlayalım?""
    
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
