import asyncio
import json
import base64
import io
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import whisper
import edge_tts
from mistralai import Mistral
import soundfile as sf
import numpy as np

app = FastAPI()

# Initialisation des modèles
print("Chargement du modèle Whisper...")
whisper_model = whisper.load_model("base")
print("Modèle Whisper chargé ✓")

# Configuration Mistral (API gratuite)
mistral_api_key = "YOUR_MISTRAL_API_KEY"  # À remplacer
mistral_client = Mistral(api_key=mistral_api_key)

# Configuration TTS
TTS_VOICE = "fr-FR-DeniseNeural"

async def transcribe_audio(audio_data: bytes) -> str:
    """Convertit l'audio en texte avec Whisper"""
    try:
        # Convertir bytes en array numpy
        audio_array, sample_rate = sf.read(io.BytesIO(audio_data))
        
        # Whisper attend du float32
        if audio_array.dtype != np.float32:
            audio_array = audio_array.astype(np.float32)
        
        # Transcription
        result = whisper_model.transcribe(audio_array, language="fr")
        return result["text"]
    except Exception as e:
        print(f"Erreur transcription: {e}")
        return ""

async def generate_response(text: str) -> str:
    """Génère une réponse avec Mistral AI"""
    try:
        response = mistral_client.chat.complete(
            model="mistral-small-latest",
            messages=[
                {"role": "system", "content": "Tu es un assistant téléphonique professionnel et courtois. Réponds de manière concise et claire."},
                {"role": "user", "content": text}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Erreur Mistral: {e}")
        return "Désolé, je n'ai pas compris. Pouvez-vous répéter ?"

async def text_to_speech(text: str) -> bytes:
    """Convertit le texte en audio avec Edge TTS"""
    try:
        communicate = edge_tts.Communicate(text, TTS_VOICE)
        audio_data = b""
        
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        
        return audio_data
    except Exception as e:
        print(f"Erreur TTS: {e}")
        return b""

@app.get("/")
async def get():
    """Page de test simple"""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Phone Assistant - Test</title>
    </head>
    <body>
        <h1>🤖 AI Phone Assistant</h1>
        <p>WebSocket Endpoint: <code>ws://YOUR_URL/ws</code></p>
        <p>Status: ✅ Serveur actif</p>
    </body>
    </html>
    """
    return HTMLResponse(content=html)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Endpoint WebSocket pour Yestar"""
    await websocket.accept()
    print("✓ Connexion WebSocket établie")
    
    try:
        while True:
            # Réception de l'audio depuis Yestar
            data = await websocket.receive_bytes()
            print(f"📥 Audio reçu: {len(data)} bytes")
            
            # 1. STT - Transcription
            text = await transcribe_audio(data)
            print(f"🎤 Transcription: {text}")
            
            if text.strip():
                # 2. AI - Génération de réponse
                response_text = await generate_response(text)
                print(f"🤖 Réponse IA: {response_text}")
                
                # 3. TTS - Synthèse vocale
                audio_response = await text_to_speech(response_text)
                print(f"🔊 Audio généré: {len(audio_response)} bytes")
                
                # Envoi de l'audio vers Yestar
                await websocket.send_bytes(audio_response)
                print("📤 Audio envoyé")
            
    except WebSocketDisconnect:
        print("❌ Connexion WebSocket fermée")
    except Exception as e:
        print(f"❌ Erreur: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
