import io
import os
import numpy as np
import soundfile as sf
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI()

# 1. Build the exact U-Net architecture in code
def build_unet_denoiser(input_shape=(256, 256, 1)):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.BatchNormalization()(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Bottleneck
    b = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    b = layers.BatchNormalization()(b)

    # Decoder
    u3 = layers.UpSampling2D((2, 2))(b)
    u3 = layers.Concatenate()([u3, c3])
    c4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u3)

    u2 = layers.UpSampling2D((2, 2))(c4)
    u2 = layers.Concatenate()([u2, c2])
    c5 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u2)

    u1 = layers.UpSampling2D((2, 2))(c5)
    u1 = layers.Concatenate()([u1, c1])
    c6 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u1)

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid', padding='same')(c6)
    return models.Model(inputs, outputs)

# 2. Initialize model and load numerical weights only
model = build_unet_denoiser()
model.load_weights("model.weights.h5")

API_SECRET = os.environ.get("API_SECRET", "your-secret-key")
SR = 16000
N_FFT = 512
HOP_LENGTH = 128

def denoise_audio(audio_bytes: bytes) -> io.BytesIO:
    audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)
    
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)
    
    mag_256 = mag[:256, :]
    log_mag = np.log1p(mag_256)
    
    orig_frames = log_mag.shape[1]
    pad_frames = (256 - (orig_frames % 256)) % 256
    log_mag_padded = np.pad(log_mag, ((0, 0), (0, pad_frames)), mode='constant')
    
    num_chunks = log_mag_padded.shape[1] // 256
    clean_mag_chunks = []
    
    for i in range(num_chunks):
        chunk = log_mag_padded[:, i*256 : (i+1)*256]
        inp = np.transpose(chunk, (1, 0))[np.newaxis, ..., np.newaxis]
        
        mask = model.predict(inp, verbose=0)[0, ..., 0]
        mask = np.transpose(mask, (1, 0))
        
        orig_chunk_mag = (
            mag_256[:, i*256 : (i+1)*256]
            if i < num_chunks - 1
            else np.pad(mag_256[:, i*256:], ((0, 0), (0, pad_frames)))
        )
        clean_mag_chunks.append(orig_chunk_mag * mask)
        
    clean_mag_256 = np.concatenate(clean_mag_chunks, axis=1)[:, :orig_frames]
    clean_mag_full = np.vstack([clean_mag_256, np.zeros((1, orig_frames))])
    
    clean_stft = clean_mag_full * np.exp(1j * phase)
    clean_audio = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=len(audio))
    
    output_buffer = io.BytesIO()
    sf.write(output_buffer, clean_audio, SR, format='WAV')
    output_buffer.seek(0)
    return output_buffer

@app.get("/")
def health_check():
    return {"status": "Denoiser API is running"}

@app.post("/denoise")
async def process_audio(
    file: UploadFile = File(...),
    x_api_key: str = Header(None)
):
    if x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
        
    audio_bytes = await file.read()
    cleaned_wav = denoise_audio(audio_bytes)
    
    return StreamingResponse(
        cleaned_wav,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=cleaned_audio.wav"}
    )
