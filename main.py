{\rtf1\ansi\ansicpg1252\cocoartf2709
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 import io\
import os\
import numpy as np\
import soundfile as sf\
import librosa\
import tensorflow as tf\
from fastapi import FastAPI, File, UploadFile, Header, HTTPException\
from fastapi.responses import StreamingResponse\
\
app = FastAPI()\
\
# Load trained model once on startup\
MODEL_PATH = "unet_denoiser.keras"\
model = tf.keras.models.load_model(MODEL_PATH)\
\
API_SECRET = os.environ.get("API_SECRET", "your-secret-key")\
SR = 16000\
N_FFT = 512\
HOP_LENGTH = 128\
\
def denoise_audio(audio_bytes: bytes) -> io.BytesIO:\
    # 1. Load & resample audio to 16kHz mono\
    audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)\
    \
    # 2. Compute STFT\
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)\
    mag = np.abs(stft)\
    phase = np.angle(stft)\
    \
    # Drop the 257th Nyquist bin to fit 256x256 U-Net shape\
    mag_256 = mag[:256, :]\
    log_mag = np.log1p(mag_256)\
    \
    # 3. Pad time frames to a multiple of 256\
    orig_frames = log_mag.shape[1]\
    pad_frames = (256 - (orig_frames % 256)) % 256\
    log_mag_padded = np.pad(log_mag, ((0, 0), (0, pad_frames)), mode='constant')\
    \
    # 4. Process in chunks of 256 frames\
    num_chunks = log_mag_padded.shape[1] // 256\
    clean_mag_chunks = []\
    \
    for i in range(num_chunks):\
        chunk = log_mag_padded[:, i*256 : (i+1)*256]\
        # Transpose to (Time=256, Freq=256) and add batch/channel dims\
        inp = np.transpose(chunk, (1, 0))[np.newaxis, ..., np.newaxis]\
        \
        mask = model.predict(inp, verbose=0)[0, ..., 0]\
        mask = np.transpose(mask, (1, 0)) # Back to (Freq=256, Time=256)\
        \
        orig_chunk_mag = mag_256[:, i*256 : (i+1)*256] if i < num_chunks - 1 else np.pad(mag_256[:, i*256:], ((0,0),(0, pad_frames)))\
        clean_mag_chunks.append(orig_chunk_mag * mask)\
        \
    # 5. Reconstruct full spectrogram & invert STFT\
    clean_mag_256 = np.concatenate(clean_mag_chunks, axis=1)[:, :orig_frames]\
    clean_mag_full = np.vstack([clean_mag_256, np.zeros((1, orig_frames))])\
    \
    clean_stft = clean_mag_full * np.exp(1j * phase)\
    clean_audio = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=len(audio))\
    \
    # 6. Export to WAV buffer\
    output_buffer = io.BytesIO()\
    sf.write(output_buffer, clean_audio, SR, format='WAV')\
    output_buffer.seek(0)\
    return output_buffer\
\
@app.post("/denoise")\
async def process_audio(\
    file: UploadFile = File(...),\
    x_api_key: str = Header(None)\
):\
    if x_api_key != API_SECRET:\
        raise HTTPException(status_code=401, detail="Unauthorized")\
        \
    audio_bytes = await file.read()\
    cleaned_wav = denoise_audio(audio_bytes)\
    \
    return StreamingResponse(\
        cleaned_wav,\
        media_type="audio/wav",\
        headers=\{"Content-Disposition": "attachment; filename=cleaned_audio.wav"\}\
    )\
}