import io
import os
import numpy as np
import soundfile as sf
import librosa
import tensorflow as tf
from tensorflow.keras.initializers import GlorotUniform
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI()

# Patch GlorotUniform to ignore 'input_axes' and 'output_axes' saved by newer Keras versions
class CompatibleGlorotUniform(GlorotUniform):
    def __init__(self, seed=None, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        super().__init__(seed=seed)

# Load trained model once on startup using custom_objects
MODEL_PATH = "unet_denoiser.keras"
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"GlorotUniform": CompatibleGlorotUniform},
    compile=False
)

API_SECRET = os.environ.get("API_SECRET", "your-secret-key")
SR = 16000
N_FFT = 512
HOP_LENGTH = 128

def denoise_audio(audio_bytes: bytes) -> io.BytesIO:
    # 1. Load & resample audio to 16kHz mono
    audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)
    
    # 2. Compute STFT
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)
    
    # Drop the 257th Nyquist bin to fit 256x256 U-Net shape
    mag_256 = mag[:256, :]
    log_mag = np.log1p(mag_256)
    
    # 3. Pad time frames to a multiple of 256
    orig_frames = log_mag.shape[1]
    pad_frames = (256 - (orig_frames % 256)) % 256
    log_mag_padded = np.pad(log_mag, ((0, 0), (0, pad_frames)), mode='constant')
    
    # 4. Process in chunks of 256 frames
    num_chunks = log_mag_padded.shape[1] // 256
    clean_mag_chunks = []
    
    for i in range(num_chunks):
        chunk = log_mag_padded[:, i*256 : (i+1)*256]
        # Transpose to (Time=256, Freq=256) and add batch/channel dims
        inp = np.transpose(chunk, (1, 0))[np.newaxis, ..., np.newaxis]
        
        mask = model.predict(inp, verbose=0)[0, ..., 0]
        mask = np.transpose(mask, (1, 0)) # Back to (Freq=256, Time=256)
        
        orig_chunk_mag = (
            mag_256[:, i*256 : (i+1)*256]
            if i < num_chunks - 1
            else np.pad(mag_256[:, i*256:], ((0, 0), (0, pad_frames)))
        )
        clean_mag_chunks.append(orig_chunk_mag * mask)
        
    # 5. Reconstruct full spectrogram & invert STFT
    clean_mag_256 = np.concatenate(clean_mag_chunks, axis=1)[:, :orig_frames]
    clean_mag_full = np.vstack([clean_mag_256, np.zeros((1, orig_frames))])
    
    clean_stft = clean_mag_full * np.exp(1j * phase)
    clean_audio = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=len(audio))
    
    # 6. Export to WAV buffer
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
