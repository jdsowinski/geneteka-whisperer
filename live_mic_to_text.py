import whisper
import sounddevice as sd
import numpy as np
import queue

# kolejka do próbek dźwięku
audio_q = queue.Queue()

# parametry audio
samplerate = 16000  # Hz
blocksize = 5       # długość bloku w sekundach
frames_per_block = samplerate * blocksize

# callback - wrzuca audio do kolejki
def callback(indata, frames, time, status):
    if status:
        print(status)
    audio_q.put(indata.copy())

# ładujemy model
model = whisper.load_model("small")

print("🎙️ Mów – nagrywam i transkrybuję na bieżąco... (Ctrl+C aby przerwać)")

with sd.InputStream(samplerate=samplerate, channels=1, blocksize=frames_per_block, callback=callback):
    try:
        while True:

           # print(f"[DEBUG] Waiting for {blocksize}s of audio...")
            audio_block = audio_q.get()
          #  print(f"[DEBUG] Received audio block of shape: {audio_block.shape}")
            audio_block = np.squeeze(audio_block)

          #  print("[DEBUG] Processing audio block...")
            result = model.transcribe(audio_block, fp16=False, language="pl")
            print("➡️", result["text"])

    except KeyboardInterrupt:
        print("\n🛑 Zatrzymano nagrywanie")
