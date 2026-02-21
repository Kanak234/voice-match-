import tkinter as tk
from tkinter import filedialog, messagebox
import sounddevice as sd
import numpy as np
import librosa
import scipy.io.wavfile as wav
from scipy.spatial.distance import cosine
import matplotlib.pyplot as plt
import noisereduce as nr
import os
import threading
from datetime import datetime

# ================= SETTINGS =================
SAMPLE_RATE = 22050
DURATION = 4
THRESHOLD = 0.75

voice1_file = "voice1.wav"
voice2_file = "voice2.wav"

# ================= UTIL =================
def log(msg):
    time = datetime.now().strftime("%H:%M:%S")
    log_box.insert(tk.END, f"[{time}] {msg}\n")
    log_box.see(tk.END)

# ================= RECORD =================
def record_voice(filename):
    def _rec():
        try:
            log("Recording started...")
            recording = sd.rec(int(DURATION * SAMPLE_RATE),
                               samplerate=SAMPLE_RATE,
                               channels=1,
                               dtype='float32')
            sd.wait()

            wav.write(filename, SAMPLE_RATE, recording)
            log(f"Saved: {filename}")
            messagebox.showinfo("Success", f"Saved: {filename}")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            log(str(e))

    threading.Thread(target=_rec).start()

# ================= LOAD FILE =================
def load_file(target):
    file = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
    if file:
        if target == 1:
            os.replace(file, voice1_file)
        else:
            os.replace(file, voice2_file)
        log(f"Loaded file for Voice {target}")

# ================= FEATURE EXTRACTION =================
def extract_features(file):
    y, sr = librosa.load(file, sr=SAMPLE_RATE)

    # noise reduction
    y = nr.reduce_noise(y=y, sr=sr)

    # normalize
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    delta = librosa.feature.delta(mfcc)

    features = np.hstack([
        np.mean(mfcc.T, axis=0),
        np.mean(delta.T, axis=0)
    ])

    return features

# ================= VISUALIZE =================
def show_waveform(file):
    try:
        y, sr = librosa.load(file, sr=None)
        plt.figure(figsize=(6,3))
        plt.title(file)
        plt.plot(y)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        messagebox.showerror("Error", str(e))

# ================= MATCH =================
def match_voices():
    try:
        if not os.path.exists(voice1_file) or not os.path.exists(voice2_file):
            messagebox.showwarning("Warning", "Record both voices first!")
            return

        log("Extracting features...")

        f1 = extract_features(voice1_file)
        f2 = extract_features(voice2_file)

        similarity = 1 - cosine(f1, f2)
        percent = similarity * 100

        result_label.config(text=f"Match: {percent:.2f}%")

        if similarity >= THRESHOLD:
            result_text.config(text="✅ VOICES MATCH", fg="green")
        else:
            result_text.config(text="❌ VOICES DO NOT MATCH", fg="red")

        log(f"Similarity: {percent:.2f}%")

    except Exception as e:
        messagebox.showerror("Error", str(e))
        log(str(e))

# ================= GUI =================
root = tk.Tk()
root.title("AI Voice Matching System - Kanak Prabhakar")
root.geometry("520x600")
root.resizable(False, False)

title = tk.Label(root, text="AI Voice Matching System",
                 font=("Arial", 18, "bold"))
title.pack(pady=10)

# ---- buttons ----
frame = tk.Frame(root)
frame.pack(pady=10)

tk.Button(frame, text="🎤 Record Voice 1",
          width=20,
          command=lambda: record_voice(voice1_file)).grid(row=0, column=0, padx=5, pady=5)

tk.Button(frame, text="📂 Load Voice 1",
          width=20,
          command=lambda: load_file(1)).grid(row=0, column=1, padx=5, pady=5)

tk.Button(frame, text="🎤 Record Voice 2",
          width=20,
          command=lambda: record_voice(voice2_file)).grid(row=1, column=0, padx=5, pady=5)

tk.Button(frame, text="📂 Load Voice 2",
          width=20,
          command=lambda: load_file(2)).grid(row=1, column=1, padx=5, pady=5)

tk.Button(root, text="🔍 MATCH VOICES",
          bg="lightgreen",
          width=30,
          command=match_voices).pack(pady=15)

tk.Button(root, text="📊 Show Waveform Voice 1",
          command=lambda: show_waveform(voice1_file)).pack(pady=3)

tk.Button(root, text="📊 Show Waveform Voice 2",
          command=lambda: show_waveform(voice2_file)).pack(pady=3)

result_label = tk.Label(root, text="Match: --%",
                        font=("Arial", 16, "bold"))
result_label.pack(pady=10)

result_text = tk.Label(root, text="Result: --",
                       font=("Arial", 14, "bold"))
result_text.pack(pady=5)

# ---- log ----
tk.Label(root, text="System Log").pack()
log_box = tk.Text(root, height=10, width=60)
log_box.pack(pady=5)

footer = tk.Label(root,
                  text="Developed by Kanak Prabhakar",
                  font=("Arial", 9))
footer.pack(side="bottom", pady=5)

root.mainloop()