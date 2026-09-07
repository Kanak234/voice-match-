#!/usr/bin/env python3
"""AI Voice Matching System - Kanak Prabhakar

Provides core audio feature extraction (MFCCs + deltas), noise reduction,
Provides audio feature extraction, noise reduction, and matching.
"""

import argparse
import contextlib
import os
import sys
import threading
from datetime import datetime

import numpy as np
import scipy.io.wavfile as wav
from scipy.spatial.distance import cosine

# ================= SETTINGS =================
SAMPLE_RATE = 22050
DURATION = 4
THRESHOLD = 0.75

voice1_file = "voice1.wav"
voice2_file = "voice2.wav"


# ================= FEATURE EXTRACTION & COMPARISON =================
def _extract_features_fallback(file_path, sr=SAMPLE_RATE, n_features=40):
    """Fallback spectral feature extractor using scipy/numpy (FFT bands + delta)."""
    _file_sr, data = wav.read(file_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    data = data.astype(np.float32)
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = data / max_val
    if len(data) == 0:
        return np.zeros(n_features, dtype=np.float64)

    n_fft = 512
    hop = 256
    num_frames = max(1, (len(data) - n_fft) // hop + 1)
    half_features = n_features // 2
    spec_bins = np.linspace(0, n_fft // 2, half_features + 1, dtype=int)
    frames_energy = []
    for i in range(num_frames):
        start = i * hop
        segment = data[start : start + n_fft]
        if len(segment) < n_fft:
            segment = np.pad(segment, (0, n_fft - len(segment)))
        fft_vals = np.abs(np.fft.rfft(segment * np.hanning(n_fft)))
        band_energies = [
            float(np.mean(fft_vals[spec_bins[b] : spec_bins[b + 1]]))
            if spec_bins[b + 1] > spec_bins[b]
            else 0.0
            for b in range(half_features)
        ]
        frames_energy.append(band_energies)

    frames_mat = np.array(frames_energy)
    mean_energy = np.mean(frames_mat, axis=0)
    if len(frames_mat) > 1:
        delta = np.mean(np.diff(frames_mat, axis=0), axis=0)
    else:
        delta = np.zeros(half_features)
    return np.hstack([mean_energy, delta]).astype(np.float64)


def extract_features(file_path, sr=SAMPLE_RATE):
    """Extract 20 MFCCs and their first derivatives (deltas), returning a 40-dim vector."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        import librosa

        try:
            import noisereduce as nr
        except ImportError:
            nr = None

        y, loaded_sr = librosa.load(file_path, sr=sr)
        if nr is not None and len(y) > 0:
            with contextlib.suppress(Exception):
                y = nr.reduce_noise(y=y, sr=loaded_sr)

        if len(y) > 0:
            y = librosa.util.normalize(y)

        mfcc = librosa.feature.mfcc(y=y, sr=loaded_sr, n_mfcc=20)
        delta = librosa.feature.delta(mfcc)

        features = np.hstack([np.mean(mfcc.T, axis=0), np.mean(delta.T, axis=0)])
        return features.astype(np.float64)
    except ImportError:
        return _extract_features_fallback(file_path, sr=sr, n_features=40)


def calculate_similarity(features1, features2):
    """Calculate cosine similarity between two feature vectors.

    Returns:
        float: Similarity value between 0.0 and 1.0.
    """
    f1 = np.asarray(features1, dtype=np.float64).flatten()
    f2 = np.asarray(features2, dtype=np.float64).flatten()

    norm1 = np.linalg.norm(f1)
    norm2 = np.linalg.norm(f2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    dist = cosine(f1, f2)
    # Numerical precision guard
    if np.isnan(dist):
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - dist)))


def match_voices_files(file1, file2, threshold=THRESHOLD, sr=SAMPLE_RATE):
    """Compare two WAV audio files and return comparison dictionary.

    Returns:
        dict: {
            'file1': str,
            'file2': str,
            'similarity': float,
            'percentage': float,
            'match': bool,
            'threshold': threshold
        }
    """
    if not os.path.exists(file1):
        raise FileNotFoundError(f"Audio file not found: {file1}")
    if not os.path.exists(file2):
        raise FileNotFoundError(f"Audio file not found: {file2}")

    f1 = extract_features(file1, sr=sr)
    f2 = extract_features(file2, sr=sr)

    similarity = calculate_similarity(f1, f2)
    percentage = similarity * 100.0
    matched = similarity >= threshold

    return {
        "file1": file1,
        "file2": file2,
        "similarity": similarity,
        "percentage": percentage,
        "match": matched,
        "threshold": threshold,
    }


def generate_tone_wav(filename, freq=440.0, duration=1.0, sr=SAMPLE_RATE):
    """Generate a clean sinusoidal test audio WAV file."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.5 * np.sin(2.0 * np.pi * freq * t)
    # Convert to 16-bit PCM
    audio_int16 = (signal * 32767.0).astype(np.int16)
    wav.write(filename, sr, audio_int16)
    return filename


# ================= GUI APPLICATION =================
def launch_gui():
    """Launch the interactive Tkinter desktop GUI."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        print("Error: Tkinter is required to run GUI mode.", file=sys.stderr)
        sys.exit(1)

    try:
        import sounddevice as sd
    except Exception as e:
        sd = None
        print(f"Warning: sounddevice initialization warning: {e}", file=sys.stderr)

    try:
        import librosa
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"Error: Missing audio/plotting library: {e}", file=sys.stderr)
        sys.exit(1)

    root = tk.Tk()
    root.title("AI Voice Matching System - Kanak Prabhakar")
    root.geometry("520x600")
    root.resizable(False, False)

    # ---- Util ----
    def log(msg):
        t_str = datetime.now().strftime("%H:%M:%S")
        log_box.insert(tk.END, f"[{t_str}] {msg}\n")
        log_box.see(tk.END)

    # ---- Record ----
    def record_voice(filename):
        if sd is None:
            messagebox.showerror(
                "Error", "sounddevice library or audio capture device is unavailable."
            )
            return

        def _rec():
            try:
                log("Recording started...")
                recording = sd.rec(
                    int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32"
                )
                sd.wait()

                wav.write(filename, SAMPLE_RATE, recording)
                log(f"Saved: {filename}")
                messagebox.showinfo("Success", f"Saved: {filename}")
            except Exception as e:
                messagebox.showerror("Error", str(e))
                log(str(e))

        threading.Thread(target=_rec, daemon=True).start()

    # ---- Load File ----
    def load_file(target):
        file = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file:
            if target == 1:
                os.replace(file, voice1_file)
            else:
                os.replace(file, voice2_file)
            log(f"Loaded file for Voice {target}")

    # ---- Visualize ----
    def show_waveform(file):
        try:
            if not os.path.exists(file):
                messagebox.showwarning("Warning", f"File '{file}' does not exist yet.")
                return
            y, _ = librosa.load(file, sr=None)
            plt.figure(figsize=(6, 3))
            plt.title(file)
            plt.plot(y)
            plt.tight_layout()
            plt.show()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ---- Match ----
    def match_voices():
        try:
            if not os.path.exists(voice1_file) or not os.path.exists(voice2_file):
                messagebox.showwarning("Warning", "Record or load both voices first!")
                return

            log("Extracting features...")
            result = match_voices_files(voice1_file, voice2_file, threshold=THRESHOLD)

            percent = result["percentage"]
            result_label.config(text=f"Match: {percent:.2f}%")

            if result["match"]:
                result_text.config(text="✅ VOICES MATCH", fg="green")
            else:
                result_text.config(text="❌ VOICES DO NOT MATCH", fg="red")

            log(f"Similarity: {percent:.2f}%")

        except Exception as e:
            messagebox.showerror("Error", str(e))
            log(str(e))

    # ---- Layout ----
    title = tk.Label(root, text="AI Voice Matching System", font=("Arial", 18, "bold"))
    title.pack(pady=10)

    # ---- Buttons ----
    frame = tk.Frame(root)
    frame.pack(pady=10)

    tk.Button(
        frame, text="🎤 Record Voice 1", width=20, command=lambda: record_voice(voice1_file)
    ).grid(row=0, column=0, padx=5, pady=5)

    tk.Button(frame, text="📂 Load Voice 1", width=20, command=lambda: load_file(1)).grid(
        row=0, column=1, padx=5, pady=5
    )

    tk.Button(
        frame, text="🎤 Record Voice 2", width=20, command=lambda: record_voice(voice2_file)
    ).grid(row=1, column=0, padx=5, pady=5)

    tk.Button(frame, text="📂 Load Voice 2", width=20, command=lambda: load_file(2)).grid(
        row=1, column=1, padx=5, pady=5
    )

    tk.Button(root, text="🔍 MATCH VOICES", bg="lightgreen", width=30, command=match_voices).pack(
        pady=15
    )

    tk.Button(
        root, text="📊 Show Waveform Voice 1", command=lambda: show_waveform(voice1_file)
    ).pack(pady=3)

    tk.Button(
        root, text="📊 Show Waveform Voice 2", command=lambda: show_waveform(voice2_file)
    ).pack(pady=3)

    result_label = tk.Label(root, text="Match: --%", font=("Arial", 16, "bold"))
    result_label.pack(pady=10)

    result_text = tk.Label(root, text="Result: --", font=("Arial", 14, "bold"))
    result_text.pack(pady=5)

    # ---- Log ----
    tk.Label(root, text="System Log").pack()
    log_box = tk.Text(root, height=10, width=60)
    log_box.pack(pady=5)

    footer = tk.Label(root, text="Developed by Kanak Prabhakar", font=("Arial", 9))
    footer.pack(side="bottom", pady=5)

    root.mainloop()


# ================= CLI PARSER =================
def main():
    parser = argparse.ArgumentParser(description="AI Voice Matching System - CLI & Desktop Tool")
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # compare command
    compare_parser = subparsers.add_parser(
        "compare", help="Compare two WAV files in headless CLI mode"
    )
    compare_parser.add_argument("file1", help="Path to first WAV audio file")
    compare_parser.add_argument("file2", help="Path to second WAV audio file")
    compare_parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Similarity threshold (default: {THRESHOLD})",
    )

    # generate-tone command
    tone_parser = subparsers.add_parser(
        "generate-tone", help="Generate a synthetic sinusoidal WAV tone"
    )
    tone_parser.add_argument("output", help="Output WAV path")
    tone_parser.add_argument(
        "--freq", type=float, default=440.0, help="Frequency in Hz (default: 440.0)"
    )
    tone_parser.add_argument(
        "--duration", type=float, default=1.0, help="Duration in seconds (default: 1.0)"
    )

    # gui command
    subparsers.add_parser("gui", help="Launch Tkinter desktop GUI")

    args = parser.parse_args()

    if args.command == "compare":
        result = match_voices_files(args.file1, args.file2, threshold=args.threshold)
        print(f"File 1:     {result['file1']}")
        print(f"File 2:     {result['file2']}")
        print(f"Similarity: {result['similarity']:.4f} ({result['percentage']:.2f}%)")
        print(f"Threshold:  {result['threshold']:.4f}")
        print(f"Verdict:    {'MATCH' if result['match'] else 'NO MATCH'}")
        sys.exit(0 if result["match"] else 2)

    elif args.command == "generate-tone":
        generate_tone_wav(args.output, freq=args.freq, duration=args.duration)
        print(f"WAV tone generated: {args.output} ({args.freq} Hz, {args.duration}s)")
        sys.exit(0)

    elif args.command == "gui" or args.command is None:
        if os.environ.get("DISPLAY") or sys.platform in ("win32", "darwin"):
            launch_gui()
        else:
            print("Notice: No graphical display detected (DISPLAY environment variable not set).")
            print(
                "Running in headless mode. Use 'python3 voice.py compare <file1> <file2>' "
                "or 'python3 voice.py --help'."
            )
            sys.exit(0)


if __name__ == "__main__":
    main()
