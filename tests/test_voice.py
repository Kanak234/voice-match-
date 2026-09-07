"""Unit tests for AI Voice Matching System (voice.py)."""

import os
import tempfile

import numpy as np
import pytest
import scipy.io.wavfile as wav

from voice import (
    SAMPLE_RATE,
    calculate_similarity,
    extract_features,
    generate_tone_wav,
    match_voices_files,
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test audio files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def test_generate_tone_wav(temp_dir):
    """Verify sinusoidal tone generation produces valid WAV files."""
    out_path = os.path.join(temp_dir, "tone440.wav")
    result = generate_tone_wav(out_path, freq=440.0, duration=0.5, sr=SAMPLE_RATE)

    assert result == out_path
    assert os.path.exists(out_path)

    sr, data = wav.read(out_path)
    assert sr == SAMPLE_RATE
    assert len(data) == int(SAMPLE_RATE * 0.5)
    assert data.dtype == np.int16
    assert np.max(np.abs(data)) > 0


def test_calculate_similarity_identical():
    """Identical non-zero vectors should have similarity of 1.0."""
    vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sim = calculate_similarity(vec, vec)
    assert np.isclose(sim, 1.0, atol=1e-5)


def test_calculate_similarity_orthogonal():
    """Orthogonal vectors should have zero similarity."""
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.0, 1.0])
    sim = calculate_similarity(v1, v2)
    assert np.isclose(sim, 0.0, atol=1e-5)


def test_calculate_similarity_zero_vectors():
    """Zero vectors or empty vectors should return 0.0 without crashing."""
    zeros = np.zeros(10)
    nonzero = np.ones(10)

    assert calculate_similarity(zeros, nonzero) == 0.0
    assert calculate_similarity(nonzero, zeros) == 0.0
    assert calculate_similarity(zeros, zeros) == 0.0
    assert calculate_similarity([], nonzero) == 0.0


def test_extract_features_shape(temp_dir):
    """Feature extraction should yield a 40-dimensional feature vector."""
    wav_path = os.path.join(temp_dir, "test_feat.wav")
    generate_tone_wav(wav_path, freq=500.0, duration=0.5)

    feats = extract_features(wav_path)
    assert isinstance(feats, np.ndarray)
    assert feats.shape == (40,)
    assert not np.any(np.isnan(feats))


def test_extract_features_missing_file():
    """Extracting features from a non-existent file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        extract_features("/non/existent/file.wav")


def test_match_voices_files_identical(temp_dir):
    """Matching two identical audio files should yield match=True and high similarity."""
    f1 = os.path.join(temp_dir, "audio1.wav")
    f2 = os.path.join(temp_dir, "audio2.wav")

    generate_tone_wav(f1, freq=440.0, duration=0.8)
    generate_tone_wav(f2, freq=440.0, duration=0.8)

    result = match_voices_files(f1, f2, threshold=0.75)
    assert result["file1"] == f1
    assert result["file2"] == f2
    assert result["similarity"] >= 0.99
    assert result["percentage"] >= 99.0
    assert result["match"] is True


def test_match_voices_files_distinct(temp_dir):
    """Comparing vastly different tones should yield similarity below 0.95 and match=False."""
    f1 = os.path.join(temp_dir, "low_tone.wav")
    f2 = os.path.join(temp_dir, "high_tone.wav")

    generate_tone_wav(f1, freq=220.0, duration=0.8)
    generate_tone_wav(f2, freq=3500.0, duration=0.8)

    result = match_voices_files(f1, f2, threshold=0.95)
    assert result["match"] is False
    assert result["similarity"] < 0.95


def test_match_voices_files_missing(temp_dir):
    """match_voices_files should raise FileNotFoundError if either file is missing."""
    valid_file = os.path.join(temp_dir, "valid.wav")
    generate_tone_wav(valid_file, freq=440.0, duration=0.5)

    with pytest.raises(FileNotFoundError):
        match_voices_files("/missing/file1.wav", valid_file)

    with pytest.raises(FileNotFoundError):
        match_voices_files(valid_file, "/missing/file2.wav")


def test_cli_generate_tone(temp_dir):
    """Test CLI generate-tone command."""
    import subprocess
    import sys

    out_wav = os.path.join(temp_dir, "cli_tone.wav")
    res = subprocess.run(
        [
            sys.executable,
            "voice.py",
            "generate-tone",
            out_wav,
            "--freq",
            "440",
            "--duration",
            "0.5",
        ],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert res.returncode == 0
    assert "WAV tone generated" in res.stdout
    assert os.path.exists(out_wav)


def test_cli_compare_subcommand(temp_dir):
    """Test CLI compare command for matching and non-matching audio."""
    import subprocess
    import sys

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    f1 = os.path.join(temp_dir, "c1.wav")
    f2 = os.path.join(temp_dir, "c2.wav")
    f3 = os.path.join(temp_dir, "c3.wav")

    generate_tone_wav(f1, freq=440.0, duration=0.5)
    generate_tone_wav(f2, freq=440.0, duration=0.5)
    generate_tone_wav(f3, freq=3000.0, duration=0.5)

    # Match case
    res_match = subprocess.run(
        [sys.executable, "voice.py", "compare", f1, f2],
        capture_output=True,
        text=True,
        cwd=repo_dir,
    )
    assert res_match.returncode == 0
    assert "Verdict:    MATCH" in res_match.stdout

    # Mismatch case
    res_diff = subprocess.run(
        [sys.executable, "voice.py", "compare", f1, f3, "--threshold", "0.95"],
        capture_output=True,
        text=True,
        cwd=repo_dir,
    )
    assert res_diff.returncode == 2
    assert "Verdict:    NO MATCH" in res_diff.stdout
