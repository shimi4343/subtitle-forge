#!/usr/bin/env python3
"""YT-SubtitleForge: Silence removal + SRT subtitle generation from audio + text."""

import argparse
import io
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import stable_whisper

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
SUPPORTED_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
SUPPORTED_LANGUAGES = ["ja", "en", "ko"]

# ---------------------------------------------------------------------------
# Silence Removal (from silence_remover.py)
# ---------------------------------------------------------------------------


def load_audio_mono(audio_path):
    """Load audio file and convert to mono."""
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32, copy=False)
    return audio, sr


def process_audio_simple(
    audio, sr, silence_threshold=-40, min_silence_duration=0.1, target_silence_duration=0.1
):
    """Detect and remove silence using RMS energy analysis."""
    frame_length = max(int(0.025 * sr), 1)
    hop_length = max(int(0.010 * sr), 1)

    if len(audio) < frame_length:
        rms = np.array([np.sqrt(np.mean(audio**2) + 1e-12)], dtype=np.float32)
    else:
        kernel = np.ones(frame_length, dtype=np.float32) / frame_length
        power = np.convolve(audio**2, kernel, mode="valid")
        rms = np.sqrt(power[::hop_length] + 1e-12)

    ref = np.max(rms) if np.max(rms) > 0 else 1.0
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10) / ref)

    silent_frames = rms_db < silence_threshold

    segments = []
    i = 0

    while i < len(silent_frames):
        if not silent_frames[i]:
            audio_start = i
            while i < len(silent_frames) and not silent_frames[i]:
                i += 1
            audio_end = i

            start_sample = audio_start * hop_length
            end_sample = min(audio_end * hop_length, len(audio))
            segments.append(audio[start_sample:end_sample])
        else:
            silence_start = i
            while i < len(silent_frames) and silent_frames[i]:
                i += 1
            silence_end = i

            silence_duration = (silence_end - silence_start) * hop_length / sr

            if silence_duration >= min_silence_duration:
                silence_samples = int(target_silence_duration * sr)
                segments.append(np.zeros(silence_samples))
            else:
                start_sample = silence_start * hop_length
                end_sample = min(silence_end * hop_length, len(audio))
                if end_sample > start_sample:
                    segments.append(audio[start_sample:end_sample])

    if segments:
        return np.concatenate(segments)
    return audio


def remove_silence(audio_path, output_path, silence_threshold=-40,
                   min_silence_duration=0.1, target_silence_duration=0.1):
    """Remove silence from audio file and save result."""
    audio, sr = load_audio_mono(audio_path)
    processed = process_audio_simple(
        audio, sr, silence_threshold, min_silence_duration, target_silence_duration
    )
    sf.write(output_path, processed, sr)
    return len(audio) / sr, len(processed) / sr


# ---------------------------------------------------------------------------
# SRT Generation (from yt-srt-maker.py)
# ---------------------------------------------------------------------------


def parse_subtitle_text(text_content: str) -> tuple[list[str], str]:
    """Parse subtitle text. Blank lines and comment lines (starting with #) are removed.

    Returns (lines, joined_text).
    """
    lines = []
    for line in text_content.strip().split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    if not lines:
        raise ValueError("No subtitle text found.")
    return lines, "\n".join(lines)


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _normalize(text: str) -> str:
    """Remove all whitespace for text comparison."""
    return text.replace(" ", "").replace("\u3000", "").replace("\t", "")


def build_srt_per_line(result, original_lines: list[str]) -> str:
    """Build SRT content string with one entry per original text line."""
    all_words = []
    for segment in result.segments:
        for word in segment.words:
            all_words.append(word)

    if not all_words:
        raise ValueError("Alignment produced no word-level timestamps.")

    srt_entries = []
    word_idx = 0

    for line in original_lines:
        target = _normalize(line)
        accumulated = ""
        start_idx = word_idx

        while word_idx < len(all_words) and len(accumulated) < len(target):
            w_text = _normalize(all_words[word_idx].word)
            accumulated += w_text
            word_idx += 1

        if start_idx < word_idx:
            start_time = all_words[start_idx].start
            end_time = all_words[word_idx - 1].end
            srt_entries.append((start_time, end_time, line))

    parts = []
    for i, (start, end, text) in enumerate(srt_entries):
        if i > 0:
            parts.append("")
        parts.append(str(i + 1))
        parts.append(f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}")
        parts.append(text)

    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Whisper Model Cache
# ---------------------------------------------------------------------------

_model_cache: dict = {}


def get_whisper_model(model_name: str = "base"):
    """Load and cache a Whisper model."""
    if model_name not in _model_cache:
        _model_cache[model_name] = stable_whisper.load_model(model_name)
    return _model_cache[model_name]


# ---------------------------------------------------------------------------
# Integrated Pipeline
# ---------------------------------------------------------------------------


def detect_language(model, audio_path: str) -> str:
    """Auto-detect language from audio using Whisper."""
    import whisper

    audio_data = whisper.load_audio(audio_path)
    audio_data = whisper.pad_or_trim(audio_data)
    mel = whisper.log_mel_spectrogram(audio_data).to(model.device)
    _, probs = model.detect_language(mel)
    return max(probs, key=probs.get)


def process_pipeline(
    audio_path: str,
    text_content: str,
    output_dir: str,
    silence_threshold: float = -40,
    min_silence_duration: float = 0.1,
    target_silence_duration: float = 0.1,
    model_name: str = "base",
    language: str | None = None,
) -> tuple[str, str]:
    """Run the full pipeline: silence removal -> forced alignment -> SRT.

    Returns (processed_audio_path, srt_path).
    """
    out = Path(output_dir)
    processed_audio_path = str(out / "voice_processed.wav")
    srt_path = str(out / "voice.srt")

    # 1. Silence removal
    original_dur, processed_dur = remove_silence(
        audio_path,
        processed_audio_path,
        silence_threshold=silence_threshold,
        min_silence_duration=min_silence_duration,
        target_silence_duration=target_silence_duration,
    )
    print(f"  Silence removed: {original_dur:.1f}s -> {processed_dur:.1f}s")

    # 2. Load model
    model = get_whisper_model(model_name)

    # 3. Language detection
    if not language or language == "auto":
        language = detect_language(model, processed_audio_path)
        print(f"  Detected language: {language}")

    # 4. Parse text
    original_lines, text = parse_subtitle_text(text_content)
    print(f"  {len(original_lines)} subtitle segment(s)")

    # 5. Forced alignment on processed audio
    print(f"  Running forced alignment (language={language})...")
    alignment = model.align(processed_audio_path, text, language=language)

    # 6. Build SRT
    srt_content = build_srt_per_line(alignment, original_lines)
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    print(f"  SRT generated: {srt_path}")
    return processed_audio_path, srt_path


# ---------------------------------------------------------------------------
# ZIP Response
# ---------------------------------------------------------------------------


def create_zip_bytes(processed_audio_path: str, srt_path: str, base_name: str) -> io.BytesIO:
    """Bundle processed WAV + SRT into a ZIP archive in memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(processed_audio_path, f"{base_name}_processed.wav")
        zf.write(srt_path, f"{base_name}.srt")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Flask Web Application
# ---------------------------------------------------------------------------


def create_web_app():
    from flask import Flask, render_template_string, request, send_file
    from werkzeug.utils import secure_filename

    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB

    page_template = """<!doctype html>
<html lang="ja">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SubtitleForge - 無音除去 + SRT字幕生成</title>
    <style>
        :root {
            --primary: #6366f1;
            --primary-dark: #4f46e5;
            --bg: #0f172a;
            --surface: #1e293b;
            --surface-light: #334155;
            --text: #f1f5f9;
            --text-muted: #94a3b8;
            --success: #22c55e;
            --error: #ef4444;
            --border: #475569;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: var(--bg);
            color: var(--text);
            min-height: 100vh;
            padding: 2rem;
        }

        main { max-width: 800px; margin: 0 auto; }

        h1 {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        }

        .subtitle { color: var(--text-muted); margin-bottom: 2rem; }

        .card {
            background: var(--surface);
            border-radius: 1rem;
            padding: 2rem;
            box-shadow: 0 4px 24px rgba(0,0,0,0.3);
            border: 1px solid var(--border);
        }

        form { display: grid; gap: 1.5rem; }

        .form-group { display: flex; flex-direction: column; gap: 0.5rem; }

        label { font-weight: 600; color: var(--text); }

        .hint { font-size: 0.85rem; color: var(--text-muted); font-weight: 400; }

        input[type="file"],
        input[type="number"],
        select {
            padding: 0.75rem 1rem;
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            background: var(--surface-light);
            color: var(--text);
            font-size: 1rem;
        }

        input:focus, select:focus, textarea:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2);
        }

        textarea {
            padding: 1rem;
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            background: var(--surface-light);
            color: var(--text);
            font-size: 0.95rem;
            font-family: 'Monaco', 'Menlo', monospace;
            line-height: 1.6;
            resize: vertical;
            min-height: 200px;
        }

        button {
            padding: 1rem 2rem;
            font-size: 1.1rem;
            font-weight: 600;
            color: white;
            background: linear-gradient(135deg, var(--primary), var(--primary-dark));
            border: none;
            border-radius: 0.5rem;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
        }

        button:active { transform: translateY(0); }

        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .error {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid var(--error);
            color: var(--error);
            padding: 1rem;
            border-radius: 0.5rem;
            font-weight: 500;
        }

        .row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
        }

        @media (max-width: 600px) {
            .row { grid-template-columns: 1fr; }
        }

        details {
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            padding: 1rem;
            background: var(--surface-light);
        }

        summary {
            cursor: pointer;
            font-weight: 600;
            color: var(--text-muted);
        }

        details[open] summary { margin-bottom: 1rem; }

        .details-grid {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 1rem;
        }

        @media (max-width: 600px) {
            .details-grid { grid-template-columns: 1fr; }
        }

        .loading {
            display: none;
            align-items: center;
            gap: 0.5rem;
            color: var(--text-muted);
        }

        .loading.show { display: flex; }

        .spinner {
            width: 20px;
            height: 20px;
            border: 2px solid var(--border);
            border-top-color: var(--primary);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin { to { transform: rotate(360deg); } }

        .footer {
            margin-top: 2rem;
            text-align: center;
            color: var(--text-muted);
            font-size: 0.85rem;
        }
    </style>
</head>
<body>
    <main>
        <h1>SubtitleForge</h1>
        <p class="subtitle">音声の無音除去 + テキストからSRT字幕を自動生成</p>

        <div class="card">
            {% if error %}
            <div class="error">{{ error }}</div>
            <br>
            {% endif %}

            <form method="post" enctype="multipart/form-data" id="mainForm">
                <div class="form-group">
                    <label>音声ファイル</label>
                    <input type="file" name="audio" accept="audio/*" required>
                    <span class="hint">WAV, MP3, M4A, FLAC, OGGなど対応</span>
                </div>

                <div class="form-group">
                    <label>字幕テキスト <span class="hint">（1行 = 1字幕エントリ）</span></label>
                    <textarea name="text" placeholder="もし歯を失ったら&#10;金歯で&#10;置き換えることが&#10;できます" required>{{ text_content }}</textarea>
                </div>

                <div class="row">
                    <div class="form-group">
                        <label>Whisperモデル</label>
                        <select name="model">
                            <option value="tiny" {% if model == 'tiny' %}selected{% endif %}>tiny（最速）</option>
                            <option value="base" {% if model == 'base' %}selected{% endif %}>base（標準）</option>
                            <option value="small" {% if model == 'small' %}selected{% endif %}>small（高精度）</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>音声言語</label>
                        <select name="language">
                            <option value="auto" {% if language == 'auto' %}selected{% endif %}>自動検出</option>
                            <option value="ja" {% if language == 'ja' %}selected{% endif %}>日本語</option>
                            <option value="en" {% if language == 'en' %}selected{% endif %}>英語</option>
                            <option value="ko" {% if language == 'ko' %}selected{% endif %}>韓国語</option>
                        </select>
                    </div>
                </div>

                <details>
                    <summary>無音除去の詳細設定</summary>
                    <div class="details-grid">
                        <div class="form-group">
                            <label>閾値 (dB)</label>
                            <input type="number" name="silence_threshold" value="{{ silence_threshold }}" step="1" min="-120" max="0">
                        </div>
                        <div class="form-group">
                            <label>最小無音時間 (秒)</label>
                            <input type="number" name="min_silence_duration" value="{{ min_silence_duration }}" step="0.05" min="0">
                        </div>
                        <div class="form-group">
                            <label>短縮後無音 (秒)</label>
                            <input type="number" name="target_silence_duration" value="{{ target_silence_duration }}" step="0.05" min="0">
                        </div>
                    </div>
                </details>

                <button type="submit" id="submitBtn">処理を開始</button>
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <span>処理中... 無音除去とWhisper解析には時間がかかります</span>
                </div>
            </form>
        </div>

        <p class="footer">Powered by OpenAI Whisper + stable-ts</p>
    </main>

    <script>
        document.getElementById('mainForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const btn = document.getElementById('submitBtn');
            const loading = document.getElementById('loading');
            btn.disabled = true;
            loading.classList.add('show');

            try {
                const resp = await fetch('/', { method: 'POST', body: new FormData(this) });
                const contentType = resp.headers.get('content-type') || '';

                if (contentType.includes('zip')) {
                    const blob = await resp.blob();
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    const cd = resp.headers.get('content-disposition') || '';
                    const m = cd.match(/filename="?(.+?)"?$/);
                    a.download = m ? m[1] : 'output.zip';
                    a.click();
                    URL.revokeObjectURL(url);
                } else {
                    document.open();
                    document.write(await resp.text());
                    document.close();
                    return;
                }
            } catch (err) {
                alert('Error: ' + err.message);
            } finally {
                btn.disabled = false;
                loading.classList.remove('show');
            }
        });
    </script>
</body>
</html>"""

    @flask_app.route("/health")
    def health():
        return {"status": "ok"}

    @flask_app.route("/", methods=["GET", "POST"])
    def index():
        defaults = {
            "text_content": "",
            "model": "base",
            "language": "auto",
            "silence_threshold": -40,
            "min_silence_duration": 0.1,
            "target_silence_duration": 0.1,
        }

        if request.method == "GET":
            return render_template_string(page_template, error=None, **defaults)

        # Collect form values for re-rendering on error
        params = {
            "text_content": request.form.get("text", ""),
            "model": request.form.get("model", "base"),
            "language": request.form.get("language", "auto"),
            "silence_threshold": request.form.get("silence_threshold", -40),
            "min_silence_duration": request.form.get("min_silence_duration", 0.1),
            "target_silence_duration": request.form.get("target_silence_duration", 0.1),
        }

        # Validate audio file
        uploaded = request.files.get("audio")
        if uploaded is None or uploaded.filename == "":
            return render_template_string(
                page_template, error="音声ファイルを選択してください", **params
            )

        # Validate text
        text_content = params["text_content"].strip()
        if not text_content:
            return render_template_string(
                page_template, error="字幕テキストを入力してください", **params
            )

        # Parse numeric params
        try:
            silence_threshold = float(params["silence_threshold"])
            min_silence_duration = float(params["min_silence_duration"])
            target_silence_duration = float(params["target_silence_duration"])
        except ValueError:
            return render_template_string(
                page_template, error="数値パラメータが正しくありません", **params
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Save uploaded audio
            original_name = secure_filename(uploaded.filename or "input.wav")
            if not original_name:
                original_name = "input.wav"
            input_path = str(Path(tmp_dir) / original_name)
            uploaded.save(input_path)

            try:
                processed_path, srt_path = process_pipeline(
                    audio_path=input_path,
                    text_content=text_content,
                    output_dir=tmp_dir,
                    silence_threshold=silence_threshold,
                    min_silence_duration=min_silence_duration,
                    target_silence_duration=target_silence_duration,
                    model_name=params["model"],
                    language=params["language"],
                )
            except Exception as exc:
                return render_template_string(
                    page_template, error=f"処理中にエラーが発生しました: {exc}", **params
                )

            base_name = Path(original_name).stem
            zip_buf = create_zip_bytes(processed_path, srt_path, base_name)
            return send_file(
                zip_buf,
                mimetype="application/zip",
                as_attachment=True,
                download_name=f"{base_name}_subtitle_forge.zip",
            )

    return flask_app


# Module-level app for Gunicorn
app = create_web_app()


# ---------------------------------------------------------------------------
# CLI Mode
# ---------------------------------------------------------------------------


def run_web_app(host="127.0.0.1", port=5000):
    """Start Flask development server."""
    port = int(os.environ.get("PORT", port))
    app.run(host=host, port=port, debug=False)


def cli_mode():
    """Run pipeline from command line."""
    parser = argparse.ArgumentParser(
        description="Remove silence from audio and generate SRT subtitles."
    )
    parser.add_argument("audio_file", help="Audio file (WAV, MP3, etc.)")
    parser.add_argument("text_file", help="Subtitle text file (one line per subtitle)")
    parser.add_argument("-o", "--output-dir", help="Output directory (default: same as audio)")
    parser.add_argument(
        "-l", "--language", default=None, choices=SUPPORTED_LANGUAGES,
        help="Language (default: auto-detect)",
    )
    parser.add_argument(
        "-m", "--model", default="base", choices=SUPPORTED_MODELS,
        help="Whisper model size (default: base)",
    )
    parser.add_argument("--silence-threshold", type=float, default=-40)
    parser.add_argument("--min-silence-duration", type=float, default=0.1)
    parser.add_argument("--target-silence-duration", type=float, default=0.1)
    args = parser.parse_args(sys.argv[1:])

    audio_path = Path(args.audio_file)
    text_path = Path(args.text_file)

    if not audio_path.exists():
        sys.exit(f"Error: Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_AUDIO:
        sys.exit(f"Error: Unsupported format '{audio_path.suffix}'")
    if not text_path.exists():
        sys.exit(f"Error: Text file not found: {text_path}")
    if shutil.which("ffmpeg") is None:
        sys.exit("Error: ffmpeg not found.")

    text_content = text_path.read_text(encoding="utf-8")
    output_dir = args.output_dir or str(audio_path.parent)

    print("SubtitleForge - Processing...")
    processed_path, srt_path = process_pipeline(
        audio_path=str(audio_path),
        text_content=text_content,
        output_dir=output_dir,
        silence_threshold=args.silence_threshold,
        min_silence_duration=args.min_silence_duration,
        target_silence_duration=args.target_silence_duration,
        model_name=args.model,
        language=args.language,
    )
    print(f"Done! Output: {processed_path}, {srt_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
        port = 5000
        if len(sys.argv) > 3:
            try:
                port = int(sys.argv[3])
            except ValueError:
                port = 5000
        print(f"Starting web server at http://{host}:{port}")
        run_web_app(host=host, port=port)
    else:
        cli_mode()
