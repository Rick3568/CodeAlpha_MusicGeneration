import io
import os
import tempfile
import wave
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from music21 import chord, converter, corpus, instrument, note, pitch, stream

# Page setup
st.set_page_config(page_title="AI Music Generator", page_icon="🎹", layout="centered")

st.markdown(
    """
    <style>
        .block-container {
            max-width: 780px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero {
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .hero h1 {
            margin-bottom: 0.3rem;
            font-size: 2.2rem;
        }
        .hero p {
            opacity: 0.75;
            margin: 0;
        }
        .result-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-left: 5px solid #4F8BF9;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin: 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# 1. LSTM Deep Learning Model
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# 2. Extract Notes & Chords using music21
def extract_tokens_from_score(score, max_tokens=200):
    tokens = []
    elements = score.parts[0].recurse() if score.parts else score.recurse()
    for el in elements:
        if isinstance(el, note.Note):
            tokens.append(str(el.pitch))
        elif isinstance(el, chord.Chord):
            chord_pitches = ".".join(str(p) for p in el.pitches[:3])
            tokens.append(chord_pitches)
        if len(tokens) >= max_tokens:
            break
    return tokens


@st.cache_data(show_spinner=False)
def load_builtin_classical():
    tokens = []
    try:
        bach_files = corpus.getComposer("bach")[:5]
        for f in bach_files:
            score = corpus.parse(f)
            tokens.extend(extract_tokens_from_score(score, max_tokens=120))
    except Exception:
        pass

    if len(tokens) < 40:
        # Fallback classical piano pattern
        motif = [
            "C4", "E4", "G4", "C5", "B4", "A4", "G4", "F4",
            "E4", "G4", "C5", "E5", "D5", "C5", "B4", "G4",
            "A4", "C5", "E5", "A5", "G5", "F5", "E5", "D5",
            "C4.E4.G4", "G4", "F4.A4.C5", "E4", "D4.F4.A4", "G4.B4.D5", "C4.E4.G4", "C5",
        ]
        tokens = motif * 12
    return tokens


@st.cache_data(show_spinner=False)
def load_builtin_jazz():
    # Built-in Jazz II-V-I chord & melody sequences
    jazz_phrase = [
        "D4.F4.A4", "F4", "A4", "C5", "B4", "A4", "G4.B4.D5", "F4",
        "E4.G4.B4", "G4", "B4", "D5", "C5", "B4", "A4.C5.E5", "G4",
        "D4.F4.A4", "E4", "F4", "A4", "G4.B4.D5", "B4", "D5", "F5",
        "E5", "D5", "C5", "A4", "G4", "E4", "C4.E4.G4", "B4",
    ]
    return jazz_phrase * 14


def load_uploaded_midis(uploaded_files):
    tokens = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        try:
            score = converter.parse(tmp_path)
            tokens.extend(extract_tokens_from_score(score, max_tokens=300))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return tokens


# 3. Train LSTM & Generate New Music Sequence
def train_and_generate(tokens, epochs, num_generate, temperature, progress_bar):
    vocab = sorted(set(tokens))
    note_to_int = {n: i for i, n in enumerate(vocab)}
    int_to_note = {i: n for i, n in enumerate(vocab)}

    seq_len = min(16, max(4, len(tokens) // 6))
    inputs, targets = [], []
    for i in range(len(tokens) - seq_len):
        inputs.append([note_to_int[n] for n in tokens[i : i + seq_len]])
        targets.append(note_to_int[tokens[i + seq_len]])

    X = torch.tensor(inputs, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)

    model = MusicLSTM(vocab_size=len(vocab))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    batch_size = 32
    losses = []

    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(X))
        epoch_loss = 0.0
        batches = 0
        for i in range(0, len(X), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            output = model(X[idx])
            loss = criterion(output, y[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batches += 1
        losses.append(epoch_loss / max(1, batches))
        progress_bar.progress((epoch + 1) / epochs, text=f"Training LSTM... Epoch {epoch + 1}/{epochs}")

    # Generate new sequence from a random seed
    model.eval()
    start_idx = np.random.randint(0, len(inputs))
    pattern = list(inputs[start_idx])
    generated = []

    with torch.no_grad():
        for _ in range(num_generate):
            x_in = torch.tensor([pattern], dtype=torch.long)
            logits = model(x_in)[0] / max(0.2, temperature)
            probs = torch.softmax(logits, dim=-1).numpy()
            next_id = int(np.random.choice(len(vocab), p=probs))
            generated.append(int_to_note[next_id])
            pattern.append(next_id)
            pattern = pattern[1:]

    return generated, losses[-1]


# 4. Convert Generated Sequence to MIDI (.mid) and Playable Audio (.wav)
def tokens_to_midi_bytes(tokens, step_duration=0.5):
    output_stream = stream.Stream()
    output_stream.insert(0, instrument.Piano())
    offset = 0.0

    for tok in tokens:
        try:
            if "." in tok:
                c = chord.Chord(tok.split("."))
                c.offset = offset
                c.quarterLength = step_duration
                output_stream.append(c)
            else:
                n = note.Note(tok)
                n.offset = offset
                n.quarterLength = step_duration
                output_stream.append(n)
        except Exception:
            continue
        offset += step_duration

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp:
        tmp_path = tmp.name
    try:
        output_stream.write("midi", fp=tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def tokens_to_wav_bytes(tokens, note_duration=0.35, sample_rate=22050):
    audio_chunks = []
    t = np.linspace(0, note_duration, int(sample_rate * note_duration), endpoint=False)
    # Soft piano-like attack/decay envelope
    attack = int(0.015 * sample_rate)
    env = np.exp(-3.5 * t / note_duration)
    env[:attack] *= np.linspace(0, 1, attack)

    for tok in tokens:
        pitches = tok.split(".")
        wave_sum = np.zeros_like(t)
        valid = 0
        for p_str in pitches:
            try:
                freq = pitch.Pitch(p_str).frequency
                tone = (
                    0.65 * np.sin(2 * np.pi * freq * t)
                    + 0.25 * np.sin(2 * np.pi * (2 * freq) * t)
                    + 0.10 * np.sin(2 * np.pi * (3 * freq) * t)
                )
                wave_sum += tone
                valid += 1
            except Exception:
                continue
        if valid > 0:
            wave_sum = (wave_sum / valid) * env
        audio_chunks.append(wave_sum)

    full_audio = np.concatenate(audio_chunks) if audio_chunks else np.zeros(sample_rate)
    max_val = np.max(np.abs(full_audio)) or 1.0
    pcm = np.int16((full_audio / max_val) * 32767 * 0.85)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# --- UI ---
st.markdown(
    """
    <div class="hero">
        <h1>🎹 AI Music Generator</h1>
        <p>Train an LSTM neural network on MIDI note sequences and compose new music.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Step 1: Choose Dataset
st.subheader("1. Select Training Music")
dataset_choice = st.radio(
    "Choose a MIDI dataset:",
    ["Classical (Bach Chorales via music21)", "Jazz Progressions", "Upload Custom MIDI (.mid)"],
    horizontal=True,
)

uploaded_files = None
if dataset_choice == "Upload Custom MIDI (.mid)":
    uploaded_files = st.file_uploader(
        "Upload one or more .mid / .midi files",
        type=["mid", "midi"],
        accept_multiple_files=True,
    )

# Step 2: Model Controls
st.subheader("2. Configure & Generate")
c1, c2, c3 = st.columns(3)
with c1:
    epochs = st.slider("Training Epochs", min_value=10, max_value=60, value=25, step=5)
with c2:
    num_notes = st.slider("Notes to Generate", min_value=16, max_value=80, value=40, step=4)
with c3:
    temperature = st.slider("Creativity", min_value=0.5, max_value=1.5, value=1.0, step=0.1)

if st.button("🎵 Train LSTM & Generate Music", type="primary", use_container_width=True):
    with st.spinner("Preprocessing MIDI data with music21..."):
        if dataset_choice == "Classical (Bach Chorales via music21)":
            tokens = load_builtin_classical()
        elif dataset_choice == "Jazz Progressions":
            tokens = load_builtin_jazz()
        else:
            if not uploaded_files:
                st.warning("Please upload at least one .mid file first.")
                st.stop()
            tokens = load_uploaded_midis(uploaded_files)

    if len(tokens) < 20:
        st.error("Not enough notes found in the selected MIDI data. Try another file or preset.")
        st.stop()

    progress = st.progress(0.0, text="Starting LSTM training...")
    generated_tokens, final_loss = train_and_generate(
        tokens, epochs, num_notes, temperature, progress
    )
    progress.empty()

    midi_bytes = tokens_to_midi_bytes(generated_tokens)
    wav_bytes = tokens_to_wav_bytes(generated_tokens)

    st.session_state["music_result"] = {
        "tokens": generated_tokens,
        "loss": final_loss,
        "dataset_notes": len(tokens),
        "midi": midi_bytes,
        "wav": wav_bytes,
    }

# Step 3: Output Player & Downloads
if "music_result" in st.session_state:
    res = st.session_state["music_result"]
    st.markdown(
        f"""
        <div class="result-card">
            <strong>✅ Track Generated!</strong><br>
            Trained on <strong>{res['dataset_notes']}</strong> notes/chords • Final Loss: <strong>{res['loss']:.3f}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("3. Listen & Download")
    st.audio(res["wav"], format="audio/wav")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download MIDI (.mid)",
            data=res["midi"],
            file_name="ai_generated_music.mid",
            mime="audio/midi",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "⬇️ Download Audio (.wav)",
            data=res["wav"],
            file_name="ai_generated_music.wav",
            mime="audio/wav",
            use_container_width=True,
        )

    with st.expander("View Generated Note Sequence"):
        st.code("  ".join(res["tokens"]), language="text")