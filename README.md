# mp3lib

A local DJ analysis tool that combines Serato's key/BPM data with audio feature extraction to score track compatibility and suggest what to play next.

## What it does

- **Uses Serato's own key and BPM** — no re-detection, no guessing
- **Analyzes every track** for energy, mood, brightness, bass weight, groove, and timbre
- **Scores transitions** across 6 dimensions: harmony, rhythm, energy, groove, mood, vocal compatibility
- **Suggests next tracks** based on your selected intent: Maintain / Ramp Up / Cool Down / Surprise
- **Visualizes your library** as an interactive force graph
- **Skips tracks not in Serato** — if you won't DJ with it, it's not in the tool
- **Caches results** so each track is only analyzed once

## Setup

### 1. Install Python dependencies

```bash
pip install librosa mutagen flask numpy scipy scikit-learn
```

### 2. Export Serato keys from your Mac

Copy `database V2` from `~/Music/_Serato_/` on your Mac to Ubuntu (via USB), put it in the same folder as `analyze.py`, then run:

```bash
python3 parse_serato.py
```

This creates `serato_keys.json` with key and BPM for all your Serato tracks. Copy this file to your Ubuntu machine alongside `analyze.py`.

### 3. Analyze your library

```bash
python3 analyze.py /path/to/your/music
```

Tracks not found in `serato_keys.json` are skipped. Results are cached to `library_cache.json` — subsequent runs only analyze new files.

```bash
# Custom file locations:
python3 analyze.py /path/to/music --serato-keys /path/to/serato_keys.json --cache my_cache.json

# Force re-analyze everything:
python3 analyze.py /path/to/music --force
```

### 4. Launch the web UI

```bash
python3 app.py
# → open http://localhost:5000
```

```bash
# Custom cache or port:
python3 app.py --cache library_cache.json --port 8080
```

## Keeping it up to date

When you add new tracks in Serato:
1. Copy the updated `database V2` from your Mac to Ubuntu, then re-run `parse_serato.py`
2. Copy the new `serato_keys.json` to Ubuntu
3. Re-run `analyze.py` — only the new tracks will be analyzed

## How the chemistry scoring works

| Dimension | What it measures |
|-----------|-----------------|
| **Harmony** | Camelot wheel compatibility |
| **Rhythm** | BPM closeness + half/double time detection |
| **Energy** | RMS energy change vs. your DJ intent |
| **Groove** | Beat consistency of both tracks |
| **Mood** | Emotional tone shift (bright vs dark, major vs minor) |
| **Vocal** | Zero-crossing rate similarity (vocal clash detection) |
| **Texture** | MFCC cosine similarity applied as ±10% modifier |

### Intent modes

- **Maintain** — weights harmony + rhythm highest
- **Ramp Up** — rewards upward energy movement
- **Cool Down** — rewards downward energy movement
- **Surprise** — rewards contrast in mood and energy

### Key rules (harmony filter)

Toggle which Camelot relationships count as compatible:

- **Same** — exact key match
- **Relative** — same number, A↔B (relative major/minor)
- **±1** — adjacent step on wheel (classic energy shift)
- **5↓** — 5 steps down (tension)
- **2↑** — 2 steps forward (creative tension)
- **±2** — extended compatibility
