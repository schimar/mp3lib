#!/usr/bin/env python3
"""
DJ Library Analysis Engine
Extracts BPM, key (from Serato), energy, mood, brightness, bass weight, and groove.
Skips tracks not found in serato_keys.json.
If Serato data changes (key/BPM), updates cache in-place without re-analyzing audio.
"""

import os
import json
import hashlib
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import librosa
from mutagen.mp3 import MP3
from mutagen.id3 import ID3
import time

# ─── Serato key lookup ────────────────────────────────────────────────────────

def load_serato_keys(json_path='serato_keys.json'):
    if not os.path.exists(json_path):
        print(f"Warning: {json_path} not found — run parse_serato.py first")
        return {}
    with open(json_path) as f:
        return json.load(f)

def find_serato_entry(filepath, serato_keys):
    basename = os.path.basename(filepath)
    for path, data in serato_keys.items():
        if os.path.basename(path) == basename:
            return data
    return None

# ─── Camelot helpers ──────────────────────────────────────────────────────────

def camelot_harmony_score(c1, c2):
    c1, c2 = (c1 or '').strip(), (c2 or '').strip()
    if c1 == '?' or c2 == '?':
        return 0.5
    if c1 == c2:
        return 1.0
    n1, s1 = int(c1[:-1]), c1[-1]
    n2, s2 = int(c2[:-1]), c2[-1]
    num_diff = min(abs(n1 - n2), 12 - abs(n1 - n2))
    if n1 == n2 and s1 != s2:       return 0.85  # relative
    if s1 == s2 and num_diff == 1:  return 0.80  # adjacent
    if s1 == s2 and num_diff == 2:  return 0.55  # extended
    fwd = (n2 - n1 + 12) % 12
    if fwd == 7:                    return 0.65  # 5 down
    if fwd == 2:                    return 0.60  # 2 up
    # Soft distance-based falloff — penalized but not excluded
    return max(0.15, 0.45 - num_diff * 0.05)

def camelot_mode(camelot):
    if camelot and camelot != '?':
        return 'major' if camelot[-1] == 'B' else 'minor'
    return 'major'

# ─── Analysis ─────────────────────────────────────────────────────────────────

def analyze_track(filepath, serato_entry, duration_limit=90):
    result = {}

    # Metadata from ID3, fall back to Serato
    try:
        tags = ID3(filepath)
        result['title'] = str(tags.get('TIT2', '')) or serato_entry.get('title') or os.path.splitext(os.path.basename(filepath))[0]
        result['artist'] = str(tags.get('TPE1', '')) or serato_entry.get('artist', 'Unknown')
    except Exception:
        result['title'] = serato_entry.get('title') or os.path.splitext(os.path.basename(filepath))[0]
        result['artist'] = serato_entry.get('artist', 'Unknown')

    try:
        audio_info = MP3(filepath)
        result['duration'] = round(audio_info.info.length, 1)
        result['bitrate'] = audio_info.info.bitrate
    except Exception:
        result['duration'] = 0
        result['bitrate'] = 0

    result['filepath'] = filepath
    result['filename'] = os.path.basename(filepath)

    # Key + BPM from Serato
    result['camelot'] = serato_entry['camelot'].strip()
    result['mode'] = camelot_mode(serato_entry['camelot'])
    result['bpm'] = serato_entry.get('bpm', 0)

    # Load audio for librosa features
    try:
        y, sr = librosa.load(filepath, sr=22050, mono=True, duration=duration_limit)
    except Exception as e:
        result['error'] = str(e)
        return result

    # BPM fallback if Serato has none
    _, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    if not result['bpm']:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        result['bpm'] = round(float(tempo), 1)

    # ── Energy (RMS) ──
    rms = librosa.feature.rms(y=y)[0]
    result['energy'] = round(float(np.mean(rms)) * 100, 3)
    result['energy_variance'] = round(float(np.std(rms)) * 100, 3)

    # ── Spectral: brightness + bass weight ──
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    result['brightness'] = round(float(np.mean(spec_centroid)), 1)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    result['rolloff'] = round(float(np.mean(spec_rolloff)), 1)
    stft = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    result['bass_weight'] = round(float(stft[freqs < 250].mean() / (stft.mean() + 1e-8)), 3)

    # ── Groove ──
    if len(beat_frames) > 2:
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        intervals = np.diff(beat_times)
        result['groove'] = round(float(1.0 - min(np.std(intervals) / (np.mean(intervals) + 1e-8), 1.0)), 3)
    else:
        result['groove'] = 0.5

    # ── Mood ──
    brightness_norm = min(float(np.mean(spec_centroid)) / 4000, 1.0)
    mode_factor = 0.6 if result['mode'] == 'major' else 0.4
    result['mood'] = round(brightness_norm * 0.5 + mode_factor * 0.5, 3)

    # ── Vocal presence (ZCR) ──
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    result['vocal_zcr'] = round(float(np.mean(zcr)), 4)

    # ── MFCC timbre fingerprint ──
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    result['mfcc_mean'] = mfcc.mean(axis=1).tolist()

    return result


# ─── Chemistry Scoring ────────────────────────────────────────────────────────

def bpm_score(b1, b2):
    if b1 == 0 or b2 == 0: return 0.5
    ratio = max(min(b1,b2)/max(b1,b2), min(b1,b2*2)/max(b1,b2*2), min(b1*2,b2)/max(b1*2,b2))
    if ratio > 0.97: return 1.0
    if ratio > 0.94: return 0.85
    if ratio > 0.88: return 0.65
    if ratio > 0.80: return 0.40
    return max(0.0, ratio - 0.5)

def energy_transition_score(e1, e2, intent='maintain'):
    if e1 == 0: return 0.5
    delta = (e2 - e1) / (e1 + 1e-8)
    if intent == 'maintain':  return max(0.0, 1.0 - abs(delta) * 3)
    if intent == 'ramp_up':   return min(1.0, max(0.0, 0.5 + delta*2)) if delta > 0 else max(0.0, 0.5+delta)
    if intent == 'cool_down': return min(1.0, max(0.0, 0.5 - delta*2)) if delta < 0 else max(0.0, 0.5-delta)
    return min(1.0, abs(delta) * 2)

def texture_score(t1, t2):
    if not t1 or not t2: return 0.5
    v1, v2 = np.array(t1), np.array(t2)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return round(float((cos + 1) / 2), 3)

def mood_score(m1, m2):  return round(1.0 - abs(m1 - m2), 3)
def vocal_score(z1, z2): return round(max(0.0, 1.0 - abs(z1-z2)*20), 3)

def chemistry(track_a, track_b, intent='maintain'):
    weights = {
        'maintain':  {'harmony':0.25,'rhythm':0.25,'energy':0.20,'groove':0.10,'mood':0.12,'vocal':0.08},
        'ramp_up':   {'harmony':0.20,'rhythm':0.20,'energy':0.30,'groove':0.10,'mood':0.12,'vocal':0.08},
        'cool_down': {'harmony':0.20,'rhythm':0.20,'energy':0.30,'groove':0.10,'mood':0.12,'vocal':0.08},
        'surprise':  {'harmony':0.15,'rhythm':0.15,'energy':0.25,'groove':0.15,'mood':0.20,'vocal':0.10},
    }.get(intent, {'harmony':0.25,'rhythm':0.25,'energy':0.20,'groove':0.10,'mood':0.12,'vocal':0.08})

    scores = {
        'harmony': camelot_harmony_score(track_a.get('camelot','?'), track_b.get('camelot','?')),
        'rhythm':  bpm_score(track_a.get('bpm',0), track_b.get('bpm',0)),
        'energy':  energy_transition_score(track_a.get('energy',0), track_b.get('energy',0), intent),
        'groove':  (track_a.get('groove',0.5) + track_b.get('groove',0.5)) / 2,
        'mood':    mood_score(track_a.get('mood',0.5), track_b.get('mood',0.5)),
        'vocal':   vocal_score(track_a.get('vocal_zcr',0.05), track_b.get('vocal_zcr',0.05)),
    }
    tex = texture_score(track_a.get('mfcc_mean'), track_b.get('mfcc_mean'))
    overall = round(min(1.0, sum(scores[k]*weights[k] for k in scores) * (0.9+tex*0.2)) * 100, 1)
    return {
        'score': overall,
        'dimensions': {k: round(v*100,1) for k,v in scores.items()},
        'texture_modifier': round(0.9+tex*0.2, 3),
        'intent': intent,
    }


# ─── CLI ──────────────────────────────────────────────────────────────────────

def scan_library(folder, cache_file='library_cache.json', serato_keys_file='serato_keys.json', force=False):
    serato_keys = load_serato_keys(serato_keys_file)
    if not serato_keys:
        print("No Serato keys loaded — aborting.")
        return []

    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cache = json.load(f)

    # Always deduplicate by filename — keep entry with mfcc_mean (fully analyzed)
    seen_basenames = {}
    to_delete = []
    for fid, entry in cache.items():
        bn = os.path.basename(entry.get('filepath', entry.get('filename', '')))
        if not bn:
            continue
        if bn in seen_basenames:
            prev_fid = seen_basenames[bn]
            if cache[fid].get('mfcc_mean'):
                to_delete.append(prev_fid)
                seen_basenames[bn] = fid
            else:
                to_delete.append(fid)
        else:
            seen_basenames[bn] = fid
    for fid in to_delete:
        del cache[fid]
    if to_delete:
        print(f"Removed {len(to_delete)} duplicate cache entries.")
        with open(cache_file, 'w') as f:
            json.dump(cache, f, indent=2)

    audio_files = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith(('.mp3', '.flac', '.wav', '.aiff', '.m4a')):
                audio_files.append(os.path.join(root, fn))

    print(f"Found {len(audio_files)} audio files. Checking against Serato keys...")
    skipped = 0
    updated = 0
    results = []

    for i, path in enumerate(audio_files):
        serato_entry = find_serato_entry(path, serato_keys)
        if not serato_entry:
            skipped += 1
            continue

        fid = hashlib.md5(path.encode()).hexdigest()

        if fid in cache and not force:
            cached = cache[fid]
            # Check if Serato data has changed — update in-place without re-analyzing
            changed = False
            if cached.get('camelot') != serato_entry['camelot']:
                cached['camelot'] = serato_entry['camelot']
                cached['mode'] = camelot_mode(serato_entry['camelot'])
                changed = True
            if serato_entry.get('bpm') and cached.get('bpm') != serato_entry['bpm']:
                cached['bpm'] = serato_entry['bpm']
                changed = True
            if changed:
                cache[fid] = cached
                updated += 1
                print(f"  [{i+1}/{len(audio_files)}] (updated) {os.path.basename(path)} → key={cached['camelot']} bpm={cached['bpm']}")
            else:
                print(f"  [{i+1}/{len(audio_files)}] (cached) {os.path.basename(path)}")
            results.append(cache[fid])
        else:
            print(f"  [{i+1}/{len(audio_files)}] Analyzing: {os.path.basename(path)}")
            t0 = time.time()
            data = analyze_track(path, serato_entry)
            data['id'] = fid
            elapsed = time.time() - t0
            energy = data.get('energy', 0) or 0
            print(f"    → BPM: {data.get('bpm','?')}  Key: {data.get('camelot','?')}  Energy: {energy:.2f}  [{elapsed:.1f}s]")
            cache[fid] = data
            results.append(data)
            with open(cache_file, 'w') as f:
                json.dump(cache, f, indent=2)

    # Final dedup of cache before writing
    seen_final = {}
    to_delete_final = []
    for fid, entry in cache.items():
        bn = os.path.basename(entry.get('filepath', entry.get('filename', '')))
        if not bn:
            continue
        if bn in seen_final:
            prev = seen_final[bn]
            if cache[fid].get('mfcc_mean'):
                to_delete_final.append(prev)
                seen_final[bn] = fid
            else:
                to_delete_final.append(fid)
        else:
            seen_final[bn] = fid
    for fid in to_delete_final:
        del cache[fid]
    if to_delete_final:
        print(f"Final dedup removed {len(to_delete_final)} duplicate entries.")

    with open(cache_file, 'w') as f:
        json.dump(cache, f, indent=2)

    print(f"\nDone. {len(results)} tracks, {updated} updated from Serato, {skipped} skipped (not in Serato).")
    print(f"Cache saved to {cache_file}")
    return results



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='mp3lib - DJ Library Analyzer')
    parser.add_argument('folder', help='Folder containing your music files')
    parser.add_argument('--cache', default='library_cache.json')
    parser.add_argument('--serato-keys', default='serato_keys.json')
    parser.add_argument('--force', action='store_true', help='Re-analyze all tracks')
    args = parser.parse_args()

    tracks = scan_library(args.folder, args.cache, args.serato_keys, args.force)
    print(f"\nAnalyzed {len(tracks)} tracks.")
    print(f"Run: python3 app.py --cache {args.cache}  to launch the web UI")
