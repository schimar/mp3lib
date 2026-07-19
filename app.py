#!/usr/bin/env python3
"""
mp3lib - Flask API server
Serves track data and chemistry scores to the web UI.
"""

import os
import json
import argparse
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder='static')

TRACKS = []
CACHE_FILE = 'library_cache.json'

def load_tracks(cache_file):
    global TRACKS, CACHE_FILE
    CACHE_FILE = cache_file
    if not os.path.exists(cache_file):
        print(f"Cache file not found: {cache_file}")
        print("Run: python3 analyze.py /path/to/music  first.")
        return []
    with open(cache_file) as f:
        data = json.load(f)
    TRACKS = [v for v in data.values() if 'error' not in v and v.get('bpm', 0) > 0]
    print(f"Loaded {len(TRACKS)} tracks from {cache_file}")
    return TRACKS


# ─── Helpers ─────────────────────────────────────────────────────────────────

from analyze import chemistry, camelot_harmony_score, bpm_score

def get_track_by_id(tid):
    for t in TRACKS:
        if t.get('id') == tid:
            return t
    return None


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/tracks')
def api_tracks():
    """Return all tracks with features (no MFCC to keep payload small)."""
    slim = []
    for t in TRACKS:
        slim.append({k: v for k, v in t.items() if k != 'mfcc_mean'})
    return jsonify(slim)

@app.route('/api/chemistry')
def api_chemistry():
    """Score a transition between two tracks."""
    a_id = request.args.get('a')
    b_id = request.args.get('b')
    intent = request.args.get('intent', 'maintain')
    a = get_track_by_id(a_id)
    b = get_track_by_id(b_id)
    if not a or not b:
        return jsonify({'error': 'Track not found'}), 404
    return jsonify(chemistry(a, b, intent))

@app.route('/api/suggestions')
def api_suggestions():
    """Get top N next-track suggestions for a given track."""
    tid = request.args.get('id')
    intent = request.args.get('intent', 'maintain')
    limit = int(request.args.get('limit', 10))
    track = get_track_by_id(tid)
    if not track:
        return jsonify({'error': 'Track not found'}), 404

    results = []
    for candidate in TRACKS:
        if candidate.get('id') == tid:
            continue
        chem = chemistry(track, candidate, intent)
        results.append({
            'track': {k: v for k, v in candidate.items() if k != 'mfcc_mean'},
            'chemistry': chem
        })

    results.sort(key=lambda x: x['chemistry']['score'], reverse=True)
    return jsonify(results[:limit])

@app.route('/api/graph')
def api_graph():
    """
    Return graph data: nodes (tracks) + edges (top compatible pairs).
    Capped at max_nodes to avoid O(n²) blocking on large libraries.
    """
    k = int(request.args.get('k', 3))
    intent = request.args.get('intent', 'maintain')
    max_nodes = int(request.args.get('max_nodes', 150))

    # Use a subset for the graph, but all tracks are still in sidebar/suggestions
    import random
    subset = TRACKS[:max_nodes]

    nodes = []
    for t in subset:
        nodes.append({
            'id': t['id'],
            'title': t.get('title', '?'),
            'artist': t.get('artist', '?'),
            'bpm': t.get('bpm', 0),
            'camelot': t.get('camelot', '?'),
            'energy': t.get('energy', 0),
            'mood': t.get('mood', 0.5),
            'mode': t.get('mode', 'major'),
            'brightness': t.get('brightness', 2000),
            'bass_weight': t.get('bass_weight', 0.3),
        })

    edges = []
    seen = set()
    for i, a in enumerate(subset):
        scores = []
        for j, b in enumerate(subset):
            if i == j:
                continue
            pair = tuple(sorted([a['id'], b['id']]))
            chem = chemistry(a, b, intent)
            scores.append((chem['score'], b['id'], pair))

        scores.sort(reverse=True)
        for score, b_id, pair in scores[:k]:
            if pair not in seen and score >= 50:
                seen.add(pair)
                edges.append({'source': a['id'], 'target': b_id, 'score': score})

    return jsonify({'nodes': nodes, 'edges': edges})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='mp3lib Web UI')
    parser.add_argument('--cache', default='library_cache.json', help='Cache file from analyze.py')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()

    load_tracks(args.cache)
    print(f"\nmp3lib running at http://localhost:{args.port}")
    app.run(host='0.0.0.0', port=args.port, debug=False)
