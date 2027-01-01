"""Offline ranking audit on synthetic metadata, NOT E5 or human preference quality."""
import json
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import database
from app.recommendation import TasteProfile, rerank_candidates
from scripts.create_demo_fixture import build_demo

QUERIES = [
    ("piano", {"preferred_instruments": ["piano"], "preferred_moods": ["calm"], "excluded_genres": ["rock"]}, {"piano", "calm"}, {"rock"}),
    ("rock", {"preferred_genres": ["rock"], "preferred_instruments": ["guitar"], "excluded_genres": ["jazz"]}, {"rock", "guitar"}, {"jazz"}),
    ("jazz", {"preferred_genres": ["jazz"], "preferred_instruments": ["saxophone"]}, {"jazz", "saxophone"}, set()),
    ("pop", {"preferred_genres": ["k-pop"], "preferred_moods": ["bright"]}, {"k-pop", "bright"}, set()),
    ("hiphop", {"preferred_genres": ["hip hop"], "preferred_moods": ["rhythmic"], "excluded_genres": ["classical"]}, {"hip hop", "rhythmic"}, {"classical"}),
    ("classical", {"preferred_genres": ["classical"], "preferred_vocals": ["instrumental"]}, {"classical", "instrumental"}, set()),
]

def score_ranked(ids, relevant, conflicts, k=5):
    if k < 1 or len(set(ids)) != len(ids):
        raise ValueError("positive k and unique IDs required")
    ids = ids[:k]
    hits = [int(i in relevant) for i in ids]
    dcg = sum(v/math.log2(pos+2) for pos,v in enumerate(hits))
    ideal = sum(1/math.log2(pos+2) for pos in range(min(k,len(relevant))))
    return {"precision_at_5": sum(hits)/k, "recall_at_5": sum(hits)/len(relevant) if relevant else None,
            "ndcg_at_5": dcg/ideal if ideal else None, "excluded_count": sum(i in conflicts for i in ids),
            "returned_count": len(ids)}

def evaluate():
    with tempfile.TemporaryDirectory() as tmp:
        catalog, search = build_demo(Path(tmp))
        with patch.multiple(database, DB_PATH=catalog, SEARCH_DB_PATH=search):
            songs = [s for page in (1,2,3) for s in database.search_songs(page=page,page_size=24).songs]
    assert len(songs)==60 and len({s["song_id"] for s in songs})==60
    rows = []
    # Equal scores isolate metadata reranking (not actual semantic retrieval).
    candidates = [(s,0.5) for s in songs]
    for name, kwargs, wanted, banned in QUERIES:
        tags = {s["song_id"]:set(s["tags"]) for s in songs}
        relevant = {i for i,t in tags.items() if wanted<=t and not banned&t}
        conflicts = {i for i,t in tags.items() if banned&t}
        base = [s["song_id"] for s in songs[:5]]
        rank = [r.song["song_id"] for r in rerank_candidates(candidates,TasteProfile(**kwargs),5)]
        rows.append({"query":name,"relevant_count":len(relevant),"baseline":score_ranked(base,relevant,conflicts),
                     "reranked":score_ranked(rank,relevant,conflicts)})
    result={}
    for method in ("baseline","reranked"):
        result[method] = {k:sum(r[method][k] for r in rows)/len(rows)
                          for k in ("precision_at_5","recall_at_5","ndcg_at_5")}
        result[method]["excluded_total"] = sum(r[method]["excluded_count"] for r in rows)
    return {"scope":"60 synthetic metadata items; 6 predefined tag queries; equal candidate similarity / no model / no human ratings",
            "metrics":result,"queries":rows}

if __name__=="__main__":
    print(json.dumps(evaluate(),ensure_ascii=False,indent=2))
