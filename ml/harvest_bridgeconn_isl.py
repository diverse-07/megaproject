"""Stream bridgeconn/sign-dictionary-isl shards over HTTP and extract MediaPipe Holistic sequences
exclusively for high-frequency everyday ISL signs (skipping .mp4 videos and rare biblical nouns).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import tarfile
import time
import urllib.request

import numpy as np

from ml.features import extract_sequence_features
from ml.pose_reader import read_mediapipe_pose_bytes

EVERYDAY_LEMMAS: dict[str, set[str]] = {
    "help": {"help", "helps", "helped", "helping", "helper"},
    "good": {"good", "goodness", "better", "best"},
    "bad": {"bad", "evil", "wrong"},
    "happy": {"happy", "joy", "joyful", "glad", "rejoice"},
    "sad": {"sad", "sorrow", "weep", "cry", "grief"},
    "love": {"love", "loves", "loved", "loving"},
    "friend": {"friend", "friends", "friendship"},
    "family": {"family", "families"},
    "mother": {"mother", "mothers"},
    "father": {"father", "fathers"},
    "brother": {"brother", "brothers"},
    "sister": {"sister", "sisters"},
    "child": {"child", "children", "son", "daughter"},
    "man": {"man", "men"},
    "woman": {"woman", "women"},
    "people": {"people", "person", "crowd"},
    "home": {"home", "house"},
    "water": {"water", "waters"},
    "food": {"food", "bread", "meal"},
    "eat": {"eat", "eats", "ate", "eating"},
    "drink": {"drink", "drinks", "drank", "drinking"},
    "sleep": {"sleep", "sleeps", "slept", "sleeping"},
    "work": {"work", "works", "worked", "working"},
    "go": {"go", "goes", "going", "went"},
    "come": {"come", "comes", "coming", "came"},
    "give": {"give", "gives", "gave", "giving"},
    "take": {"take", "takes", "took", "taking"},
    "speak": {"speak", "speaks", "spoke", "talk", "say", "said"},
    "hear": {"hear", "hears", "heard", "listen", "listening"},
    "see": {"see", "sees", "saw", "look", "watch"},
    "know": {"know", "knows", "knew", "understand", "understood"},
    "think": {"think", "thinks", "thought"},
    "want": {"want", "wants", "wanted", "need", "needs", "needed"},
    "feel": {"feel", "feels", "felt"},
    "wait": {"wait", "waits", "waited", "waiting"},
    "stop": {"stop", "stops", "stopped"},
    "ask": {"ask", "asks", "asked", "question"},
    "answer": {"answer", "answers", "answered", "reply"},
    "read": {"read", "reads", "reading"},
    "write": {"write", "writes", "wrote", "writing"},
    "teach": {"teach", "teaches", "taught", "teacher"},
    "learn": {"learn", "learns", "learned"},
    "name": {"name", "names", "called"},
    "time": {"time", "times", "day", "days", "night", "morning", "today", "tomorrow"},
    "money": {"money", "pay", "paid", "buy", "sell", "price"},
    "sick": {"sick", "ill", "pain", "heal", "healed", "doctor", "medicine"},
    "yes": {"yes", "true", "amen", "agree"},
    "no": {"no", "not", "never", "nothing"},
    "please": {"please", "beg", "mercy"},
    "sorry": {"sorry", "forgive", "forgave", "repent"},
    "thank": {"thank", "thanks", "thankful", "praise"},
    "peace": {"peace", "calm", "quiet"},
    "afraid": {"afraid", "fear", "feared", "scared"},
    "angry": {"angry", "anger", "wrath"},
    "walk": {"walk", "walks", "walked", "walking"},
    "run": {"run", "runs", "ran", "running"},
    "sit": {"sit", "sits", "sat", "sitting"},
    "stand": {"stand", "stands", "stood", "standing"},
    "open": {"open", "opens", "opened", "door"},
    "close": {"close", "closed", "shut"},
    "she": {"she", "her"},
    "he": {"he", "him"},
    "we": {"we", "us"},
    "they": {"they", "them"},
    "you": {"you", "your"},
    "i": {"i", "me", "my"},
    "where": {"where"},
    "what": {"what"},
    "who": {"who"},
    "why": {"why"},
    "when": {"when"},
    "how": {"how"},
    "boat": {"boat", "ship"},
    "book": {"book", "books", "scroll"},
    "city": {"city", "town", "village"},
    "king": {"king", "queen"},
    "life": {"life", "live", "lived", "alive"},
    "light": {"light", "sun", "star"},
    "new": {"new", "young"},
    "old": {"old"},
    "big": {"big", "great", "large"},
    "small": {"small", "little"},
    "clean": {"clean", "pure", "wash"},
    "strong": {"strong", "power", "strength"},
    "weak": {"weak"},
    "call": {"call", "calling", "cry out"},
    "send": {"send", "sent"},
    "keep": {"keep", "kept", "hold"},
    "find": {"find", "found", "search"},
    "show": {"show", "showed"},
    "tell": {"tell", "told"},
    "believe": {"believe", "believed", "faith", "trust"},
    "hope": {"hope", "hoped"},
    "meet": {"meet", "met", "together"},
    "leave": {"leave", "left", "depart"},
    "stay": {"stay", "stayed", "remain"},
    "finish": {"finish", "finished", "end"},
    "start": {"start", "begin", "beginning"},
}

WORD_TO_LEMMA: dict[str, str] = {}
for _lemma, _forms in EVERYDAY_LEMMAS.items():
    for _w in _forms:
        WORD_TO_LEMMA[_w] = _lemma


def map_transcript_to_lemma(transcript: str) -> str | None:
    """Normalize a bridgeconn transcript string like `'help (2)'` to a canonical word or None."""
    base = transcript.lower().strip()
    base = re.sub(r"\([^)]*\)", "", base).strip()
    words = [re.sub(r"[^a-z]", "", w) for w in base.split()]
    words = [w for w in words if w]
    if not words or len(words) > 2:
        return None
    if len(words) == 1 and words[0] in WORD_TO_LEMMA:
        return WORD_TO_LEMMA[words[0]]
    joined = " ".join(words)
    if joined in WORD_TO_LEMMA:
        return WORD_TO_LEMMA[joined]
    return None


def _save_clip(
    out_dir: Path,
    shard_id: int,
    key: str,
    meta: dict,
    pose_bytes: bytes,
) -> dict | None:
    raw_txt = str(meta.get("transcript", {}).get("text", "")).strip()
    lemma = map_transcript_to_lemma(raw_txt)
    if lemma is None:
        return None

    seq = read_mediapipe_pose_bytes(pose_bytes)
    if seq.pose.shape[0] < 6:
        return None

    feats = extract_sequence_features(seq.pose, seq.left_hand, seq.right_hand)
    clip_dir = out_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_id = f"s{shard_id}_{key}"
    np.savez_compressed(
        clip_dir / f"{clip_id}.npz",
        features=feats,
        pose=seq.pose.astype(np.float16),
        left_hand=seq.left_hand.astype(np.float16),
        right_hand=seq.right_hand.astype(np.float16),
    )
    return {
        "clip_id": clip_id,
        "shard": shard_id,
        "raw_key": key,
        "transcript": raw_txt,
        "lemma": lemma,
        "frames": int(seq.pose.shape[0]),
        "fps": float(seq.fps),
    }


def process_shard(shard_id: int, out_dir: Path) -> list[dict]:
    url = f"https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl/resolve/main/shard_{shard_id:05d}-train.tar"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    pending_meta: dict[str, dict] = {}
    pending_pose: dict[str, bytes] = {}
    records: list[dict] = []
    t0 = time.time()

    with urllib.request.urlopen(req, timeout=120) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|*")
        for member in tf:
            name = member.name
            if not (name.endswith(".json") or name.endswith(".pose-mediapipe.pose")):
                continue
            key = name.split(".", 1)[0]
            file_obj = tf.extractfile(member)
            if file_obj is None:
                continue
            payload = file_obj.read()
            if name.endswith(".json"):
                pending_meta[key] = json.loads(payload)
            else:
                pending_pose[key] = payload

            if key in pending_meta and key in pending_pose:
                meta = pending_meta.pop(key)
                pose_bytes = pending_pose.pop(key)
                try:
                    rec = _save_clip(out_dir, shard_id, key, meta, pose_bytes)
                    if rec is not None:
                        records.append(rec)
                except Exception:
                    pass

    print(
        f"Shard {shard_id}: extracted {len(records)} everyday ISL clips in {time.time() - t0:.1f}s",
        flush=True,
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest everyday ISL clips from bridgeconn shards.")
    parser.add_argument("--shards", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/bridgeconn_isl"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_shard, sid, args.out_dir): sid for sid in args.shards}
        for fut in as_completed(futs):
            all_records.extend(fut.result())

    all_records.sort(key=lambda r: (r["lemma"], r["clip_id"]))
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"Total saved clips: {len(all_records)} -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
