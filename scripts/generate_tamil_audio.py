"""Pre-generate Tamil voice cue MP3s with Microsoft Edge neural TTS.

Usage (from repo root):
    backend/.venv/bin/python scripts/generate_tamil_audio.py [--voice ta-IN-ValluvarNeural] [--force]

Reads cue text from frontend/src/audio/tamil_cues.json and writes
frontend/public/audio/ta/<cue_id>.mp3. Existing files are skipped unless --force.
"""

import argparse
import asyncio
import json
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent.parent
CUES_FILE = ROOT / "frontend" / "src" / "audio" / "tamil_cues.json"
OUT_DIR = ROOT / "frontend" / "public" / "audio" / "ta"


async def synth(cue_id: str, text: str, voice: str, rate: str, force: bool) -> str:
    out = OUT_DIR / f"{cue_id}.mp3"
    if out.exists() and not force:
        return f"skip  {cue_id}"
    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))
    return f"wrote {cue_id}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="ta-IN-PallaviNeural")
    parser.add_argument("--rate", default="-10%", help="Slightly slower speech is easier to follow mid-exercise")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cues: dict[str, dict[str, str]] = json.loads(CUES_FILE.read_text(encoding="utf-8"))
    sem = asyncio.Semaphore(4)

    async def run(cue_id: str, text: str) -> None:
        async with sem:
            print(await synth(cue_id, text, args.voice, args.rate, args.force))

    await asyncio.gather(*(run(cid, c["ta"]) for cid, c in cues.items()))
    print(f"{len(cues)} cues in {OUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
