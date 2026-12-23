"""Turns the demo recordings into the final videos, with subtitles and a reading sheet.

Input (from `npm run demo:record` in frontend/): docs/demo/video/raw/<part>.webm, <part>.timeline.json
and title.png. Output, in docs/demo/video/:

- part1.mp4 ... part4.mp4 and demo_full.mp4 (title card + the four parts): H.264, 30 fps, 1080p;
- the same with burned-in subtitles: part1_subtitled.mp4 ... demo_full_subtitled.mp4;
- the subtitles as ASS (styled) and SRT, per part and for the full video;
- voiceover_script.md: every cue with its start time, grouped by part.

Steps per part:
1. Sync: the recording starts black and turns white at timeline t = 0; ffmpeg's blackdetect finds
   that frame, which maps the recorder's clock onto the video's.
2. Cuts: the page-load waits the recorder logged are cut out when longer than 0.6 s (a short
   moment of each is kept), as are the black start and anything after the last cue.
3. Subtitles: one cue per sentence, at most 2 lines; a cue moves to the top of the frame when its
   bottom band would cover the element the step points at, or the cursor.
4. ffmpeg renders the plain and the subtitled MP4 (libx264 -preset veryfast, libass with the TeX
   Gyre Pagella font).

Run from the repository root:  python scripts/demo_video.py
Every cue text must appear verbatim in docs/demo/DEMO_SCRIPT.md, so the script and the video agree.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "docs" / "demo" / "video"
RAW_DIR = VIDEO_DIR / "raw"
SCRIPT = ROOT / "docs" / "demo" / "DEMO_SCRIPT.md"
FONTS_DIR = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
FONT_NAME = "TeX Gyre Pagella"

PARTS = ["part1", "part2", "part3", "part4"]
PART_TITLES = {
    "title": "Title card",
    "part1": "Part 1: how interests are identified",
    "part2": "Part 2: explanations, the Assistant and the comparison of methods",
    "part3": "Part 3: advanced strategies and cold start",
    "part4": "Part 4: the living dataset and the Research Map",
}
TITLE_SECONDS = 15.0
TITLE_CUES = [
    "Hello, I am Roua Smida, and this is ResearchHub, a paper recommender that explains every recommendation.",
    "It is built on CiteULike-a, and follows three researchers: Amira, Salma and Youssef.",
]

WORDS_PER_SECOND = 2.4
MIN_CUE_SECONDS = 1.5
CUE_GAP_SECONDS = 0.3
CUT_IF_LONGER = 0.6  # waits shorter than this stay in the video
KEEP_BEFORE_CUT = 0.2  # seconds kept at the start of a cut wait
KEEP_AFTER_CUT = 0.15  # and at its end
TAIL_SECONDS = 1.2  # kept after the last cue of a part

WIDTH, HEIGHT, FPS = 1920, 1080, 30
FONT_SIZE = 44
LINE_CHARS = 80
MARGIN_V = 60
BOX_PADDING = 14
LINE_HEIGHT = 54  # Pagella at 44 px, measured on a rendered frame
CHAR_WIDTH = 20.5  # mean advance of Pagella at 44 px, for the cue's width


@dataclass
class Cue:
    start: float
    end: float
    text: str
    top: bool = False

    @property
    def lines(self) -> list[str]:
        return wrap(self.text)


def wrap(text: str) -> list[str]:
    """Breaks a cue into one line, or two lines of balanced length (each at most ~80 characters)."""
    if len(text) <= LINE_CHARS:
        return [text]
    words = text.split()
    best = None
    for split in range(1, len(words)):
        first, second = " ".join(words[:split]), " ".join(words[split:])
        score = abs(len(first) - len(second))
        if best is None or score < best[0]:
            best = (score, first, second)
    lines = [best[1], best[2]]
    if max(len(line) for line in lines) > LINE_CHARS + 4:
        raise ValueError(f"cue does not fit on 2 lines of {LINE_CHARS} characters: {text}")
    return lines


def run(command: list[str]) -> str:
    """Runs a command and returns its stderr (ffmpeg reports there); fails loudly."""
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:3])} failed:\n{result.stderr[-2000:]}")
    return result.stderr


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def marker_time(webm: Path) -> float:
    """Video time at which the black sync screen turns white (timeline t = 0)."""
    log = run(["ffmpeg", "-hide_banner", "-i", str(webm), "-t", "8", "-vf", "blackdetect=d=0.3:pix_th=0.10", "-an", "-f", "null", "-"])
    match = re.search(r"black_start:([\d.]+) black_end:([\d.]+)", log)
    if not match or float(match.group(1)) > 0.3:
        raise RuntimeError(f"{webm.name}: no black sync screen at the start")
    return float(match.group(2))


def keep_segments(timeline: dict, offset: float) -> list[tuple[float, float]]:
    """The parts of the raw video to keep, in video seconds: from the first loaded page to the last cue."""
    waits = [event for event in timeline["events"] if event["type"] == "wait"]
    cues = [event for event in timeline["events"] if event["type"] == "cue"]
    head = waits[0]["end"] - 0.1  # the login page has loaded
    tail = min(timeline["end"], max(cue["end"] for cue in cues) + TAIL_SECONDS)
    segments, start = [], head
    for wait in waits[1:]:
        if wait["end"] - wait["start"] <= CUT_IF_LONGER:
            continue
        cut_from, cut_to = wait["start"] + KEEP_BEFORE_CUT, wait["end"] - KEEP_AFTER_CUT
        if cut_from > start:
            segments.append((start, cut_from))
        start = max(start, cut_to)
    segments.append((start, tail))
    return [(a + offset, b + offset) for a, b in segments if b - a > 0.05]


def to_output(time: float, segments: list[tuple[float, float]]) -> float:
    """Maps a raw-video time to the cut video's time."""
    elapsed = 0.0
    for a, b in segments:
        if time < a:
            return elapsed
        if time <= b:
            return elapsed + time - a
        elapsed += b - a
    return elapsed


def covers(cue: Cue, event: dict) -> bool:
    """Would this cue's bottom band cover the element its step points at, or the cursor?"""
    height = len(cue.lines) * LINE_HEIGHT + 2 * BOX_PADDING
    band_top, band_bottom = HEIGHT - MARGIN_V - height - 6, HEIGHT - MARGIN_V + BOX_PADDING + 6
    half_width = max(len(line) for line in cue.lines) * CHAR_WIDTH / 2 + BOX_PADDING
    band_left, band_right = WIDTH / 2 - half_width, WIDTH / 2 + half_width
    boxes = []
    if event.get("focus"):
        focus = event["focus"]
        boxes.append((focus["x"], focus["y"], focus["x"] + focus["w"], focus["y"] + focus["h"]))
    cursor = event["cursor"]
    boxes.append((cursor["x"] - 16, cursor["y"] - 16, cursor["x"] + 16, cursor["y"] + 16))
    return any(x1 > band_left and x0 < band_right and y1 > band_top and y0 < band_bottom for x0, y0, x1, y1 in boxes)


def part_cues(timeline: dict, segments: list[tuple[float, float]], offset: float) -> list[Cue]:
    cues = []
    for event in timeline["events"]:
        if event["type"] != "cue":
            continue
        cue = Cue(to_output(event["start"] + offset, segments), to_output(event["end"] + offset, segments), event["text"])
        cue.top = event.get("position") == "top" or (event.get("position") != "bottom" and covers(cue, event))
        cues.append(cue)
    for before, after in zip(cues, cues[1:]):
        if after.start < before.end:
            raise RuntimeError(f"overlapping cues: {before.text!r} / {after.text!r}")
    return cues


def title_cues() -> list[Cue]:
    cues, time = [], 0.8
    for text in TITLE_CUES:
        seconds = max(MIN_CUE_SECONDS, len(text.split()) / WORDS_PER_SECOND)
        cues.append(Cue(time, time + seconds, text))
        time += seconds + CUE_GAP_SECONDS
    if time > TITLE_SECONDS - 0.5:
        raise RuntimeError("the title narration does not fit in the title card")
    return cues


# ------------------------------------------------------------------ subtitle files

def ass_time(seconds: float) -> str:
    centis = round(seconds * 100)
    return f"{centis // 360000}:{centis // 6000 % 60:02d}:{centis // 100 % 60:02d}.{centis % 100:02d}"


def srt_time(seconds: float) -> str:
    millis = round(seconds * 1000)
    return f"{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}"


def write_ass(cues: list[Cue], path: Path) -> None:
    """Off-white Pagella on one dark band per cue (BorderStyle 4: a box in BackColour), bottom or top centre."""
    # ASS colours are &HAABBGGRR with AA = transparency: #F4F1EA text, #16181D at 80% opacity (AA = 0x33).
    # The glyph outline is fully transparent: with BorderStyle 4 it would draw dark halos over the band.
    style = (f"{FONT_NAME},{FONT_SIZE},&H00EAF1F4,&H00EAF1F4,&HFF000000,&H331D1816,0,0,0,0,100,100,0,0,"
             f"4,{BOX_PADDING},0,{{align}},120,120,{MARGIN_V},1")
    header = textwrap.dedent(f"""\
        [Script Info]
        ScriptType: v4.00+
        PlayResX: {WIDTH}
        PlayResY: {HEIGHT}
        WrapStyle: 2
        ScaledBorderAndShadow: yes

        [V4+ Styles]
        Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
        Style: Bottom,{style.format(align=2)}
        Style: Top,{style.format(align=8)}

        [Events]
        Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
        """)
    newline = "\\N"  # an ASS line break
    events = [f"Dialogue: 0,{ass_time(c.start)},{ass_time(c.end)},{'Top' if c.top else 'Bottom'},,0,0,0,,{newline.join(c.lines)}"
              for c in cues]
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def write_srt(cues: list[Cue], path: Path) -> None:
    blocks = [f"{n}\n{srt_time(c.start)} --> {srt_time(c.end)}\n" + "\n".join(c.lines) for n, c in enumerate(cues, 1)]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ rendering

ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
          "-profile:v", "high", "-movflags", "+faststart", "-an"]


def subtitle_filter(ass: Path) -> str:
    return f"ass=filename='{ass}':fontsdir='{FONTS_DIR}'"


def render_part(webm: Path, segments: list[tuple[float, float]], out: Path, ass: Path | None) -> None:
    select = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in segments)
    chain = f"fps={FPS},select='{select}',setpts=N/{FPS}/TB,scale={WIDTH}:{HEIGHT}"
    if ass:
        chain += "," + subtitle_filter(ass)
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(webm), "-vf", chain, *ENCODE, str(out)])


def render_title(png: Path, out: Path, ass: Path | None) -> None:
    chain = f"scale={WIDTH}:{HEIGHT},format=yuv420p,fade=t=in:st=0:d=0.6,fade=t=out:st={TITLE_SECONDS - 0.5}:d=0.5"
    if ass:
        chain += "," + subtitle_filter(ass)
    run(["ffmpeg", "-y", "-hide_banner", "-loop", "1", "-framerate", str(FPS), "-t", str(TITLE_SECONDS), "-i", str(png),
         "-vf", chain, *ENCODE, str(out)])


def concat(inputs: list[Path], out: Path) -> None:
    listing = RAW_DIR / f"{out.stem}.concat.txt"
    listing.write_text("".join(f"file '{path}'\n" for path in inputs))
    run(["ffmpeg", "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
         "-movflags", "+faststart", str(out)])


# ------------------------------------------------------------------ reading sheet and checks

def mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def write_voiceover(sections: list[tuple[str, float, list[Cue]]], lengths: dict[str, float], path: Path) -> None:
    lines = [
        "# Voice-over reading sheet",
        "",
        "Generated by `scripts/demo_video.py` from the recording timelines; do not edit by hand.",
        "Each cue is one sentence, on screen for its speaking time at 2.4 words per second.",
        "*Part* is the time in that part's own video (`partN.mp4`); *Full* is the time in `demo_full.mp4`.",
        "",
        "| Section | Length | Starts in the full video |",
        "|---|---|---|",
    ]
    for name, start, _ in sections:
        lines.append(f"| {PART_TITLES[name]} | {mmss(lengths[name])} | {mmss(start)} |")
    lines.append(f"| **Total** | **{mmss(sum(lengths.values()))}** | |")
    for name, start, cues in sections:
        lines += ["", f"## {PART_TITLES[name]}", "", "| Part | Full | Say |", "|---|---|---|"]
        lines += [f"| {mmss(c.start)} | {mmss(c.start + start)} | {c.text} |" for c in cues]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_against_script(texts: list[str]) -> None:
    """Every cue must appear verbatim in DEMO_SCRIPT.md (straight or typographic apostrophes)."""
    script = SCRIPT.read_text(encoding="utf-8").replace("’", "'")
    missing = [text for text in texts if text.replace("’", "'") not in script]
    if missing:
        raise RuntimeError("cues missing from DEMO_SCRIPT.md:\n- " + "\n- ".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="*", default=PARTS, help="render only these parts (the full video needs all four)")
    parser.add_argument("--draft", action="store_true", help="skip the check against DEMO_SCRIPT.md")
    args = parser.parse_args()
    if args.draft:
        global check_against_script
        check_against_script = lambda texts: None  # noqa: E731
    sections: list[tuple[str, float, list[Cue]]] = []
    lengths: dict[str, float] = {}
    plain, subtitled = [], []

    cues = title_cues()
    check_against_script([c.text for c in cues])
    write_ass(cues, VIDEO_DIR / "title.ass")
    render_title(RAW_DIR / "title.png", RAW_DIR / "title.mp4", None)
    render_title(RAW_DIR / "title.png", RAW_DIR / "title_subtitled.mp4", VIDEO_DIR / "title.ass")
    plain.append(RAW_DIR / "title.mp4")
    subtitled.append(RAW_DIR / "title_subtitled.mp4")
    lengths["title"] = duration(RAW_DIR / "title.mp4")
    sections.append(("title", 0.0, cues))
    elapsed = lengths["title"]

    for part in args.parts:
        timeline = json.loads((RAW_DIR / f"{part}.timeline.json").read_text())
        webm = RAW_DIR / f"{part}.webm"
        offset = marker_time(webm)
        segments = keep_segments(timeline, offset)
        cues = part_cues(timeline, segments, offset)
        check_against_script([c.text for c in cues])
        ass, srt = VIDEO_DIR / f"{part}.ass", VIDEO_DIR / f"{part}.srt"
        write_ass(cues, ass)
        write_srt(cues, srt)
        render_part(webm, segments, VIDEO_DIR / f"{part}.mp4", None)
        render_part(webm, segments, VIDEO_DIR / f"{part}_subtitled.mp4", ass)
        plain.append(VIDEO_DIR / f"{part}.mp4")
        subtitled.append(VIDEO_DIR / f"{part}_subtitled.mp4")
        lengths[part] = duration(VIDEO_DIR / f"{part}.mp4")
        sections.append((part, elapsed, cues))
        cut = sum(b - a for a, b in segments)
        print(f"{part}: {lengths[part]:6.1f} s ({len(cues)} cues, sync at {offset:.2f} s, "
              f"{len(segments) - 1} cuts, {sum(1 for c in cues if c.top)} cues on top, kept {cut:.1f} s)")
        elapsed += lengths[part]

    if args.parts != PARTS:
        return
    full_cues = [Cue(c.start + start, c.end + start, c.text, c.top) for _, start, cues in sections for c in cues]
    write_ass(full_cues, VIDEO_DIR / "demo_full.ass")
    write_srt(full_cues, VIDEO_DIR / "demo_full.srt")
    concat(plain, VIDEO_DIR / "demo_full.mp4")
    concat(subtitled, VIDEO_DIR / "demo_full_subtitled.mp4")
    write_voiceover(sections, lengths, VIDEO_DIR / "voiceover_script.md")

    total = duration(VIDEO_DIR / "demo_full.mp4")
    print(f"title: {lengths['title']:.1f} s")
    verdict = "OK" if 580 <= total <= 595 else ("TOO LONG" if total > 595 else "TOO SHORT")
    print(f"total: {total:.1f} s = {mmss(total)} (wanted 9:40-9:55 = 580-595 s): {verdict}")


if __name__ == "__main__":
    main()
