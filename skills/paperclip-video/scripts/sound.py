"""Original procedural music/ambience and timed paper foley, mixed offline at 48 kHz."""

from array import array
import math
import random
import subprocess
import sys
import wave

from manifest import frame_at

RATE = 48000
SCORES = {
    # Written phrases: bass, two chord tones, then a two-note melody.
    "gentle": [
        (48, 55, 64, 67, 64),
        (45, 52, 60, 64, 60),
        (41, 48, 57, 60, 62),
        (43, 50, 59, 62, 67),
    ],
    "wonder": [
        (50, 57, 64, 66, 69),
        (47, 54, 62, 69, 66),
        (43, 50, 59, 66, 64),
        (45, 52, 61, 64, 62),
    ],
    "dusk": [
        (45, 52, 60, 64, 60),
        (41, 48, 57, 60, 57),
        (38, 45, 53, 57, 60),
        (40, 47, 56, 59, 57),
    ],
}


def stereo(buffer, start, samples, volume, pan: float = 0, room: float = 0):
    offset = round(start * RATE) * 2
    angle = (pan + 1) * math.pi / 4
    left, right = math.cos(angle) * volume, math.sin(angle) * volume
    end = min(len(samples), (len(buffer) - offset) // 2)
    echo = round(0.064 * RATE) * 2
    for i in range(end):
        sample = samples[i]
        j = offset + 2 * i
        buffer[j] += sample * left
        buffer[j + 1] += sample * right
        if room and j + echo + 1 < len(buffer):
            buffer[j + echo] += sample * room * right
            buffer[j + echo + 1] += sample * room * left


def piano(midi, bell=False):
    frequency = 440 * 2 ** ((midi - 69) / 12)
    attack, decay, span = (0.006, 0.25, 1.0) if bell else (0.013, 0.46, 1.62)
    weights = (
        ((1, 0.65), (2.01, 0.15), (2.99, 0.085), (4.04, 0.04))
        if bell
        else (
            (1, 0.53),
            (1.003, 0.19),
            (0.997, 0.15),
            (2.002, 0.095),
            (3.003, 0.031),
            (3.996, 0.013),
        )
    )
    freqs = [(math.tau * frequency * ratio / RATE, weight) for ratio, weight in weights]
    return [
        sum(weight * math.sin(step * i) for step, weight in freqs)
        * min(1, i / (RATE * attack), (span - i / RATE) / 0.13)
        * math.exp(-i / (RATE * decay))
        for i in range(int(RATE * span))
    ]


def score(buffer, duration, mood, tempo):
    motif = SCORES[mood]
    beat = 60 / tempo
    cache = {}
    for bar in range(math.ceil(duration / (4 * beat))):
        phrase = motif[bar % len(motif)]
        for i, (slot, level, pan) in enumerate(
            (
                (0, 0.27, -0.17),
                (0.6, 0.16, -0.12),
                (1.16, 0.17, 0.02),
                (1.8, 0.22, 0.22),
                (2.8, 0.17, 0.11),
            )
        ):
            t = (bar * 4 + slot) * beat + 0.055
            if t >= duration - 0.05:
                continue
            note = phrase[i]
            if note not in cache:
                cache[note] = piano(note)
            stereo(buffer, t, cache[note], level, pan, room=0.16)


def atmosphere(buffer, kind, seed):
    rng = random.Random(seed)
    low = mid = 0.0
    for i in range(0, len(buffer), 2):
        t = i / (2 * RATE)
        white = rng.uniform(-1, 1)
        low += 0.013 * (white - low)
        mid += 0.12 * (white - mid)
        if kind == "coast":
            val = (0.7 * low + 0.3 * mid) * (0.14 + 0.095 * math.sin(t * 1.7 + 0.5))
        elif kind == "rain":
            val = 0.10 * mid + 0.013 * white
        else:
            val = low * (0.115 + 0.04 * math.sin(t * 0.95))
        p = 0.07 * math.sin(t * 0.6)
        buffer[i] += val * (1 - p)
        buffer[i + 1] += val * (1 + p)


def foley_cues(job):
    cues = [dict(cue) for cue in job.get("audio", {}).get("events", [])]
    auto = sorted(
        (
            (frame_at(obj["fold"]["t"], job["render"]["fps"], job["frames"]), obj)
            for obj in job["objects"]
            if "fold" in obj and obj["fold"].get("foley", True)
        ),
        key=lambda item: item[0],
    )
    # Keep one large flap per beat; explicit cues are never dropped.
    groups = []
    for frame, obj in auto:
        t = (frame - 1) / job["render"]["fps"]
        if groups and t - groups[-1][0][0] < 0.52:
            groups[-1].append((t, obj))
        else:
            groups.append([(t, obj)])
    for group in groups:
        t, obj = max(group, key=lambda p: p[1]["height"])
        if not any(c["kind"] == "flap" and abs(c["t"] - t) < 0.28 for c in cues):
            cues.append(
                dict(
                    t=t,
                    kind="flap",
                    gain=0.9,
                    pan=max(-0.4, min(0.4, obj["position"][0] / 10)),
                )
            )
    return sorted(cues, key=lambda c: c["t"])


def paper_noise(kind, seed):
    rng = random.Random(seed)
    span, decay, band = {
        "flap": (0.28, 0.067, 0.19),
        "tap": (0.14, 0.024, 0.09),
        "rustle": (0.47, 0.16, 0.23),
    }[kind]
    samples = []
    low = high_baseline = 0.0
    for i in range(round(span * RATE)):
        t = i / RATE
        white = rng.uniform(-1, 1)
        low += band * (white - low)
        high_baseline += 0.022 * (low - high_baseline)
        cluster = (0.4 + 0.6 * abs(math.sin(t * 125 + 0.4))) if kind == "rustle" else 1
        env = min(1, t / 0.006, (span - t) / 0.025) * math.exp(-t / decay) * cluster
        samples.append((low - 0.86 * high_baseline) * env)
    peak = max(map(abs, samples))
    return [v / peak for v in samples] if peak else samples


def pcm(buffer, track, ffmpeg):
    start = round(track.get("t", 0) * RATE)
    count = (len(buffer) // 2) - start
    if count <= 0:
        return
    loop = ["-stream_loop", "-1"] if track.get("loop") else []
    command = [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *loop,
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(track["source"]),
        "-map",
        "0:a:0",
        "-t",
        f"{count / RATE:.9f}",
        "-ac",
        "2",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode or not result.stdout:
        raise ValueError(
            f"Cannot decode audio {track['source']}: {result.stderr.decode('utf-8', 'replace').strip()}"
        )
    samples = array("f")
    samples.frombytes(result.stdout)
    if sys.byteorder != "little":
        samples.byteswap()
    gain = 10 ** (track.get("gain_db", -12) / 20)
    for i, value in enumerate(samples[: count * 2]):
        if math.isfinite(value):
            buffer[start * 2 + i] += max(-4, min(4, value)) * gain


def make_audio(job, filename, ffmpeg):
    audio = job.get("audio", {})
    if audio.get("mute"):
        return False
    tracks, cues = audio.get("tracks", []), foley_cues(job)
    mood = audio.get("score", "gentle")
    ambience = audio.get("ambience", "none")
    if (
        tracks
        and "score" not in audio
        and any(track["role"] == "music" for track in tracks)
    ):
        mood = "none"
    if mood == ambience == "none" and not (tracks or cues):
        return False
    duration = job["frames"] / job["render"]["fps"]
    length = round(duration * RATE)
    buff = array("f", [0]) * (length * 2)
    seed = job.get("seed", 23)
    if mood != "none":
        score(buff, duration, mood, audio.get("tempo", 72))
    if ambience != "none":
        atmosphere(buff, ambience, seed)
    for i, event in enumerate(cues):
        kind = event["kind"]
        note = piano(69, True) if kind == "chime" else paper_noise(kind, seed + 17 * i)
        level = {"flap": 0.045, "tap": 0.028, "rustle": 0.035, "chime": 0.082}[kind]
        stereo(
            buff,
            event["t"],
            note,
            level * event.get("gain", 1),
            event.get("pan", 0) * 0.6,
            room=0.10,
        )
    for track in tracks:
        pcm(buff, track, ffmpeg)
    peak = max(map(abs, buff))
    gain = min(1, 0.80 / peak) if peak else 1
    fade_in, fade_out = min(0.045, duration / 5), min(0.40, duration / 4)
    pcm16 = array("h")
    for i in range(length):
        t = i / RATE
        scale = 32767 * gain * min(1, t / fade_in, (length - 1 - i) / (fade_out * RATE))
        pcm16.append(round(buff[2 * i] * scale))
        pcm16.append(round(buff[2 * i + 1] * scale))
    if sys.byteorder != "little":
        pcm16.byteswap()
    with wave.open(str(filename), "wb") as out:
        out.setparams((2, 2, RATE, length, "NONE", "not compressed"))
        out.writeframes(pcm16.tobytes())
    return True
