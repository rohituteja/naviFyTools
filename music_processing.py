"""Shared, additive lossless imports and lyrics enrichment. No player or scheduler."""

import base64
import configparser
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time

import mutagen
from mutagen.flac import Picture
from mutagen.id3 import ID3, TCON, USLT
from mutagen.mp4 import MP4
from PIL import Image, ImageOps
import requests

APP_DIR = Path(__file__).resolve().parent
LOSSLESS_EXTENSIONS = {".flac", ".wav", ".aif", ".aiff", ".m4a", ".ape", ".wv", ".tta"}
USER_AGENT = "naviFyTools/1.0 (https://github.com/rohituteja/naviFyTools)"
# Audio uploads must not be interpreted as playlists or remote URL references.
INPUT_OPTIONS = ["-protocol_whitelist", "file,pipe",
                 "-format_whitelist", "flac,wav,aiff,ape,wv,tta,mov,ogg,mp3"]


def load_config(path=None):
    config = configparser.ConfigParser(interpolation=None)
    config.read(path or APP_DIR / "secrets.txt")
    return config


def music_folder(config):
    value = config.get("navidrome", "music_folder", fallback="").strip()
    folder = Path(value)
    if not value or not folder.is_absolute() or not folder.is_dir() or folder.resolve() == Path("/"):
        raise ValueError("Set navidrome.MUSIC_FOLDER to an existing absolute Navidrome music folder, not /.")
    return folder.resolve()


def music_root(config):
    folder = music_folder(config)
    value = config.get("music_directory", "music_dir", fallback="").strip()
    root = Path(value)
    if not value or not root.is_absolute() or not root.is_dir():
        raise ValueError("Set music_directory.MUSIC_DIR to an existing absolute lossless library folder.")
    root = root.resolve()
    if root == Path("/") or not root.is_relative_to(folder):
        raise ValueError("MUSIC_DIR must be inside navidrome.MUSIC_FOLDER, not /.")
    return root


def local_song_path(root, value):
    """Map only an exact Subsonic path inside the configured, accessible library."""
    root = Path(root).resolve()
    path = Path(value)
    path = (root / path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Song path is outside MUSIC_FOLDER or is not accessible; no file changed.")
    return path


def component(value):
    """Portable path component, also safe on the Windows export machine."""
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", str(value)).strip(" .")
    # Leave room for suffixes, and stay below common 255-byte component limits.
    value = value.encode("utf-8")[:180].decode("utf-8", errors="ignore").rstrip(" .")
    if not value or value in {".", ".."}:
        raise ValueError("Missing or unusable title, artist, or album metadata.")
    if re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", value, re.I):
        value = "_" + value
    return value


def destination(root, parts):
    root = Path(root).resolve()
    path = root.joinpath(*parts)
    # Do not publish through a directory symlink that escapes the chosen library.
    if not path.resolve().is_relative_to(root):
        raise ValueError("Destination escapes the configured folder.")
    return path


def publish(source, target):
    """Atomic no-clobber publication, including between different filesystems.

    Copy to the destination filesystem first, then link into place exclusively.
    Unsupported hard links fail safely rather than falling back to an overwrite.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".navify-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        shutil.copy2(source, temporary)
        try:
            os.link(temporary, target)
        except FileExistsError:
            return False
        return True
    finally:
        Path(temporary).unlink(missing_ok=True)


def run_audio(args, timeout=600):
    try:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
        )
    except FileNotFoundError:
        raise ValueError(f"{args[0]} is required on PATH.") from None
    except subprocess.TimeoutExpired:
        raise ValueError("Audio processing timed out; source retained.") from None
    if result.returncode:
        # Do not expose command arguments or tool output containing local metadata.
        raise ValueError(f"{args[0]} could not read/process this audio file.")
    return result


@dataclass
class Track:
    title: str
    artist: str
    album: str
    albumartist: str
    duration: float
    tags: dict

    def relative_name(self, suffix):
        track = re.match(r"^\d+", self.tags.get("track", self.tags.get("tracknumber", "")))
        disc = re.match(r"^\d+", self.tags.get("disc", self.tags.get("discnumber", "")))
        prefix = f"{int(track[0]):02d} - " if track else ""
        if disc and int(disc[0]) > 1:
            prefix = f"{int(disc[0])}-" + prefix
        return (component(f"{self.albumartist} - {self.album}"), component(prefix + self.title) + suffix)


def inspect_audio(path, *, lossless=True, decode=False):
    path = Path(path)
    if lossless and path.suffix.lower() not in LOSSLESS_EXTENSIONS:
        raise ValueError("Unsupported upload. Use FLAC, ALAC/M4A, PCM WAV/AIFF, APE, WavPack, or TTA.")
    data = json.loads(run_audio([
        "ffprobe", "-v", "error", *INPUT_OPTIONS,
        "-show_format", "-show_streams", "-of", "json", str(path),
    ], timeout=30).stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if len(streams) != 1:
        raise ValueError("Expected exactly one audio stream.")
    audio = streams[0]
    codec = audio.get("codec_name", "")
    is_lossless = codec in {"flac", "alac", "ape", "wavpack", "tta"} or bool(
        re.fullmatch(r"pcm_[suf]\d+(?:le|be)?", codec)
    )
    if lossless and not is_lossless:
        raise ValueError("Audio is not lossless (renaming a lossy file does not convert it).")
    # WavPack also supports lossy hybrid files; ffprobe's codec name alone is insufficient.
    if lossless and codec == "wavpack":
        # WavPack's 32-byte block header stores HYBRID_FLAG (0x8) at byte 24.
        # Mutagen does not expose this flag in WavPackInfo.
        with path.open("rb") as stream:
            header = stream.read(32)
        if len(header) != 32 or header[:4] != b"wvpk" or int.from_bytes(header[24:28], "little") & 0x8:
            raise ValueError("Hybrid/lossy WavPack is not a lossless upload.")
    tags = {k.lower(): str(v) for k, v in data.get("format", {}).get("tags", {}).items()}
    tags.update({k.lower(): str(v) for k, v in audio.get("tags", {}).items()})
    for key in ("title", "artist", "album"):
        if not tags.get(key, "").strip():
            raise ValueError(f"Missing {key} tag. Tag the file before uploading/exporting.")
    duration = float(audio.get("duration") or data.get("format", {}).get("duration") or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Audio duration is missing or invalid.")
    if decode:
        result = run_audio([
            "ffmpeg", "-nostdin", "-v", "info", "-xerror", *INPUT_OPTIONS, "-i", str(path),
            "-map", "0:a:0", "-af", "astats=measure_perchannel=none:measure_overall=Number_of_samples",
            "-f", "null", "-",
        ])
        samples = re.search(rb"Number of samples: (\d+)", result.stderr)
        sample_rate = int(audio.get("sample_rate") or 0)
        if (sample_rate <= 0 or samples is None
                or int(samples[1]) < round(duration * sample_rate) - sample_rate // 1000):
            raise ValueError("Audio decode is incomplete or its sample count is unavailable.")
    return Track(tags["title"], tags["artist"], tags["album"],
                 tags.get("album_artist") or tags.get("albumartist") or tags["artist"], duration, tags)


def attached_picture(path):
    audio = mutagen.File(path)
    if audio is None:
        return None
    pictures = list(getattr(audio, "pictures", []))
    tags = audio.tags
    if tags:
        if isinstance(tags, ID3):
            pictures.extend(tags.getall("APIC"))
        elif isinstance(audio, MP4):
            covers = tags.get("covr", [])
            if covers:
                pic = Picture()
                pic.type, pic.data = 3, bytes(covers[0])
                with Image.open(io.BytesIO(pic.data)) as image:
                    pic.mime = Image.MIME.get(image.format, "image/jpeg")
                    pic.width, pic.height = image.size
                pictures.append(pic)
        else:
            for value in tags.get("metadata_block_picture", []):
                pictures.append(Picture(base64.b64decode(value)))
    if not pictures:
        return None
    return next((p for p in pictures if p.type == 3), pictures[0])


def write_cover(picture, output, *, rockbox=False):
    with Image.open(io.BytesIO(picture.data)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if rockbox:
            image = image.resize((200, 200), Image.Resampling.LANCZOS)
        image.save(output, "JPEG", quality=100, subsampling=0, progressive=False)


def embedded_lyrics(audio):
    tags = audio.tags
    if not tags:
        return False
    if isinstance(tags, ID3):
        return bool(tags.getall("USLT") or tags.getall("SYLT"))
    return any("lyric" in key.lower() or key.lower() == "\xa9lyr" for key in tags.keys())


def set_plain_lyrics(audio, text):
    if audio.tags is None:
        audio.add_tags()
    if isinstance(audio.tags, ID3):
        audio.tags.add(USLT(encoding=3, lang="eng", desc="", text=text))
    elif isinstance(audio, MP4):
        audio.tags["\xa9lyr"] = [text]
    else:
        audio.tags["lyrics"] = [text]
    audio.save()


class LyricsClient:
    """Sequential identified LRCLIB requests, with cooldown across a whole batch."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = 0

    def lookup(self, track):
        if not 1 <= track.duration <= 3600:
            return None
        with self.lock:
            for attempt in range(3):
                time.sleep(max(0, self.next_request - time.monotonic()))
                self.next_request = time.monotonic() + 0.4
                response = requests.get(
                    "https://lrclib.net/api/get",
                    params={"track_name": track.title, "artist_name": track.artist,
                            "album_name": track.album, "duration": round(track.duration)},
                    headers={"User-Agent": USER_AGENT}, timeout=20,
                )
                self.next_request = max(self.next_request, time.monotonic() + 0.4)
                if response.status_code in {429, 503}:
                    retry = response.headers.get("Retry-After", "2")
                    try:
                        delay = float(retry)
                    except ValueError:
                        delay = max(0, parsedate_to_datetime(retry).timestamp() - time.time())
                    delay = max(0, delay)
                    self.next_request = time.monotonic() + delay + random.uniform(0, delay * 0.3)
                    if attempt < 2:
                        continue
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Invalid LRCLIB response.")
                if data.get("instrumental") or abs(float(data.get("duration", -999)) - track.duration) > 2:
                    return None
                return data


lyrics_client = LyricsClient()


def enrich_lyrics(path, track=None, *, embed=False, client=None, log=print):
    """Fill missing sidecars only, unless embedding on an import copy is requested."""
    path = Path(path)
    try:
        audio = mutagen.File(path)
        if audio is None:
            return False
        if embedded_lyrics(audio) or any(path.with_suffix(s).exists() or path.with_suffix(s).is_symlink()
                                         for s in (".lrc", ".txt", ".LRC", ".TXT")):
            return False
        track = track or inspect_audio(path, lossless=False)
        data = (client or lyrics_client).lookup(track)
        if not data:
            log("Lyrics: no matching lyrics (or instrumental); continuing.")
            return False
        synced, plain = data.get("syncedLyrics"), data.get("plainLyrics")
        text = synced or plain
        if not isinstance(text, str) or not text.strip():
            return False
        # Library Porter never rewrites the master; imports opt into embedding.
        with tempfile.TemporaryDirectory(prefix="navify-lyrics-") as work:
            sidecar = Path(work) / "lyrics"
            sidecar.write_text(text, encoding="utf-8")
            added = publish(sidecar, path.with_suffix(".lrc" if synced else ".txt"))
            if embed and added and isinstance(plain, str) and plain.strip():
                fd, copy = tempfile.mkstemp(prefix=".navify-", suffix=".tmp", dir=path.parent)
                os.close(fd)
                try:
                    shutil.copy2(path, copy)
                    set_plain_lyrics(mutagen.File(copy), plain)
                    os.replace(copy, path)
                except Exception:
                    log("Lyrics: sidecar saved, but this file's embedded lyrics could not be updated.")
                finally:
                    Path(copy).unlink(missing_ok=True)
        return added
    except Exception:
        # API/network, read-only media, unsupported tags, and missing matches
        # must not prevent an otherwise valid audio import/playlist operation.
        log("Lyrics unavailable or file not writable; continuing without changing existing lyrics.")
        return False


def request_scan(config):
    base = config.get("subsonic", "base_url", fallback="").rstrip("/")
    if not base:
        raise ValueError("No Subsonic server configured.")
    response = requests.get(
        base + "/startScan",
        params={"u": config.get("subsonic", "user", fallback=""),
                "p": config.get("subsonic", "password", fallback=""),
                "v": config.get("subsonic", "api_version", fallback="1.16.1"),
                "c": config.get("subsonic", "client", fallback="naviFyTools"), "f": "json"},
        timeout=20,
    )
    response.raise_for_status()
    if response.json().get("subsonic-response", {}).get("status") != "ok":
        raise ValueError("Subsonic rejected the scan request.")


_official_genres = None


def official_genres():
    """MusicBrainz's official genre list, fetched once per process (ordering only)."""
    global _official_genres
    if _official_genres is None:
        import portGenres
        try:
            _official_genres = portGenres.fetch_official_genres()
        except Exception:
            return set()  # Don't cache a transient failure.
    return _official_genres


def apply_genres(path, track, log=print):
    """Overwrite the genre tag with MusicBrainz tags, like portGenres.py does.

    Existing genres are kept only when MusicBrainz has no tags. Writes go to a
    private copy first so a failed save cannot damage the file being imported.
    """
    import portGenres
    path = Path(path)
    portGenres.load_mb_cache()
    try:
        genres = portGenres.genres_for_track(
            portGenres.clean_field(track.artist), portGenres.clean_field(track.album), official_genres())
    finally:
        portGenres.save_mb_cache()
    if not genres:
        log("Genres: no MusicBrainz tags found; keeping existing genres.")
        return False
    staged = path.with_name("genres-" + path.name)
    shutil.copy2(path, staged)
    try:
        audio = mutagen.File(staged)
        if audio.tags is None:
            audio.add_tags()
        if isinstance(audio.tags, ID3):
            audio.tags.delall("TCON")
            audio.tags.add(TCON(encoding=3, text=genres))
        elif isinstance(audio, MP4):
            # Same single comma-joined value portGenres writes for MP4.
            audio["\xa9gen"] = [", ".join(genres)]
        else:
            audio["genre"] = genres
        audio.save()
        if mutagen.File(staged) is None:
            raise ValueError("Tagged copy is unreadable.")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return True


def import_track(source, root, *, lyrics=False, genres=True, log=print):
    """Process a copy, then add it without altering the source or existing files."""
    source, root = Path(source), Path(root).resolve()
    track = inspect_audio(source, decode=True)
    target = destination(root, track.relative_name(source.suffix.lower()))
    if target.exists() or target.is_symlink():
        return "skipped"
    with tempfile.TemporaryDirectory(prefix="navify-import-") as work:
        copy = Path(work) / source.name
        shutil.copy2(source, copy)
        if genres:
            try:
                apply_genres(copy, track, log=log)
            except Exception:
                log("Genres unavailable; continuing with original tags.")
        if lyrics:
            enrich_lyrics(copy, track, embed=True, log=log)
        # Artwork problems are nonfatal; the original embedded image is retained.
        cover = Path(work) / "cover.jpg"
        try:
            picture = attached_picture(copy)
            if picture:
                write_cover(picture, cover)
        except Exception:
            cover.unlink(missing_ok=True)
            log("Could not extract cover; original embedded artwork retained.")
        if not publish(copy, target):
            return "skipped"
        for suffix in (".lrc", ".txt"):
            if copy.with_suffix(suffix).exists():
                try:
                    publish(copy.with_suffix(suffix), target.with_suffix(suffix))
                except OSError:
                    log("Warning: audio imported, but lyrics sidecar could not be published.")
        if cover.exists():
            try:
                publish(cover, destination(root, (*target.relative_to(root).parts[:-1], "cover.jpg")))
            except (OSError, ValueError):
                log("Warning: audio imported, but cover sidecar could not be published.")
    return "imported"
