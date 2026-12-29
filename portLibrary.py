"""
Spotify ↔ Subsonic playlist and library sync utility.

- Syncs starred/liked songs and playlists between Spotify and Subsonic/Navidrome.
- Supports both interactive and argument-driven CLI usage.

Usage:
    python portLibrary.py [--sync-starred y/n] [--sync-playlists y/n] [--import-liked y/n] [--import-playlists y/n] [--playlists "Playlist1,Playlist2"]

If arguments are omitted, the script will prompt for them interactively.
"""

import io
import os
import sys
import configparser
import fcntl
import json
import time
import spotipy
from spotipy.oauth2 import SpotifyOAuth, SpotifyOauthError
from spotipy.exceptions import SpotifyException
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xml.etree.ElementTree as ET
import argparse
from rapidfuzz import fuzz
from PIL import Image
import re
import unicodedata
from tqdm import tqdm, trange
from music_processing import enrich_lyrics, local_song_path, music_folder, request_scan

# Applied to every outbound HTTP request so a hung server/network doesn't
# block the script indefinitely (and so bad credentials fail fast instead of
# looking identical to "no match").
HTTP_TIMEOUT = 15
MAX_PLAYLIST_IMAGE_BYTES = 10 * 1024 * 1024
PLAYLIST_IMAGE_FILENAMES = {
    "image/jpeg": "cover.jpg",
    "image/png": "cover.png",
    "image/webp": "cover.webp",
    "image/gif": "cover.gif",
}
_navidrome_token = None

# Load secrets from secrets.txt
secrets = configparser.ConfigParser(interpolation=None)
secrets.read(os.path.join(os.path.dirname(__file__), "secrets.txt"))

SPOTIFY_SCOPE = secrets.get("spotify", "SCOPE", fallback=None)
SPOTIFY_CLIENT_ID = secrets.get("spotify", "CLIENT_ID", fallback=None)
SPOTIFY_CLIENT_SECRET = secrets.get("spotify", "CLIENT_SECRET", fallback=None)
SPOTIFY_REDIRECT_URI = secrets.get("spotify", "REDIRECT_URI", fallback="http://localhost/")
SPOTIFY_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    secrets.get("spotify", "CACHE_PATH", fallback=".cache-spotify"),
)

SUBSONIC_BASE_URL = secrets.get("subsonic", "BASE_URL", fallback=None)
SUBSONIC_AUTH_PARAMS = {
    "u": secrets.get("subsonic", "USER", fallback=None),
    "p": secrets.get("subsonic", "PASSWORD", fallback=None),
    "v": secrets.get("subsonic", "API_VERSION", fallback="1.16.1"),
    "c": secrets.get("subsonic", "CLIENT", fallback="bidisync"),
}
LYRICS_ENABLED = secrets.get("lyrics", "enabled", fallback="false").lower() in {"true", "yes", "on", "1"}
_lyrics_seen = set()
_lyrics_changed = False

TITLE_MATCH_THRESHOLD = 0.75
ARTIST_MATCH_THRESHOLD = 0.85
PREFERRED_ID_BONUS = 0.05
DURATION_SCORE_WINDOW_MS = 120000
RECORDING_DURATION_TOLERANCE_MS = 5000
MAX_SPOTIFY_SEARCH_RESULTS = 10
PLAYLIST_BATCH_SIZE = 100
PLAYLIST_PAGE_LIMIT = 50
LIKE_BATCH_SIZE = 40
REPORT_DIR = os.environ.get("NAVIFY_PORTER_REPORT_DIR", "/var/lib/navify-porter/reports")
JOURNAL_DIR = os.environ.get("NAVIFY_PORTER_JOURNAL_DIR", "/var/lib/navify-porter/journals")
SPOTIFY_POSITION_MODE = os.environ.get("NAVIFY_PORTER_POSITION_MODE", "reinsert")
CURRENT_REPORT = {}


class PorterFatalError(RuntimeError):
    """Spotify auth/quota or other error that should stop the run."""
    pass


def enrich_matched_song(song_id):
    """Only enrich a matched, exactly mapped local file, never a fuzzy disk guess."""
    global _lyrics_changed
    if not LYRICS_ENABLED or song_id in _lyrics_seen:
        return
    _lyrics_seen.add(song_id)
    try:
        root_dir = music_folder(secrets)
        response = requests.get(
            f"{SUBSONIC_BASE_URL}/getSong",
            params={**SUBSONIC_AUTH_PARAMS, "id": song_id}, timeout=HTTP_TIMEOUT,
        )
        root = _check_subsonic_response(response, context="getSong for lyrics")
        if root is None:
            return
        song = next((el for el in root.iter() if el.tag.rsplit("}", 1)[-1] == "song"), None)
        if song is None or not song.get("path"):
            print(f"Lyrics skipped: server supplied no local song path; enable Report Real Path for player {SUBSONIC_AUTH_PARAMS['c']}.")
            return
        try:
            path = local_song_path(root_dir, song.get("path"))
        except ValueError:
            print(f"Lyrics skipped: song path is inaccessible/outside MUSIC_FOLDER; enable Report Real Path for player {SUBSONIC_AUTH_PARAMS['c']}.")
            return
        if enrich_lyrics(path):
            _lyrics_changed = True
            print("Added missing lyrics to a matched local song.")
    except Exception:
        print("Lyrics skipped: check MUSIC_FOLDER and local access, or lyrics unavailable.")

# Set up Spotify API client lazily so tests and non-Spotify paths don't log in.
_sp = None


def authenticate_spotify():
    sp_oauth = SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=SPOTIFY_REDIRECT_URI,
        scope=SPOTIFY_SCOPE,
        cache_path=SPOTIFY_CACHE_PATH,
        show_dialog=False                 # <-- don't force prompt
    )

    token_info = sp_oauth.get_cached_token()          # look for cache

    if token_info and sp_oauth.is_token_expired(token_info):
        try:
            token_info = sp_oauth.refresh_access_token(
                token_info["refresh_token"]
            )
        except Exception as e:
            if "invalid_grant" in str(e).lower():
                if os.path.exists(SPOTIFY_CACHE_PATH):
                    try:
                        os.remove(SPOTIFY_CACHE_PATH)
                    except Exception:
                        pass
                token_info = None
            else:
                raise e

    if not token_info:
        auth_url = sp_oauth.get_authorize_url()
        print("Authorize here:", auth_url)
        redirected = input("Paste the full redirect URL: ").strip()
        code = sp_oauth.parse_response_code(redirected)
        token_info = sp_oauth.get_access_token(code)

    # Retry reads only: a retried POST/PUT/DELETE can duplicate playlist items.
    session = requests.Session()
    retry = Retry(
        total=3, connect=3, read=False, status=3, backoff_factor=0.3,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
    )
    session.mount("http://", HTTPAdapter(max_retries=retry))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return spotipy.Spotify(
        auth_manager=sp_oauth, requests_session=session,
        requests_timeout=HTTP_TIMEOUT,
    )


def get_spotify():
    global _sp
    if _sp is None:
        _sp = authenticate_spotify()
    return _sp


def _fetch_all_pages(fetch_page, key="items", verify_total=True):
    """Follow Spotify's `next` links instead of trusting page size alone."""
    results = []
    offset = 0
    total = None
    while True:
        resp = fetch_page(offset)
        if not isinstance(resp, dict) or key not in resp or not isinstance(resp.get(key), list):
            raise RuntimeError(f"Spotify response missing list field '{key}'")
        items = resp[key]
        if resp.get("total") is not None:
            total = resp.get("total")
        results.extend(items)
        if not resp.get("next") or not items:
            break
        offset += len(items)
    if total is not None and len(results) != total:
        message = f"Spotify pagination returned {len(results)} items but total is {total}"
        if verify_total:
            raise RuntimeError(message)
        print(f"[WARN] {message} (Spotify playlist list count can lag)")
    return results


def get_all_user_playlists():
    return _fetch_all_pages(
        lambda offset: get_spotify().current_user_playlists(limit=50, offset=offset),
        key="items", verify_total=False,
    )


def get_all_playlist_tracks(playlist_id):
    return _fetch_all_pages(
        lambda offset: get_spotify().playlist_items(
            playlist_id, limit=PLAYLIST_PAGE_LIMIT, offset=offset
        ),
        key="items",
    )


def get_all_liked_tracks():
    """Return full list of saved tracks (Spotify 'Liked Songs')."""
    return _fetch_all_pages(
        lambda offset: get_spotify().current_user_saved_tracks(limit=50, offset=offset),
        key="items",
    )


# Utility Functions
_REMASTER = (
    r"(?:(?:19|20)\d{2}\s*(?:[-–—]\s*)?)?(?:digital(?:ly)?\s+)?remaster(?:ed)?"
    r"(?:\s+version)?(?:\s+(?:19|20)\d{2})?(?:\s+version)?"
)
REMASTER_SUFFIX = re.compile(
    rf"\s*(?:[-–—]\s*{_REMASTER}|\(\s*{_REMASTER}\s*\)|\[\s*{_REMASTER}\s*\])\s*$",
    re.IGNORECASE,
)
_VERSION_TAG_RE = re.compile(
    r"\b(live|acoustic|unplugged|remix|remixed|demo|instrumental|re-?recorded|karaoke|cover)\b",
    re.IGNORECASE,
)


def clean_song_title(song_title):
    """Remove release/feature noise but keep distinguishing version tags."""
    title = str(song_title or "")
    while True:
        stripped = REMASTER_SUFFIX.sub("", title)
        if stripped == title:
            break
        title = stripped
    title = re.sub(
        r"\s*[\(\[]\s*(?:feat(?:uring)?\.?|ft\.)\s+[^\)\]]*[\)\]]",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*[\(\[]\s*(?:with|w/)\s+[^\)\]]*[\)\]]",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*(?:[-–—]\s*)?\b(?:feat(?:uring)?\.?|ft\.)\s+.*$",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*[\(\[]\s*from\s+[^\)\]]*[\)\]]", "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*[\(\[]\s*(?:explicit|clean)(?:\s+version)?\s*[\)\]]",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*[-–—]\s*(?:explicit|clean)(?:\s+version)?\s*$",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*(?:[-–—]\s*|\(\s*|\[\s*)single version(?:\s*[\)\]]|\s*$)",
        "", title, flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*[-–—]\s*from\s+.*$", "", title, flags=re.IGNORECASE,
    )
    title = re.sub(r"[-–—]\s*$", "", title).strip()
    return re.sub(r"\s+", " ", title).strip()


def normalize_text(text: str) -> str:
    """Unicode-normalize, strip accents/punctuation, lowercase, unify &/and."""
    text = re.sub(r"\s*&\s*", " and ", str(text or ""))
    nfkd = unicodedata.normalize('NFKD', text)
    no_diacritics = ''.join(c for c in nfkd if not unicodedata.combining(c))
    cleaned = ''.join(c for c in no_diacritics if c.isalnum() or c.isspace())
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def _tag_from_content(content):
    match = _VERSION_TAG_RE.search(content or "")
    if not match:
        return None
    keyword = match.group(1).lower().replace("-", "")
    if keyword in ("remix", "remixed"):
        return "tag:" + normalize_text(content)
    return "tag:" + keyword


def _extract_title_tags_and_base(title):
    raw = str(title or "")
    tags = set()
    cuts = []
    for match in re.finditer(r"[\(\[]([^\)\]]*)[\)\]]", raw):
        tag = _tag_from_content(match.group(1))
        if tag:
            tags.add(tag)
            cuts.append((match.start(), match.end()))
    for match in re.finditer(r"\s+[-–—]\s+(.+)$", raw):
        tag = _tag_from_content(match.group(1))
        if tag:
            tags.add(tag)
            cuts.append((match.start(), match.end()))
    base = raw
    for start, end in sorted(cuts, reverse=True):
        base = base[:start] + " " + base[end:]
    return base, frozenset(tags)


def title_key(title: str) -> tuple:
    base_source, tags = _extract_title_tags_and_base(title)
    cleaned = clean_song_title(base_source)
    base = normalize_text(cleaned) or normalize_text(base_source) or normalize_text(title)
    return base, tags


def title_similarity(query_title, result_title):
    q_base, q_tags = title_key(query_title)
    r_base, r_tags = title_key(result_title)
    if not q_base or not r_base or q_tags != r_tags:
        return 0.0
    if set(re.findall(r"\d+", q_base)) != set(re.findall(r"\d+", r_base)):
        return 0.0
    return fuzz.token_sort_ratio(q_base, r_base) / 100.0


def _norm_artist_name(name):
    key = normalize_text(name)
    return key[4:] if key.startswith("the ") else key


def _artist_parts(artist_text):
    raw = str(artist_text or "")
    parts = [
        _norm_artist_name(part)
        for part in re.split(
            r"[•·|;/]|\bfeat(?:uring)?\.?\b|\bft\.\b|\bwith\b",
            raw, flags=re.IGNORECASE,
        )
    ]
    parts = [part for part in parts if part]
    full = _norm_artist_name(raw)
    keys = []
    for part in parts:
        if part not in keys:
            keys.append(part)
    return full, keys


def artist_similarity(query_artist, result_artists):
    raw_query = str(query_artist or "")
    full, parts = _artist_parts(raw_query)
    result_names = []
    result_raw_names = []
    for artist in result_artists or []:
        name = artist.get("name", "") if isinstance(artist, dict) else str(artist or "")
        if name.strip():
            result_raw_names.append(re.sub(r"\s+", " ", name.strip().lower()))
        key = _norm_artist_name(name)
        if key:
            result_names.append(key)
    joined = " ".join(result_names)
    candidates = list(result_names)
    if joined:
        candidates.append(joined)
    if not full:
        raw_norm = re.sub(r"\s+", " ", raw_query.strip().lower())
        if raw_norm and any(raw_norm == name for name in result_raw_names):
            return 1.0
        return 0.0
    if not candidates:
        return 0.0

    def score_pair(left, right):
        return max(
            fuzz.ratio(left, right) / 100.0,
            fuzz.token_sort_ratio(left, right) / 100.0,
        )

    best = max(score_pair(full, cand) for cand in candidates)
    for index, part in enumerate(parts):
        part_score = max(score_pair(part, cand) for cand in candidates)
        weight = 1.0 if index == 0 else 0.85
        best = max(best, part_score * weight)
    return best


def fetch_spotify_playlist_image(playlist_id):
    images = get_spotify().playlist(playlist_id).get("images", [])
    return images[0].get("url") if images else None


def _xml_ns(root):
    return root.tag.split('}')[0] + '}' if '}' in root.tag else ''


def _check_subsonic_response(response, context):
    """
    Validate an HTTP response from the Subsonic API.

    Checks the HTTP status code and Subsonic's XML `status="failed"` envelope
    (this API returns XML, not JSON, in this file). Returns the parsed XML
    root on success, or None (after logging) on failure. Errors are logged
    distinctly from "no match" results so bad credentials / server errors
    aren't silently mistaken for missing songs.
    """
    try:
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[Subsonic ERROR] {context}: HTTP error - {e}")
        return None

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as e:
        print(f"[Subsonic ERROR] {context}: could not parse XML response - {e}")
        return None

    if root.get('status') == 'failed':
        ns = _xml_ns(root) if '}' in root.tag else ''
        err = root.find(f"{ns}error")
        code = err.get('code') if err is not None else '?'
        message = err.get('message') if err is not None else 'unknown error'
        print(f"[Subsonic ERROR] {context}: request failed (code {code}): {message}")
        return None

    return root


def _navidrome_base_url():
    base = (SUBSONIC_BASE_URL or "").rstrip("/")
    return base[:-5] if base.endswith("/rest") else base


def _get_navidrome_token():
    global _navidrome_token
    if _navidrome_token:
        return _navidrome_token
    username = SUBSONIC_AUTH_PARAMS.get("u")
    password = SUBSONIC_AUTH_PARAMS.get("p")
    if not username or password is None:
        raise ValueError("missing Subsonic credentials for Navidrome API login")
    response = requests.post(
        f"{_navidrome_base_url()}/auth/login",
        json={"username": username, "password": password},
        timeout=HTTP_TIMEOUT,
    )
    response.raise_for_status()
    token = response.json().get("token")
    if not isinstance(token, str) or not token:
        raise ValueError("Navidrome login returned no token")
    _navidrome_token = token
    return token


def _fetch_playlist_image(image_url):
    with requests.get(image_url, timeout=HTTP_TIMEOUT, stream=True) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        filename = PLAYLIST_IMAGE_FILENAMES.get(content_type)
        if not filename:
            raise ValueError(f"unsupported image content type '{content_type}'")
        chunks, size = [], 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            size += len(chunk)
            if size > MAX_PLAYLIST_IMAGE_BYTES:
                raise ValueError("playlist image exceeds 10 MB limit")
            chunks.append(chunk)
    if not chunks:
        raise ValueError("playlist image is empty")
    try:
        with Image.open(io.BytesIO(b"".join(chunks))) as image:
            image.load()
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                converted = image.convert("RGBA")
            else:
                converted = image.convert("RGB")
            buffer = io.BytesIO()
            converted.save(buffer, format="PNG")
            png_bytes = buffer.getvalue()
    except Exception as exc:
        raise ValueError(f"could not decode playlist image: {exc}") from exc
    if len(png_bytes) > MAX_PLAYLIST_IMAGE_BYTES:
        raise ValueError("converted playlist PNG exceeds 10 MB limit")
    return png_bytes, "cover.png", "image/png"


def set_navidrome_playlist_image(playlist_id, image_url):
    if not playlist_id:
        print("[Navidrome ERROR] set_navidrome_playlist_image: missing playlist id")
        return False
    try:
        token = _get_navidrome_token()
        image_bytes, filename, content_type = _fetch_playlist_image(image_url)
    except (requests.RequestException, ValueError) as e:
        print(f"[HTTP ERROR] set_navidrome_playlist_image: failed to fetch image - {e}")
        return False

    try:
        response = requests.post(
            f"{_navidrome_base_url()}/api/playlist/{playlist_id}/image",
            headers={"X-ND-Authorization": f"Bearer {token}"},
            files={"image": (filename, image_bytes, content_type)},
            timeout=HTTP_TIMEOUT,
        )
        response.raise_for_status()
        result = response.json()
    except (requests.RequestException, ValueError) as e:
        print(f"[HTTP ERROR] set_navidrome_playlist_image: upload failed - {e}")
        return False
    if not isinstance(result, dict) or result.get("status") != "ok":
        print("[Navidrome ERROR] set_navidrome_playlist_image: unexpected upload response")
        return False
    return True


def search_subsonic_song(song_title, artist_names, duration_ms=None):
    """Search Subsonic using the same title/artist/version guard as Spotify."""
    cleaned_title = clean_song_title(song_title)
    first_artist = (artist_names or "").split(',')[0].strip()
    queries = []
    for q in (cleaned_title, str(song_title or "")):
        q = (q or "").strip()
        if q and q not in queries:
            queries.append(q)
    if not queries:
        return None
    for query in queries:
        response = requests.get(
            f"{SUBSONIC_BASE_URL}/search3",
            params={**SUBSONIC_AUTH_PARAMS, 'query': query, 'type': 'song', 'songCount': 100},
            timeout=HTTP_TIMEOUT,
        )
        root = _check_subsonic_response(response, context=f"search3 query='{query}'")
        if root is None:
            return None
        ns = _xml_ns(root)
        passing = []
        for song in root.findall(f".//{ns}song"):
            xml_title = song.get('title') or ''
            title_score = title_similarity(song_title, xml_title)
            if title_score < TITLE_MATCH_THRESHOLD:
                continue
            artists = [{"name": song.get('artist') or ''}]
            artist_score = max(
                artist_similarity(artist_names or "", artists),
                artist_similarity(first_artist, artists),
            )
            if artist_score < ARTIST_MATCH_THRESHOLD:
                continue
            try:
                song_ms = int(float(song.get('duration') or 0) * 1000)
            except (TypeError, ValueError):
                song_ms = 0
            total = (
                0.55 * title_score
                + 0.35 * artist_score
                + 0.10 * _duration_score(duration_ms, song_ms)
            )
            passing.append((total, song))
        if passing:
            passing.sort(key=lambda pair: pair[0], reverse=True)
            return passing[0][1].get('id')
    return None


def get_subsonic_playlist_id(playlist_name):
    response = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylists",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(response, context="getPlaylists")
    if root is None:
        # Distinguish an API/network failure from "playlist not found";
        # treating a transient failure as missing would create a duplicate.
        raise RuntimeError(f"could not read Subsonic playlists while looking up '{playlist_name}'")
    ns = _xml_ns(root)
    for pl in root.findall(f".//{ns}playlist"):
        if pl.get('name') == playlist_name:
            return pl.get('id')
    return None


def unique_ids(ids):
    return list(dict.fromkeys(sid for sid in ids if sid))


def _subsonic_add_songs(playlist_id, song_ids, playlist_name):
    ok = True
    for i in range(0, len(song_ids), 100):
        batch = song_ids[i:i + 100]
        add_resp = requests.get(
            f"{SUBSONIC_BASE_URL}/updatePlaylist",
            params={**SUBSONIC_AUTH_PARAMS, 'playlistId': playlist_id, 'songIdToAdd': batch},
            timeout=HTTP_TIMEOUT,
        )
        ok = _check_subsonic_response(add_resp, context=f"updatePlaylist(add) for '{playlist_name}'") is not None and ok
    return ok


def get_subsonic_playlist_song_ids(playlist_id):
    """Return the set of song IDs currently present in a Subsonic playlist."""
    response = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylist",
        params={**SUBSONIC_AUTH_PARAMS, 'id': playlist_id},
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(response, context=f"getPlaylist {playlist_id}")
    if root is None:
        return None
    ns = _xml_ns(root)
    return {entry.get('id') for entry in root.findall(f".//{ns}entry") if entry.get('id')}


def get_subsonic_playlist_entries(playlist_id):
    response = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylist",
        params={**SUBSONIC_AUTH_PARAMS, 'id': playlist_id},
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(response, context=f"getPlaylist {playlist_id}")
    if root is None:
        raise RuntimeError(f"could not read Subsonic playlist {playlist_id}")
    ns = _xml_ns(root)
    pl = root.find(f".//{ns}playlist")
    description = (pl.get("comment") if pl is not None else "") or ""
    entries = []
    for index, entry in enumerate(root.findall(f".//{ns}entry")):
        duration = entry.get("duration")
        try:
            duration_ms = int(float(duration) * 1000) if duration else 0
        except (TypeError, ValueError):
            duration_ms = 0
        entries.append({
            "position": index,
            "id": entry.get("id") or "",
            "title": entry.get("title") or "",
            "artist": entry.get("artist") or "",
            "album": entry.get("album") or "",
            "duration_ms": duration_ms,
            "isrc": (entry.findtext(f"{ns}isrc") or "").strip(),
        })
    return entries, description


def plan_subsonic_duplicate_removals(entries):
    """Keep first occurrence per song ID/ISRC; report other same-recording suspects."""
    seen_ids = set()
    seen_isrc = {}
    keep = []
    remove_indexes = []
    suspects = []
    by_title = {}
    for entry in entries:
        song_id = entry.get("id")
        if not song_id:
            keep.append(entry)
            continue
        if song_id in seen_ids:
            remove_indexes.append(entry["position"])
            continue
        seen_ids.add(song_id)
        isrc = (entry.get("isrc") or "").strip()
        if isrc and isrc in seen_isrc:
            remove_indexes.append(entry["position"])
            continue
        keep.append(entry)
        if isrc:
            seen_isrc[isrc] = song_id
        key = title_key(entry.get("title") or "")
        if key[0]:
            for old in by_title.get(key, []):
                if old["id"] == song_id:
                    continue
                if _same_recording(old, entry) or (
                    old.get("isrc") != entry.get("isrc")
                    and old.get("duration_ms")
                    and entry.get("duration_ms")
                    and abs(old["duration_ms"] - entry["duration_ms"]) <= RECORDING_DURATION_TOLERANCE_MS
                    and artist_similarity(old.get("artist") or "", [{"name": entry.get("artist") or ""}]) >= ARTIST_MATCH_THRESHOLD
                ):
                    suspects.append({
                        "positions": [old["position"], entry["position"]],
                        "song_ids": [old.get("id"), entry.get("id")],
                        "title": entry.get("title"),
                        "artist": entry.get("artist"),
                        "isrcs": [old.get("isrc"), entry.get("isrc")],
                    })
            by_title.setdefault(key, []).append(entry)
    return {
        "keep": keep,
        "remove_indexes": remove_indexes,
        "suspects": suspects,
    }


def _write_navidrome_journal(playlist_id, entries, plan):
    try:
        os.makedirs(JOURNAL_DIR, mode=0o700, exist_ok=True)
        path = os.path.join(
            JOURNAL_DIR, f"navidrome-{playlist_id}-{int(time.time() * 1000)}.json"
        )
        data = {
            "playlist_id": playlist_id,
            "created_at": time.time(),
            "before_ids": [e["id"] for e in entries],
            "final_ids": [e["id"] for e in plan["keep"]],
            "remove_indexes": plan["remove_indexes"],
        }
        with open(path, "w") as file:
            json.dump(data, file, indent=2)
        os.chmod(path, 0o600)
        return path
    except OSError as exc:
        raise PorterFatalError(f"could not write Navidrome cleanup journal: {exc}") from exc


def cleanup_subsonic_playlist_duplicates(playlist_name, playlist_id, dry_run=False):
    entries, _description = get_subsonic_playlist_entries(playlist_id)
    plan = plan_subsonic_duplicate_removals(entries)
    summary = {
        "duplicate_count": len(plan["remove_indexes"]),
        "remove_indexes": list(plan["remove_indexes"]),
        "suspects": plan["suspects"][:100],
        "suspect_count": len(plan["suspects"]),
        "removed": 0,
        "verified": None,
    }
    if not plan["remove_indexes"]:
        return summary
    if dry_run:
        summary["would_remove"] = len(plan["remove_indexes"])
        return summary
    expected_ids = [e["id"] for e in plan["keep"]]
    journal_path = _write_navidrome_journal(playlist_id, entries, plan)
    summary["journal_path"] = journal_path
    response = requests.get(
        f"{SUBSONIC_BASE_URL}/updatePlaylist",
        params={
            **SUBSONIC_AUTH_PARAMS,
            "playlistId": playlist_id,
            "songIndexToRemove": list(plan["remove_indexes"]),
        },
        timeout=HTTP_TIMEOUT,
    )
    if _check_subsonic_response(
        response, context=f"updatePlaylist(remove duplicates) for '{playlist_name}'"
    ) is None:
        raise PorterFatalError(
            f"Navidrome cleanup delete failed for '{playlist_name}'; journal: {journal_path}"
        )
    after, _ = get_subsonic_playlist_entries(playlist_id)
    after_ids = [e["id"] for e in after]
    if after_ids != expected_ids:
        raise PorterFatalError(
            f"Navidrome cleanup verification failed for '{playlist_name}'; journal: {journal_path}"
        )
    summary["removed"] = len(plan["remove_indexes"])
    summary["verified"] = True
    return summary


def create_or_update_subsonic_playlist(playlist_name, song_ids, description):
    unique_song_ids = unique_ids(song_ids)
    try:
        pl_id = get_subsonic_playlist_id(playlist_name)
    except RuntimeError as e:
        print(f"[Subsonic ERROR] {e}; skipping update to avoid duplicates")
        return False
    if pl_id:
        # Non-destructive update: only ADD songs that aren't already present.
        # `createPlaylist` with a `playlistId` REPLACES the entire song list,
        # which would silently and permanently delete any track that failed
        # to match on this particular run even though it was correctly
        # present before. So for an existing playlist we only ever add.
        try:
            cleanup_subsonic_playlist_duplicates(playlist_name, pl_id)
        except PorterFatalError:
            raise
        except (RuntimeError, requests.exceptions.RequestException) as exc:
            print(f"[Subsonic ERROR] could not dedupe existing playlist '{playlist_name}': {exc}")
            return False
        existing_ids = get_subsonic_playlist_song_ids(pl_id)
        if existing_ids is None:
            # Couldn't read the current contents; adding blindly would
            # duplicate every song already present, so skip this playlist.
            print(f"[Subsonic ERROR] could not read existing playlist '{playlist_name}'; skipping update to avoid duplicates")
            return False
        new_ids = [sid for sid in unique_song_ids if sid not in existing_ids]

        ok = True
        if new_ids:
            ok = _subsonic_add_songs(pl_id, new_ids, playlist_name)
            if ok:
                cleanup_subsonic_playlist_duplicates(playlist_name, pl_id)
        else:
            print(f"  (no new songs to add to existing playlist '{playlist_name}'; leaving contents untouched)")

        comment_resp = requests.get(
            f"{SUBSONIC_BASE_URL}/updatePlaylist",
            params={**SUBSONIC_AUTH_PARAMS, 'playlistId': pl_id, 'comment': description},
            timeout=HTTP_TIMEOUT,
        )
        ok = ok and (_check_subsonic_response(comment_resp, context=f"updatePlaylist(comment) for '{playlist_name}'") is not None)
        return ok
    else:
        first_batch = unique_song_ids[:100]
        rest = unique_song_ids[100:]
        create_params = {**SUBSONIC_AUTH_PARAMS, 'name': playlist_name}
        if first_batch:
            create_params['songId'] = first_batch
        resp = requests.get(
            f"{SUBSONIC_BASE_URL}/createPlaylist",
            params=create_params,
            timeout=HTTP_TIMEOUT,
        )
        new_root = _check_subsonic_response(resp, context=f"createPlaylist for '{playlist_name}'")
        if new_root is None:
            return False
        ns2 = _xml_ns(new_root)
        new_pl = new_root.find(f".//{ns2}playlist")
        new_id = new_pl.get('id') if new_pl is not None else None
        ok = True
        if new_id and rest:
            ok = _subsonic_add_songs(new_id, rest, playlist_name)
        if new_id and ok:
            cleanup_subsonic_playlist_duplicates(playlist_name, new_id)
        if new_id:
            comment_resp = requests.get(
                f"{SUBSONIC_BASE_URL}/updatePlaylist",
                params={**SUBSONIC_AUTH_PARAMS, 'playlistId': new_id, 'comment': description},
                timeout=HTTP_TIMEOUT,
            )
            _check_subsonic_response(comment_resp, context=f"updatePlaylist(comment) for '{playlist_name}'")
        return ok

# -------------------
# Star a song on Subsonic/Navidrome
# -------------------
def star_subsonic_song(song_id: str) -> bool:
    """PUT a star on a Subsonic/Navidrome song."""
    r = requests.get(
        f"{SUBSONIC_BASE_URL}/star",
        params={**SUBSONIC_AUTH_PARAMS, "id": song_id},
        timeout=HTTP_TIMEOUT,
    )
    return _check_subsonic_response(r, context=f"star song {song_id}") is not None

# -------------------
# Increment play-count on Subsonic/Navidrome
# -------------------
def scrobble_subsonic(song_id: str, count: int = 1):
    """Increment play-count by calling /scrobble N times (optional)."""
    for _ in range(count):
        r = requests.get(
            f"{SUBSONIC_BASE_URL}/scrobble",
            params={**SUBSONIC_AUTH_PARAMS, "id": song_id, "submission": "true"},
            timeout=HTTP_TIMEOUT,
        )
        _check_subsonic_response(r, context=f"scrobble song {song_id}")

# -------------------
# Sync Spotify likes and play counts to Subsonic/Navidrome
# -------------------
def sync_likes_and_playcounts():
    liked_tracks = get_all_liked_tracks()
    print(f"Found {len(liked_tracks)} liked tracks on Spotify.")

    no_match, starred = 0, 0
    progress_bar = trange(0, len(liked_tracks), 100, desc="Importing liked songs", unit="batch", dynamic_ncols=True)

    for i in progress_bar:
        batch = liked_tracks[i:i + 100]
        for item in batch:
            tr = item.get("track") or item.get("item")
            if not tr or tr.get("is_local") or not tr.get("id"):
                continue
            title = tr["name"]
            artists = ", ".join(a["name"] for a in (tr.get("artists") or []))

            subsonic_id = search_subsonic_song(title, artists, tr.get("duration_ms"))
            if subsonic_id:
                enrich_matched_song(subsonic_id)
                if star_subsonic_song(subsonic_id):
                    starred += 1

                # --- Play-count sync (disabled by default) ------------------
                # spotify_plays = estimate_plays_somehow(tr)  # <-- you need your own logic here
                # if spotify_plays:
                #     scrobble_subsonic(subsonic_id, max(0, spotify_plays - 1))
            else:
                no_match += 1

    print(f"Starred {starred} tracks on Navidrome; {no_match} had no match.")

# ---------------------------------------------------------------------------
# Bidirectional Additions: Subsonic ➜ Spotify
# ---------------------------------------------------------------------------

def fetch_subsonic_starred_songs():
    """Return starred songs with enough metadata for safe Spotify matching."""
    r = requests.get(
        f"{SUBSONIC_BASE_URL}/getStarred2",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(r, context="getStarred2")
    if root is None:
        raise RuntimeError("could not read starred songs from Subsonic")
    ns = _xml_ns(root)
    songs = []
    for song in root.findall(f".//{ns}song"):
        duration = song.get("duration")
        try:
            duration_ms = int(float(duration) * 1000) if duration else 0
        except (TypeError, ValueError):
            duration_ms = 0
        songs.append({
            "id": song.get("id") or "",
            "title": song.get("title") or "",
            "artist": song.get("artist") or "",
            "album": song.get("album") or "",
            "duration_ms": duration_ms,
            "isrc": (song.findtext(f"{ns}isrc") or "").strip(),
        })
    return songs


def track_record_from_spotify(track, item=None):
    if not track:
        return None
    artists = []
    for artist in track.get("artists") or []:
        name = artist.get("name", "") if isinstance(artist, dict) else str(artist or "")
        if name:
            artists.append(name)
    return {
        "id": track.get("id") or "",
        "uri": track.get("uri") or "",
        "name": track.get("name") or "",
        "artists": artists,
        "duration_ms": track.get("duration_ms") or 0,
        "isrc": ((track.get("external_ids") or {}).get("isrc") or ""),
        "is_local": bool(
            (item or {}).get("is_local")
            or track.get("is_local")
            or not track.get("id")
        ),
        "type": track.get("type") or "track",
    }


def subsonic_track_record(item):
    return {
        "id": "",
        "uri": "",
        "name": item.get("title") or "",
        "artists": [item.get("artist") or ""] if item.get("artist") else [],
        "duration_ms": item.get("duration_ms") or 0,
        "isrc": item.get("isrc") or "",
        "is_local": False,
        "type": "track",
    }


def _same_recording(a, b):
    if not a or not b:
        return False
    if a.get("id") and a.get("id") == b.get("id"):
        return True
    if a.get("uri") and a.get("uri") == b.get("uri"):
        return True
    if a.get("isrc") and b.get("isrc") and a.get("isrc") == b.get("isrc"):
        return True
    if title_key(a.get("name") or "") != title_key(b.get("name") or ""):
        return False
    a_artists = ", ".join(a.get("artists") or [])
    b_artists = ", ".join(b.get("artists") or [])
    if artist_similarity(a_artists, [{"name": n} for n in b.get("artists") or []]) < 0.85:
        return False
    a_ms, b_ms = a.get("duration_ms") or 0, b.get("duration_ms") or 0
    if a_ms and b_ms:
        return abs(int(a_ms) - int(b_ms)) <= RECORDING_DURATION_TOLERANCE_MS
    return a_ms == b_ms


class RecordingIndex:
    """Track IDs/URIs/ISRCs plus cross-release recording fingerprints."""

    def __init__(self, records=None):
        self.ids = set()
        self.uris = set()
        self.isrcs = set()
        self._by_title = {}
        self.records = []
        for record in records or []:
            self.add(record)

    def add(self, record):
        if not record:
            return
        if record.get("id"):
            self.ids.add(record["id"])
        if record.get("uri"):
            self.uris.add(record["uri"])
        if record.get("isrc"):
            self.isrcs.add(record["isrc"])
        key = title_key(record.get("name") or "")
        if key[0]:
            self._by_title.setdefault(key, []).append(record)
        self.records.append(record)

    def has(self, record):
        if not record:
            return False
        if record.get("id") and record["id"] in self.ids:
            return True
        if record.get("uri") and record["uri"] in self.uris:
            return True
        if record.get("isrc") and record["isrc"] in self.isrcs:
            return True
        key = title_key(record.get("name") or "")
        return any(_same_recording(record, old) for old in self._by_title.get(key, []))

    def has_by_match(self, record):
        """Count an existing track as present if it passes the normal match guard."""
        if not record:
            return False
        if self.has(record):
            return True
        title = record.get("name") or ""
        artist = ", ".join(record.get("artists") or [])
        key = title_key(title)
        for old in self._by_title.get(key, []):
            if _is_reasonable_spotify_match(title, artist, old):
                return True
        return False


def _duration_score(query_ms, result_ms):
    if not query_ms or not result_ms:
        return 0.5
    gap = abs(int(query_ms) - int(result_ms))
    return max(0.0, 1.0 - gap / DURATION_SCORE_WINDOW_MS)


def _is_reasonable_spotify_match(query_title, query_artist, track, threshold=None):
    """Title + artist guard; version tags must agree and duration only scores."""
    title_threshold = TITLE_MATCH_THRESHOLD if threshold is None else threshold
    result_title = track.get("name", "") if isinstance(track, dict) else ""
    result_artists = track.get("artists", []) if isinstance(track, dict) else []
    if title_similarity(query_title, result_title) < title_threshold:
        return False
    if artist_similarity(query_artist, result_artists) < ARTIST_MATCH_THRESHOLD:
        return False
    return True


def _spotify_search_queries(title, artist):
    cleaned_title = clean_song_title(title).replace('"', " ").strip()
    raw_title = str(title or "").replace('"', " ").strip()
    raw_artist = str(artist or "").split(",")[0].strip().replace('"', " ")
    queries = []

    def add(q, min_artist=ARTIST_MATCH_THRESHOLD):
        q = re.sub(r"\s+", " ", q).strip()
        if q and len(q) <= 250 and (q, min_artist) not in queries:
            queries.append((q, min_artist))

    if cleaned_title and raw_artist:
        add(f'track:"{cleaned_title}" artist:"{raw_artist}"')
    if raw_title and raw_artist:
        add(f'track:"{raw_title}" artist:"{raw_artist}"')
    if cleaned_title or raw_title:
        add(f'track:"{cleaned_title or raw_title}"', min_artist=0.85)
    return queries


def _raise_if_fatal_spotify(exc):
    if isinstance(exc, SpotifyOauthError):
        raise PorterFatalError(f"Spotify OAuth error: {exc}") from exc
    status = getattr(exc, "http_status", None) or getattr(exc, "status", None)
    reason = getattr(exc, "reason", None)
    if status in (401, 403, 429) or reason == "QUOTA_EXCEEDED":
        raise PorterFatalError(f"Spotify fatal error ({status} {reason}): {exc}") from exc


def _score_candidate(query_title, query_artist, duration_ms, candidate, preferred_ids):
    artists = [{"name": n} for n in candidate.get("artists") or []]
    title_score = title_similarity(query_title, candidate.get("name") or "")
    artist_score = artist_similarity(query_artist, artists)
    duration_score = _duration_score(duration_ms, candidate.get("duration_ms") or 0)
    total = 0.55 * title_score + 0.35 * artist_score + 0.10 * duration_score
    if preferred_ids and candidate.get("id") in preferred_ids:
        total += PREFERRED_ID_BONUS
    return total, {
        "title": round(title_score, 3),
        "artist": round(artist_score, 3),
        "duration": round(duration_score, 3),
    }


def search_spotify_track(title, artist, duration_ms=None, preferred_ids=None,
                         rejections=None, search_errors=None):
    """Search candidates, score all of them, use fallbacks only after no pass."""
    sp = get_spotify()
    preferred_ids = preferred_ids or set()
    passing = []
    seen_candidates = {}
    for query, min_artist in _spotify_search_queries(title, artist):
        try:
            res = sp.search(q=query, type="track", limit=MAX_SPOTIFY_SEARCH_RESULTS)
        except (SpotifyException, SpotifyOauthError) as exc:
            _raise_if_fatal_spotify(exc)
            print(f"[Spotify ERROR] search failed for '{title}' by '{artist}': {exc}")
            if search_errors is not None:
                search_errors.append({
                    "title": title, "artist": artist, "query": query,
                    "error": str(exc),
                })
            continue
        except requests.exceptions.RequestException as exc:
            print(f"[Spotify ERROR] search failed for '{title}' by '{artist}': {exc}")
            if search_errors is not None:
                search_errors.append({
                    "title": title, "artist": artist, "query": query,
                    "error": str(exc),
                })
            continue
        except Exception as exc:
            print(f"[Spotify ERROR] search failed for '{title}' by '{artist}': {exc}")
            if search_errors is not None:
                search_errors.append({
                    "title": title, "artist": artist, "query": query,
                    "error": str(exc),
                })
            continue
        items = (res.get("tracks") or {}).get("items") or []
        query_passing = []
        for track in items:
            candidate = track_record_from_spotify(track)
            if not candidate or candidate.get("is_local") or not candidate.get("id"):
                continue
            if candidate["id"] in seen_candidates:
                continue
            if title_similarity(title, candidate["name"]) < TITLE_MATCH_THRESHOLD:
                seen_candidates[candidate["id"]] = (candidate, {"title": 0, "artist": 0})
                continue
            artist_score = artist_similarity(
                artist, [{"name": n} for n in candidate.get("artists") or []]
            )
            if artist_score < max(ARTIST_MATCH_THRESHOLD, min_artist):
                seen_candidates[candidate["id"]] = (candidate, {"title": 1, "artist": artist_score})
                continue
            total, scores = _score_candidate(
                title, artist, duration_ms, candidate, preferred_ids
            )
            scores["total"] = round(total, 3)
            seen_candidates[candidate["id"]] = (candidate, scores)
            query_passing.append((total, candidate, scores))
        if query_passing:
            passing.extend(query_passing)
            break
    if not passing:
        candidates = sorted(
            seen_candidates.values(),
            key=lambda pair: pair[1].get("total", 0), reverse=True,
        )[:3]
        detail = [
            {
                "name": cand.get("name"),
                "artists": cand.get("artists"),
                "id": cand.get("id"),
                "scores": scores,
            }
            for cand, scores in candidates
        ]
        print(
            f"[Spotify] Rejected: '{title}' by '{artist}' "
            f"(no candidate passed; top {len(detail)} logged)"
        )
        if rejections is not None:
            rejections.append({
                "title": title, "artist": artist, "reason": "no passing candidate",
                "candidates": detail,
            })
        return None
    passing.sort(key=lambda item: item[0], reverse=True)
    total, candidate, scores = passing[0]
    result = dict(candidate)
    result["scores"] = scores
    return result


def sync_starred_to_spotify(dry_run=False, report=None):
    result = report.setdefault("starred", {}) if report is not None else {}
    result.update({
        "dry_run": dry_run, "rejected": result.get("rejected", []),
        "search_errors": result.get("search_errors", []),
        "matches": result.get("matches", []), "to_like": 0,
        "added": result.get("added", 0), "errors": result.get("errors", []),
    })
    print("Fetching starred tracks from Subsonic…")
    try:
        starred = fetch_subsonic_starred_songs()
    except RuntimeError as exc:
        print(f"[Subsonic ERROR] {exc}")
        result["errors"].append(str(exc))
        return result
    result["starred_found"] = len(starred)
    print(f"Found {len(starred)} starred tracks on the server.")
    liked_items = get_all_liked_tracks()
    liked_records = []
    for item in liked_items:
        rec = track_record_from_spotify(item.get("track") or item.get("item"), item)
        if rec:
            liked_records.append(rec)
    index = RecordingIndex(liked_records)
    staged = RecordingIndex()
    to_like = []
    rejected = result["rejected"]
    search_errors = result["search_errors"]
    matches = result["matches"]
    skipped = 0
    for st in tqdm(starred, desc="Matching on Spotify", unit="song"):
        srv_record = subsonic_track_record(st)
        if index.has(srv_record) or index.has_by_match(srv_record) or staged.has(srv_record):
            skipped += 1
            continue
        preferred = set(index.ids) | set(staged.ids)
        candidate = search_spotify_track(
            st["title"], st["artist"], duration_ms=st.get("duration_ms"),
            preferred_ids=preferred, rejections=rejected,
            search_errors=search_errors,
        )
        if not candidate:
            continue
        if index.has(candidate) or staged.has(candidate):
            skipped += 1
            continue
        to_like.append(candidate["id"])
        matches.append({
            "source_title": st["title"], "source_artist": st["artist"],
            "id": candidate["id"], "name": candidate.get("name"),
            "artists": candidate.get("artists"),
            "duration_ms": candidate.get("duration_ms"),
            "scores": candidate.get("scores"),
        })
        staged.add(candidate)
        result["to_like"] = len(to_like)
    result["already_matched"] = skipped
    print(
        f"Will like {len(to_like)} new tracks on Spotify; "
        f"{skipped} already liked/matched; {len(rejected)} unmatched; "
        f"{len(search_errors)} search errors."
    )
    if not dry_run:
        sp = get_spotify()
        for i in trange(0, len(to_like), LIKE_BATCH_SIZE, desc="Liking in batches", unit="batch"):
            batch = to_like[i:i + LIKE_BATCH_SIZE]
            try:
                sp.current_user_saved_tracks_add(batch)
            except (SpotifyException, requests.exceptions.RequestException) as exc:
                _raise_if_fatal_spotify(exc)
                raise PorterFatalError(f"Spotify liked-songs add failed: {exc}") from exc
            result["added"] = result.get("added", 0) + len(batch)
    else:
        print("[dry-run] Spotify Liked Songs not modified.")
    print("Starred ➜ Spotify sync complete.")
    return result


def fetch_subsonic_playlist(playlist_id):
    r = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylist",
        params={**SUBSONIC_AUTH_PARAMS, "id": playlist_id},
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(r, context=f"getPlaylist {playlist_id}")
    if root is None:
        raise RuntimeError(f"could not read Subsonic playlist {playlist_id}")
    ns = _xml_ns(root)
    tracks = []
    for entry in root.findall(f".//{ns}entry"):
        duration = entry.get("duration")
        try:
            duration_ms = int(float(duration) * 1000) if duration else 0
        except (TypeError, ValueError):
            duration_ms = 0
        tracks.append({
            "id": entry.get("id") or "",
            "title": entry.get("title") or "",
            "artist": entry.get("artist") or "",
            "album": entry.get("album") or "",
            "duration_ms": duration_ms,
            "isrc": (entry.findtext(f"{ns}isrc") or "").strip(),
        })
    return tracks


def parse_playlist_items(raw_items):
    parsed = []
    for pos, item in enumerate(raw_items or []):
        track = item.get("item") or item.get("track")
        rec = track_record_from_spotify(track, item) if track else None
        parsed.append({"position": pos, "track": rec, "raw": item})
    return parsed


def get_playlist_contents(playlist_id):
    raw = get_all_playlist_tracks(playlist_id)
    parsed = parse_playlist_items(raw)
    if raw and not any(p["track"] for p in parsed):
        raise RuntimeError(
            f"non-empty Spotify playlist {playlist_id} parsed to zero tracks; aborting update"
        )
    return parsed


def _is_removable_track(rec):
    return bool(
        rec
        and rec.get("uri")
        and rec.get("id")
        and rec.get("type") == "track"
        and not rec.get("is_local")
    )


def plan_duplicate_removals(parsed_items, dedupe_isrc=True):
    """Plan duplicate removal (exact URI + same ISRC); report other suspects."""
    seen_uris = set()
    seen_isrc = {}
    keep = []
    remove = {}
    local_duplicates = []
    other_duplicates = []
    suspects = []
    by_title = {}
    for entry in parsed_items:
        rec = entry.get("track")
        uri = rec.get("uri") if rec else None
        if not rec or not uri:
            keep.append(entry)
            continue
        if uri in seen_uris:
            if _is_removable_track(rec):
                remove.setdefault(uri, []).append(entry["position"])
            else:
                other = local_duplicates if (rec.get("is_local") or not rec.get("id")) else other_duplicates
                other.append({
                    "position": entry["position"],
                    "uri": uri,
                    "name": rec.get("name"),
                    "artists": rec.get("artists"),
                })
                keep.append(entry)
            continue
        seen_uris.add(uri)
        isrc = (rec.get("isrc") or "").strip()
        if dedupe_isrc and isrc and isrc in seen_isrc:
            if _is_removable_track(rec):
                remove.setdefault(uri, []).append(entry["position"])
            else:
                keep.append(entry)
            continue
        keep.append(entry)
        if isrc:
            seen_isrc[isrc] = uri
        key = title_key(rec.get("name") or "")
        if key[0]:
            for old in by_title.get(key, []):
                old_rec = old["track"]
                if old_rec.get("uri") != uri and _same_recording(old_rec, rec):
                    suspects.append({
                        "positions": [old["position"], entry["position"]],
                        "track_ids": [old_rec.get("id"), rec.get("id")],
                        "uris": [old_rec.get("uri"), uri],
                        "name": rec.get("name"),
                        "artists": rec.get("artists"),
                    })
            by_title.setdefault(key, []).append(entry)
    return {
        "keep": keep,
        "remove": remove,
        "local_duplicates": local_duplicates,
        "other_duplicates": other_duplicates,
        "suspects": suspects,
    }


def _removable_uri_sequence(parsed_items):
    seq = []
    for entry in parsed_items:
        rec = entry.get("track")
        if _is_removable_track(rec):
            seq.append(rec["uri"])
    return seq


def _unique_removable_uri_sequence(parsed_items):
    seq = []
    seen = set()
    for uri in _removable_uri_sequence(parsed_items):
        if uri not in seen:
            seen.add(uri)
            seq.append(uri)
    return seq


def _duplicate_summary(plan):
    return {
        "exact_duplicate_count": sum(len(v) for v in plan["remove"].values()),
        "duplicate_uris": {uri: positions for uri, positions in plan["remove"].items()},
        "local_duplicates": plan["local_duplicates"],
        "other_duplicates": plan["other_duplicates"],
        "suspects": plan["suspects"][:100],
        "suspect_count": len(plan["suspects"]),
    }


def _current_snapshot_id(sp, playlist_id):
    try:
        return (sp.playlist(playlist_id, fields="snapshot_id") or {}).get("snapshot_id")
    except AttributeError:
        return None


def _expected_removable_sequence(before_parsed):
    expected = []
    seen = set()
    for entry in before_parsed:
        rec = entry.get("track")
        if _is_removable_track(rec) and rec["uri"] not in seen:
            seen.add(rec["uri"])
            expected.append(rec["uri"])
    return expected


def _write_journal(playlist_id, before_parsed, plan, snapshot_id=None, mode=None):
    try:
        os.makedirs(JOURNAL_DIR, mode=0o700, exist_ok=True)
        path = os.path.join(JOURNAL_DIR, f"{playlist_id}-{int(time.time() * 1000)}.json")
        data = {
            "playlist_id": playlist_id,
            "created_at": time.time(),
            "snapshot_id": snapshot_id,
            "mode": mode,
            "before_uris": [p["track"].get("uri") if p["track"] else None for p in before_parsed],
            "final_uris": [p["track"].get("uri") if p["track"] else None for p in plan["keep"]],
            "removed_uris": list(plan["remove"].keys()),
        }
        with open(path, "w") as file:
            json.dump(data, file, indent=2)
        os.chmod(path, 0o600)
        return path
    except OSError as exc:
        raise PorterFatalError(f"could not write cleanup journal: {exc}") from exc


def _restore_missing_tracks(sp, playlist_id, expected, journal_path):
    current = get_playlist_contents(playlist_id)
    actual = _removable_uri_sequence(current)
    missing = set(expected) - set(actual)
    if missing:
        try:
            for index, uri in enumerate(expected):
                if uri in missing:
                    sp.playlist_add_items(playlist_id, [uri], position=index)
        except Exception as exc:
            raise PorterFatalError(
                f"cleanup restore failed for {playlist_id}; journal: {journal_path}: {exc}"
            ) from exc
    current = get_playlist_contents(playlist_id)
    if _removable_uri_sequence(current) != expected:
        raise PorterFatalError(
            f"cleanup restore verification failed for {playlist_id}; journal: {journal_path}"
        )


def _positions_payload(plan):
    flat = []
    for uri, positions in plan["remove"].items():
        for pos in positions:
            flat.append((pos, uri))
    flat.sort(key=lambda pair: pair[0], reverse=True)
    batch = flat[:PLAYLIST_BATCH_SIZE]
    grouped = {}
    for pos, uri in batch:
        grouped.setdefault(uri, []).append(pos)
    return [
        {"uri": uri, "positions": sorted(positions, reverse=True)}
        for uri, positions in grouped.items()
    ]


def _remove_all_reinsert(sp, playlist_id, before_parsed, plan, journal_path, expected):
    removed_uris = list(plan["remove"].keys())
    try:
        # Live probe: Spotify 2.26.1 ignores snapshot_id on these deletes (no-op),
        # so journal the snapshot for audit but omit it from delete calls.
        for i in range(0, len(removed_uris), PLAYLIST_BATCH_SIZE):
            chunk = removed_uris[i:i + PLAYLIST_BATCH_SIZE]
            sp.playlist_remove_all_occurrences_of_items(playlist_id, chunk)
        removed_set = set(removed_uris)
        for index, entry in enumerate(plan["keep"]):
            rec = entry.get("track")
            if rec and rec.get("uri") in removed_set:
                sp.playlist_add_items(playlist_id, [rec["uri"]], position=index)
    except Exception as exc:
        try:
            _restore_missing_tracks(sp, playlist_id, expected, journal_path)
        except PorterFatalError:
            raise
        raise PorterFatalError(
            f"reinsert cleanup failed for {playlist_id}; journal: {journal_path}: {exc}"
        ) from exc


def _expected_is_subsequence(expected, actual):
    iterator = iter(actual)
    return all(any(item == wanted for item in iterator) for wanted in expected)


def cleanup_playlist_duplicates(playlist_id, dry_run=False, position_mode=None):
    before = get_playlist_contents(playlist_id)
    plan = plan_duplicate_removals(before)
    summary = _duplicate_summary(plan)
    summary["removed"] = 0
    summary["verified"] = None
    summary["report_only"] = False
    expected = _removable_uri_sequence(plan["keep"])
    if dry_run or not plan["remove"]:
        summary["removed"] = 0
        summary["would_remove"] = summary["exact_duplicate_count"] if dry_run else 0
        return summary, plan["keep"]
    mode = position_mode or SPOTIFY_POSITION_MODE
    if mode == "report":
        summary["report_only"] = True
        summary["would_remove"] = summary["exact_duplicate_count"]
        return summary, plan["keep"]
    sp = get_spotify()
    initial_dupes = summary["exact_duplicate_count"]
    snapshot_id = _current_snapshot_id(sp, playlist_id)
    journal_path = _write_journal(
        playlist_id, before, plan, snapshot_id=snapshot_id, mode=mode
    )
    summary["journal_path"] = journal_path
    if mode == "reinsert":
        _remove_all_reinsert(sp, playlist_id, before, plan, journal_path, expected)
    else:
        while plan["remove"]:
            before_dupes = sum(len(v) for v in plan["remove"].values())
            payload = _positions_payload(plan)
            try:
                sp.playlist_remove_specific_occurrences_of_items(playlist_id, payload)
            except (SpotifyException, SpotifyOauthError, requests.exceptions.RequestException) as exc:
                _raise_if_fatal_spotify(exc)
                raise PorterFatalError(
                    f"cleanup delete failed for {playlist_id}; journal: {journal_path}: {exc}"
                ) from exc
            current = get_playlist_contents(playlist_id)
            actual_unique = _unique_removable_uri_sequence(current)
            if not _expected_is_subsequence(expected, actual_unique):
                current = get_playlist_contents(playlist_id)
                actual_unique = _unique_removable_uri_sequence(current)
                if not _expected_is_subsequence(expected, actual_unique):
                    _restore_missing_tracks(sp, playlist_id, expected, journal_path)
                    raise PorterFatalError(
                        f"cleanup verification mismatch for {playlist_id}; journal: {journal_path}"
                    )
            plan = plan_duplicate_removals(current)
            after_dupes = sum(len(v) for v in plan["remove"].values())
            if after_dupes >= before_dupes:
                raise PorterFatalError(
                    f"cleanup made no progress for {playlist_id}; journal: {journal_path}"
                )
            snapshot_id = _current_snapshot_id(sp, playlist_id)
    after = get_playlist_contents(playlist_id)
    actual = _removable_uri_sequence(after)
    if actual != expected:
        after = get_playlist_contents(playlist_id)
        actual = _removable_uri_sequence(after)
        if actual != expected:
            _restore_missing_tracks(sp, playlist_id, expected, journal_path)
            raise PorterFatalError(
                f"cleanup verification mismatch for {playlist_id}; journal: {journal_path}"
            )
    after_plan = plan_duplicate_removals(after)
    summary["removed"] = initial_dupes - sum(len(v) for v in after_plan["remove"].values())
    summary["verified"] = True
    summary["verified_order_preserved"] = True
    summary["after_duplicate_count"] = sum(len(v) for v in after_plan["remove"].values())
    return summary, after


def _is_local_only_playlist(name):
    lowered = (name or "").strip().lower()
    return lowered.startswith("daily mix") or lowered == "navidj"


def _add_playlist_items(sp, playlist_id, uris, entry=None):
    for i in range(0, len(uris), PLAYLIST_BATCH_SIZE):
        batch = uris[i:i + PLAYLIST_BATCH_SIZE]
        sp.playlist_add_items(playlist_id, batch)
        if entry is not None:
            entry["added"] = entry.get("added", 0) + len(batch)


def sync_playlists_to_spotify(dry_run=False, report=None, only_playlists=None,
                              cleanup_only=False, position_mode=None) -> dict:
    print("\n▶ Syncing server playlists ➜ Spotify (ID + recording dedupe)…")
    result = report.setdefault("playlists", {}) if report is not None else {}
    result.update({
        "dry_run": dry_run,
        "cleanup_only": cleanup_only,
        "position_mode": position_mode or SPOTIFY_POSITION_MODE,
        "playlists": result.get("playlists", []),
        "errors": result.get("errors", []),
        "search_errors": result.get("search_errors", []),
    })
    resp = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylists",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(resp, context="getPlaylists")
    if root is None:
        print("  Could not fetch server playlists; aborting sync.")
        result["errors"].append("could not fetch server playlists")
        return result
    ns = _xml_ns(root)
    server_pls = []
    for pl in root.findall(f".//{ns}playlist"):
        server_pls.append((pl.get("name"), pl.get("id")))
    only_names = None
    if only_playlists:
        only_names = {n.strip() for n in only_playlists if n and n.strip()}

    sp = get_spotify()
    all_spotify = get_all_user_playlists()
    user_id = sp.me()["id"]
    owned_by_name = {}
    nonowned_by_name = {}
    for pl in all_spotify:
        owner_id = ((pl.get("owner") or {}).get("id"))
        bucket = owned_by_name if owner_id == user_id else nonowned_by_name
        bucket.setdefault(pl.get("name"), []).append(pl)
    server_name_counts = {}
    for name, _ in server_pls:
        server_name_counts[name] = server_name_counts.get(name, 0) + 1

    for name, srv_id in server_pls:
        if only_names is not None and name not in only_names:
            continue
        entry = {
            "name": name, "server_id": srv_id, "added": 0,
            "rejected": [], "search_errors": [], "matches": [],
        }
        result["playlists"].append(entry)
        if _is_local_only_playlist(name):
            entry["skipped"] = "local-only playlist"
            continue
        if server_name_counts.get(name, 0) > 1:
            entry["skipped"] = "duplicate server playlist names"
            continue
        try:
            entry["navidrome_cleanup"] = cleanup_subsonic_playlist_duplicates(
                name, srv_id, dry_run=dry_run
            )
            srv_tracks = fetch_subsonic_playlist(srv_id)
        except PorterFatalError:
            raise
        except Exception as exc:
            entry["error"] = f"Subsonic playlist read/cleanup failed: {exc}"
            result["errors"].append(f"{name}: {entry['error']}")
            continue
        if not srv_tracks:
            entry["skipped"] = "empty server playlist"
            continue
        matches = owned_by_name.get(name, [])
        if len(matches) > 1:
            entry["skipped"] = "duplicate owned Spotify playlist names"
            entry["spotify_ids"] = [pl.get("id") for pl in matches]
            continue
        if not matches and nonowned_by_name.get(name):
            entry["skipped"] = "non-owned Spotify playlist name match"
            entry["spotify_ids"] = [pl.get("id") for pl in nonowned_by_name[name]]
            continue
        sp_pl = matches[0] if matches else None
        existing_parsed = []
        if sp_pl is not None:
            entry["spotify_id"] = sp_pl["id"]
            entry["collaborative"] = bool(sp_pl.get("collaborative"))
            if entry["collaborative"]:
                print(f"  Note: '{name}' is a collaborative playlist owned by you.")
            try:
                if dry_run:
                    contents = get_playlist_contents(sp_pl["id"])
                    plan = plan_duplicate_removals(contents)
                    entry["cleanup"] = {
                        **_duplicate_summary(plan),
                        "dry_run": True,
                        "would_remove": sum(len(v) for v in plan["remove"].values()),
                    }
                    existing_parsed = plan["keep"]
                else:
                    summary, existing_parsed = cleanup_playlist_duplicates(
                        sp_pl["id"], dry_run=False, position_mode=position_mode
                    )
                    entry["cleanup"] = summary
            except PorterFatalError:
                raise
            except (SpotifyException, SpotifyOauthError) as exc:
                _raise_if_fatal_spotify(exc)
                entry["error"] = f"Spotify read/cleanup failed: {exc}"
                result["errors"].append(f"{name}: {entry['error']}")
                continue
            except (RuntimeError, requests.exceptions.RequestException) as exc:
                entry["error"] = str(exc)
                result["errors"].append(f"{name}: {entry['error']}")
                continue
        else:
            entry["would_create_private"] = dry_run
        if cleanup_only:
            entry["cleanup_only"] = True
            continue

        index = RecordingIndex(
            [p["track"] for p in existing_parsed if p.get("track")]
        )
        staged = RecordingIndex()
        to_add = []
        rejected = entry["rejected"]
        search_errors = entry["search_errors"]
        skipped_existing = 0
        for st in tqdm(srv_tracks, desc=f"  {name}", unit="song", leave=False):
            srv_record = subsonic_track_record(st)
            if (index.has(srv_record) or index.has_by_match(srv_record)
                    or staged.has(srv_record)):
                skipped_existing += 1
                continue
            preferred = set(index.ids) | set(staged.ids)
            candidate = search_spotify_track(
                st["title"], st["artist"], duration_ms=st.get("duration_ms"),
                preferred_ids=preferred, rejections=rejected,
                search_errors=search_errors,
            )
            if not candidate:
                continue
            if index.has(candidate) or staged.has(candidate):
                skipped_existing += 1
                continue
            to_add.append(candidate["uri"])
            entry["matches"].append({
                "source_title": st["title"], "source_artist": st["artist"],
                "id": candidate["id"], "uri": candidate["uri"],
                "name": candidate.get("name"),
                "artists": candidate.get("artists"),
                "duration_ms": candidate.get("duration_ms"),
                "scores": candidate.get("scores"),
            })
            staged.add(candidate)
        entry["server_tracks"] = len(srv_tracks)
        entry["to_add"] = len(to_add)
        entry["skipped_existing"] = skipped_existing
        result["search_errors"].extend(search_errors)
        if dry_run:
            if sp_pl is None and to_add:
                entry["would_create_private"] = True
            entry["would_add"] = len(to_add)
            continue
        if not to_add:
            continue
        try:
            if sp_pl is None:
                created = sp.current_user_playlist_create(name, public=False)
                sp_pl = created
                entry["spotify_id"] = created.get("id")
                entry["created_private"] = created.get("id")
                owned_by_name.setdefault(name, []).append(created)
            _add_playlist_items(sp, sp_pl["id"], to_add, entry=entry)
            after = get_playlist_contents(sp_pl["id"])
            after_uris = [p["track"].get("uri") for p in after if p.get("track") and p["track"].get("uri")]
            dup_after = plan_duplicate_removals(after)
            entry["after_duplicate_count"] = sum(len(v) for v in dup_after["remove"].values())
            entry["missing_after_add"] = [uri for uri in to_add if uri not in after_uris]
            if entry["after_duplicate_count"] or entry["missing_after_add"]:
                entry["error"] = "post-add verification issue"
                result["errors"].append(f"{name}: {entry['error']}")
                raise PorterFatalError(
                    f"post-add verification issue in '{name}': "
                    f"duplicates={entry['after_duplicate_count']} "
                    f"missing={len(entry['missing_after_add'])}"
                )
        except PorterFatalError:
            raise
        except (SpotifyException, SpotifyOauthError) as exc:
            _raise_if_fatal_spotify(exc)
            raise PorterFatalError(f"Spotify write failed for '{name}': {exc}") from exc
        except requests.exceptions.RequestException as exc:
            raise PorterFatalError(f"Spotify write failed for '{name}': {exc}") from exc
    print("✅  Server ➜ Spotify playlist sync finished.\n")
    return result

# -------------------
# Main Function
# -------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="Transfer Spotify playlists to Subsonic.")
    parser.add_argument("--sync-starred", choices=['y', 'n'], help="Sync Subsonic 'starred' ➜ Spotify 'Liked Songs'?")
    parser.add_argument("--sync-playlists", choices=['y', 'n'], help="Sync Subsonic playlists ➜ Spotify?")
    parser.add_argument("--import-liked", choices=['y', 'n'], help="Import liked songs from Spotify?")
    parser.add_argument("--import-playlists", choices=['y', 'n'], help="Import playlists from Spotify?")
    parser.add_argument("--playlists", type=str, help="Comma-separated playlist names to limit (Spotify-bound sync or import).")
    parser.add_argument("--dry-run", action="store_true", help="Report Spotify-bound changes without writing.")
    parser.add_argument("--cleanup-only", action="store_true", help="With sync-playlists: clean duplicates only, add nothing.")
    parser.add_argument("--position-mode", choices=["report", "positions", "reinsert"], help="Duplicate cleanup mode.")
    return parser.parse_args()


def write_run_report(report):
    """Persist the run report outside the public repo with private permissions."""
    try:
        os.makedirs(REPORT_DIR, mode=0o700, exist_ok=True)
        path = os.path.join(
            REPORT_DIR, f"porter-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.json"
        )
        with open(path, "w") as file:
            json.dump(report, file, indent=2, default=str)
        os.chmod(path, 0o600)
        print(f"Report saved: {path}")
        return path
    except OSError as exc:
        print(f"[WARN] could not save run report: {exc}")
        return None


def _report_has_errors(report):
    if report.get("error"):
        return True
    if report.get("starred", {}).get("errors"):
        return True
    playlists = report.get("playlists", {})
    if playlists.get("errors"):
        return True
    return any(entry.get("error") for entry in playlists.get("playlists", []))


def run():
    args = parse_arguments()
    report = CURRENT_REPORT
    report.clear()
    report.update({
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": vars(args),
        "dry_run": bool(getattr(args, "dry_run", False)),
        "status": "running",
    })

    # Collect y/n inputs upfront
    sync_starred = args.sync_starred or input("Sync Subsonic 'starred' ➜ Spotify 'Liked Songs'? (y/n): ").strip().lower()
    sync_playlists = args.sync_playlists or input("Sync Subsonic playlists ➜ Spotify? (y/n): ").strip().lower()
    import_liked_songs = args.import_liked or input("Do you want to import liked songs from Spotify? (y/n): ").strip().lower()
    import_playlists = args.import_playlists or input("Do you want to import playlists from Spotify? (y/n): ").strip().lower()
    dry_run = bool(getattr(args, "dry_run", False))
    only_playlists = (
        [name.strip() for name in args.playlists.split(",") if name.strip()]
        if args.playlists else None
    )

    if sync_starred == 'y':
        sync_starred_to_spotify(dry_run=dry_run, report=report)

    if sync_playlists == 'y':
        sync_playlists_to_spotify(
            dry_run=dry_run, report=report, only_playlists=only_playlists,
            cleanup_only=bool(getattr(args, "cleanup_only", False)),
            position_mode=getattr(args, "position_mode", None),
        )

    if dry_run and (import_liked_songs == 'y' or import_playlists == 'y'):
        print("[dry-run] Spotify ➜ Navidrome imports skipped (dry-run only covers Spotify-bound syncs).")

    if import_liked_songs == 'y' and not dry_run:
        sync_likes_and_playcounts()

    if import_playlists == 'y' and not dry_run:
        playlists = []
        if args.playlists:
            playlists = [name.strip() for name in args.playlists.split(',')]
        else:
            all_playlists = get_all_user_playlists()
            print("Available Spotify playlists:")
            for idx, pl in enumerate(all_playlists, start=1):
                print(f"  {idx}. {pl['name']}")

            sel = input("Enter the numbers of the playlists to migrate, separated by commas: ")
            playlists = [all_playlists[int(i.strip()) - 1]['name'] for i in sel.split(',') if i.strip().isdigit()]

        if not playlists:
            print("No valid playlists selected. Exiting.")
        else:
            missing_songs, missing_albums = {}, {}

            for pl_name in playlists:
                pl = next((pl for pl in get_all_user_playlists() if pl['name'] == pl_name), None)
                if not pl:
                    print(f"Playlist '{pl_name}' not found. Skipping.")
                    continue

                print(f"Processing playlist: {pl['name']}")
                name, desc = pl['name'], pl.get('description', '')
                tracks = get_all_playlist_tracks(pl['id'])
                ids = []
                for item in tracks:
                    tr = item.get("track") or item.get("item")
                    if not tr or tr.get("is_local") or not tr.get("id"):
                        continue
                    tn = tr['name']
                    artists = ", ".join(a['name'] for a in (tr.get("artists") or []))
                    alb = (tr.get("album") or {}).get("name", "Unknown album")
                    sid = search_subsonic_song(tn, artists, tr.get("duration_ms"))
                    if sid:
                        enrich_matched_song(sid)
                        ids.append(sid)
                    else:
                        missing_albums[alb] = missing_albums.get(alb, 0) + 1
                        missing_songs[tn] = missing_songs.get(tn, 0) + 1

                img = fetch_spotify_playlist_image(pl['id'])
                if create_or_update_subsonic_playlist(name, ids, desc):
                    print(f"Playlist '{name}' successfully transferred.")
                    try:
                        nd_id = get_subsonic_playlist_id(name)
                    except RuntimeError as exc:
                        print(f"[Subsonic ERROR] {exc}")
                        nd_id = None
                    if img and nd_id and set_navidrome_playlist_image(nd_id, img):
                        print(f"Image for '{name}' set successfully.")

            print("All playlists have been successfully transferred.")

            print("\nTop 15 albums with missing songs:")
            for alb, cnt in sorted(missing_albums.items(), key=lambda x: x[1], reverse=True)[:15]:
                print(f"  - {alb}: {cnt}")

            print("\nTop 10 missing songs:")
            for sn, cnt in sorted(missing_songs.items(), key=lambda x: x[1], reverse=True)[:10]:
                print(f"  - {sn}: {cnt}")
    report["status"] = "error" if _report_has_errors(report) else "ok"
    return report


def _open_lock_file(path):
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        os.chmod(path, 0o666)
    return os.fdopen(fd, "r+")


def main():
    global _lyrics_changed
    _lyrics_seen.clear()
    _lyrics_changed = False
    CURRENT_REPORT.clear()
    lock_path = os.environ.get("NAVIFY_PORTER_LOCK", "/tmp/navify-portLibrary.lock")
    try:
        lock_file = _open_lock_file(lock_path)
    except OSError as exc:
        print(f"[ERROR] could not open porter lock {lock_path}: {exc}")
        return 1
    try:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[ERROR] Another Library Porter run is active; refusing to run concurrently.")
            return 1
        report = None
        try:
            report = run()
        except Exception as exc:
            report = dict(CURRENT_REPORT) if CURRENT_REPORT else {
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "args": sys.argv[1:],
            }
            report["status"] = "error"
            report["error"] = repr(exc)
            raise
        finally:
            if report:
                write_run_report(report)
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    finally:
        lock_file.close()
        if _lyrics_changed:
            try:
                request_scan(secrets)
                print("Navidrome scan requested for added lyrics.")
            except Exception:
                print("Lyrics added; scan request failed. Scan Navidrome manually.")
    return 1 if report and report.get("status") == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())