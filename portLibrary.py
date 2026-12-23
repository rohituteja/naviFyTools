"""
Spotify ↔ Subsonic playlist and library sync utility.

- Syncs starred/liked songs and playlists between Spotify and Subsonic/Navidrome.
- Supports both interactive and argument-driven CLI usage.

Usage:
    python portLibrary.py [--sync-starred y/n] [--sync-playlists y/n] [--import-liked y/n] [--import-playlists y/n] [--playlists "Playlist1,Playlist2"]

If arguments are omitted, the script will prompt for them interactively.
"""

import os
import configparser
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import requests
import xml.etree.ElementTree as ET
import argparse
from rapidfuzz import fuzz
import re
import unicodedata
import difflib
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

# Set up Spotify API client
def authenticate_spotify():
    sp_oauth = SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=SPOTIFY_REDIRECT_URI,
        scope=SPOTIFY_SCOPE,
        cache_path=SPOTIFY_CACHE_PATH,
        show_dialog=False                 # <-- don’t force prompt
    )

    token_info = sp_oauth.get_cached_token()          # ① look for cache

    if token_info and sp_oauth.is_token_expired(token_info):
        try:
            token_info = sp_oauth.refresh_access_token(   # ② silent refresh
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

    if not token_info:                                # ③ interactive login
        auth_url = sp_oauth.get_authorize_url()
        print("Authorize here:", auth_url)
        redirected = input("Paste the full redirect URL: ").strip()
        code = sp_oauth.parse_response_code(redirected)
        token_info = sp_oauth.get_access_token(code)

    return spotipy.Spotify(auth=token_info["access_token"])

# Usage
sp = authenticate_spotify()

# Pagination Helpers
def get_all_user_playlists():
    playlists = []
    limit = 50
    offset = 0
    while True:
        resp = sp.current_user_playlists(limit=limit, offset=offset)
        items = resp.get('items', [])
        playlists.extend(items)
        if len(items) < limit:
            break
        offset += limit
    return playlists


def get_all_playlist_tracks(playlist_id):
    tracks = []
    limit = 100
    offset = 0
    while True:
        resp = sp.playlist_items(playlist_id, limit=limit, offset=offset)
        items = resp.get('items', [])
        tracks.extend(items)
        if len(items) < limit:
            break
        offset += limit
    return tracks

# Utility Functions
def clean_song_title(song_title):
    patterns = [
        r"\(feat\..*?\)", r"\(ft\..*?\)", r"-\s*feat\..*", r"-\s*ft\..*",
        r"ft\..*", r"feat\..*", r"\(.*?remaster.*?\)", r"- .*? Remaster",
        r"- Remastered.*?", r"- Single Version", r"- Live", r"- From",
        r"\[.*?\]", r"\(.*?\)"
    ]
    for pattern in patterns:
        song_title = re.sub(pattern, "", song_title, flags=re.IGNORECASE)
    song_title = re.sub(r"[-–—]\s*$", "", song_title).strip()
    return re.sub(r"\s+", " ", song_title).strip()


def normalize_text(text: str) -> str:
    """
    Unicode-normalize, strip accents and punctuation, lowercase.
    """
    nfkd = unicodedata.normalize('NFKD', text)
    no_diacritics = ''.join(c for c in nfkd if not unicodedata.combining(c))
    cleaned = ''.join(c for c in no_diacritics if c.isalnum() or c.isspace())
    return cleaned.lower().strip()


def fetch_spotify_playlist_image(playlist_id):
    images = sp.playlist(playlist_id).get("images", [])
    return images[0].get("url") if images else None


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
        ns = root.tag.split('}')[0] + '}' if '}' in root.tag else ''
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
    return b"".join(chunks), filename, content_type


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


def search_subsonic_song(song_title, artist_names):
    """
    Search Subsonic by normalized title and first artist; require both fuzzy-match thresholds.
    Falls back to title-only match if normalized artist is non-alphanumeric.
    """
    raw_title = clean_song_title(song_title)
    # Extract first artist and clean
    first_artist = artist_names.split(',')[0].strip()
    raw_artist = clean_song_title(first_artist)

    # Determine if artist has alphanumeric
    has_alnum = bool(re.search(r"[A-Za-z0-9]", raw_artist))

    title_query = normalize_text(raw_title)
    artist_query = normalize_text(raw_artist)

    response = requests.get(
        f"{SUBSONIC_BASE_URL}/search3",
        params={**SUBSONIC_AUTH_PARAMS, 'query': raw_title, 'type': 'song', 'songCount': 100},
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(response, context=f"search3 query='{raw_title}'")
    if root is None:
        return None
    ns = root.tag.split('}')[0] + '}'

    best_match = None
    best_score = 0
    for song in root.findall(f".//{ns}song"):
        xml_title = normalize_text(song.get('title') or '')
        title_score = fuzz.partial_ratio(title_query, xml_title)

        if has_alnum:
            # require artist match if valid artist present
            xml_artist = normalize_text(song.get('artist') or '')
            artist_score = fuzz.partial_ratio(artist_query, xml_artist)
            if title_score > 75 and artist_score > 75:
                avg_score = (title_score + artist_score) / 2
                if avg_score > best_score:
                    best_score = avg_score
                    best_match = song
        else:
            # fallback: title-only
            if title_score > 75 and title_score > best_score:
                best_score = title_score
                best_match = song

    return best_match.get('id') if best_match is not None else None


def get_subsonic_playlist_id(playlist_name):
    response = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylists",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(response, context="getPlaylists")
    if root is None:
        return None
    ns = root.tag.split('}')[0] + '}'
    for pl in root.findall(f".//{ns}playlist"):
        if pl.get('name') == playlist_name:
            return pl.get('id')
    return None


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
    ns = root.tag.split('}')[0] + '}'
    return {entry.get('id') for entry in root.findall(f".//{ns}entry") if entry.get('id')}


def create_or_update_subsonic_playlist(playlist_name, song_ids, description):
    pl_id = get_subsonic_playlist_id(playlist_name)
    if pl_id:
        # Non-destructive update: only ADD songs that aren't already present.
        # `createPlaylist` with a `playlistId` REPLACES the entire song list,
        # which would silently and permanently delete any track that failed
        # to match on this particular run even though it was correctly
        # present before. So for an existing playlist we only ever add.
        existing_ids = get_subsonic_playlist_song_ids(pl_id)
        if existing_ids is None:
            # Couldn't read the current contents; adding blindly would
            # duplicate every song already present, so skip this playlist.
            print(f"[Subsonic ERROR] could not read existing playlist '{playlist_name}'; skipping update to avoid duplicates")
            return False
        new_ids = [sid for sid in song_ids if sid not in existing_ids]

        ok = True
        if new_ids:
            add_resp = requests.get(
                f"{SUBSONIC_BASE_URL}/updatePlaylist",
                params={**SUBSONIC_AUTH_PARAMS, 'playlistId': pl_id, 'songIdToAdd': new_ids},
                timeout=HTTP_TIMEOUT,
            )
            ok = _check_subsonic_response(add_resp, context=f"updatePlaylist(add) for '{playlist_name}'") is not None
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
        resp = requests.get(
            f"{SUBSONIC_BASE_URL}/createPlaylist",
            params={**SUBSONIC_AUTH_PARAMS, 'name': playlist_name, 'songId': song_ids},
            timeout=HTTP_TIMEOUT,
        )
        new_root = _check_subsonic_response(resp, context=f"createPlaylist for '{playlist_name}'")
        if new_root is None:
            return False
        ns2 = new_root.tag.split('}')[0] + '}'
        new_pl = new_root.find(f".//{ns2}playlist")
        new_id = new_pl.get('id') if new_pl is not None else None
        if new_id:
            comment_resp = requests.get(
                f"{SUBSONIC_BASE_URL}/updatePlaylist",
                params={**SUBSONIC_AUTH_PARAMS, 'playlistId': new_id, 'comment': description},
                timeout=HTTP_TIMEOUT,
            )
            _check_subsonic_response(comment_resp, context=f"updatePlaylist(comment) for '{playlist_name}'")
        return True

# -------------------
# Fetch all liked tracks from Spotify
# -------------------
def get_all_liked_tracks():
    """Return full list of saved tracks (Spotify 'Liked Songs')."""
    liked = []
    limit, offset = 50, 0
    while True:
        resp = sp.current_user_saved_tracks(limit=limit, offset=offset)
        items = resp.get("items", [])
        liked.extend(items)
        if len(items) < limit:
            break
        offset += limit
    return liked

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
            tr = item["track"]
            title = tr["name"]
            artists = ", ".join(a["name"] for a in tr["artists"])

            subsonic_id = search_subsonic_song(title, artists)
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
    """Return list of dicts with keys title, artist for all starred songs on Subsonic/Navidrome."""
    r = requests.get(
        f"{SUBSONIC_BASE_URL}/getStarred2",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(r, context="getStarred2")
    if root is None:
        return []
    ns = root.tag.split("}")[0] + "}"
    songs = []
    for song in root.findall(f".//{ns}song"):
        songs.append({
            "title": song.get("title") or "",
            "artist": song.get("artist") or "",
        })
    return songs


def _is_reasonable_spotify_match(query_title, query_artist, track, threshold=0.6):
    """
    Sanity-check a Spotify search result against the query before accepting
    it. Spotify's search can return the top hit for a totally different song
    when nothing close exists, so we fuzzy-compare normalized title/artist
    (stdlib difflib) rather than trusting items[0] blindly.
    """
    result_title = normalize_text(track.get("name", ""))
    result_artist = normalize_text(
        ", ".join(a.get("name", "") for a in track.get("artists", []))
    )
    q_title = normalize_text(clean_song_title(query_title))
    q_artist = normalize_text(clean_song_title(query_artist.split(",")[0]))

    title_ratio = difflib.SequenceMatcher(None, q_title, result_title).ratio()
    artist_ratio = (
        difflib.SequenceMatcher(None, q_artist, result_artist).ratio()
        if q_artist else 1.0
    )

    return title_ratio >= threshold and artist_ratio >= threshold


def search_spotify_track(title, artist):
    query = f"track:{clean_song_title(title)} artist:{artist.split(',')[0]}"
    try:
        res = sp.search(q=query, type="track", limit=1)
        items = res.get("tracks", {}).get("items", [])
        if not items:
            return None
        candidate = items[0]
        if not _is_reasonable_spotify_match(title, artist, candidate):
            cand_title = candidate.get("name", "?")
            cand_artist = ", ".join(a.get("name", "?") for a in candidate.get("artists", []))
            print(
                f"[Spotify] Rejected weak match: searched for '{title}' by '{artist}', "
                f"top result was '{cand_title}' by '{cand_artist}'"
            )
            return None
        return candidate["id"]
    except Exception as e:
        print(f"[Spotify ERROR] search failed for '{title}' by '{artist}': {e}")
        return None


def sync_starred_to_spotify():
    print("Fetching starred tracks from Subsonic…")
    starred = fetch_subsonic_starred_songs()
    print(f"Found {len(starred)} starred tracks on the server.")
    liked = get_all_liked_tracks()
    liked_ids = {item["track"]["id"] for item in liked}
    to_like = []
    for st in tqdm(starred, desc="Matching on Spotify", unit="song"):
        sid = search_spotify_track(st["title"], st["artist"])
        if sid and sid not in liked_ids:
            to_like.append(sid)
    print(f"Will like {len(to_like)} new tracks on Spotify.")
    for i in trange(0, len(to_like), 50, desc="Liking in batches", unit="batch"):
        batch = to_like[i:i + 50]
        sp.current_user_saved_tracks_add(batch)
    print("Starred ➜ Spotify sync complete.")


def fetch_subsonic_playlist(playlist_id):
    r = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylist",
        params={**SUBSONIC_AUTH_PARAMS, "id": playlist_id},
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(r, context=f"getPlaylist {playlist_id}")
    if root is None:
        return []
    ns = root.tag.split("}")[0] + "}"
    tracks = []
    for entry in root.findall(f".//{ns}entry"):
        tracks.append((entry.get("title") or "", entry.get("artist") or ""))
    return tracks


def title_key(title: str) -> str:
    return normalize_text(clean_song_title(title))


def artist_key(artist: str) -> str:
    # Only first listed artist matters for fuzzy compare
    return normalize_text(clean_song_title(artist.split(",")[0]))


def sync_playlists_to_spotify() -> None:
    print("\n▶ Syncing server playlists ➜ Spotify (title‑centric dedupe)…")

    # 1️⃣ Gather server playlists
    resp = requests.get(
        f"{SUBSONIC_BASE_URL}/getPlaylists",
        params=SUBSONIC_AUTH_PARAMS,
        timeout=HTTP_TIMEOUT,
    )
    root = _check_subsonic_response(resp, context="getPlaylists")
    if root is None:
        print("  Could not fetch server playlists; aborting sync.")
        return
    ns = root.tag.split("}")[0] + "}"
    server_pls = {pl.get("name"): pl.get("id") for pl in root.findall(f".//{ns}playlist")}

    # 2️⃣ Gather Spotify playlists
    spotify_pls = {pl["name"]: pl for pl in get_all_user_playlists()}
    user_id = sp.me()["id"]

    for name, srv_id in server_pls.items():

        if name == "naviDJ":
            continue  # Skip the naviDJ playlist

        srv_tracks = fetch_subsonic_playlist(srv_id)
        if not srv_tracks:
            continue

        # Build lookup of existing titles → list[artist_keys]
        if name in spotify_pls:
            sp_pl = spotify_pls[name]
            sp_items = get_all_playlist_tracks(sp_pl["id"])
            existing_titles = {}
            for it in sp_items:
                tr = it.get("track")
                if not tr:
                    continue
                t_key = title_key(tr["name"])
                a_key = artist_key(", ".join(a["name"] for a in tr["artists"]))
                existing_titles.setdefault(t_key, []).append(a_key)
        else:
            sp_pl = None
            existing_titles = {}

        seen_titles = {}
        to_add = []
        for ttl, art in srv_tracks:
            t_key = title_key(ttl)
            a_key = artist_key(art)

            # Stage‑run duplicate check
            staged_artists = seen_titles.get(t_key, [])
            all_artists_for_title = existing_titles.get(t_key, []) + staged_artists
            duplicate = False
            for ex_a in all_artists_for_title:
                if fuzz.partial_ratio(a_key, ex_a) >= 70:
                    duplicate = True
                    break
            if duplicate:
                continue

            # Search Spotify for a track ID
            tid = search_spotify_track(ttl, art)
            if not tid:
                continue

            to_add.append(tid)
            seen_titles.setdefault(t_key, []).append(a_key)

        if not to_add:
            continue

        if sp_pl is None:
            print(f"  • Creating new playlist ‘{name}’ with {len(to_add)} tracks…")
            sp_pl = sp.user_playlist_create(user_id, name, public=True)
        else:
            print(f"  • Adding {len(to_add)} unique tracks to Spotify playlist ‘{name}’.")

        for i in range(0, len(to_add), 100):
            sp.playlist_add_items(sp_pl["id"], to_add[i : i + 100])

    print("✅  Server ➜ Spotify playlist sync finished – title‑centric dedupe in effect.\n")

# -------------------
# Main Function
# -------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="Transfer Spotify playlists to Subsonic.")
    parser.add_argument("--sync-starred", choices=['y', 'n'], help="Sync Subsonic 'starred' ➜ Spotify 'Liked Songs'?")
    parser.add_argument("--sync-playlists", choices=['y', 'n'], help="Sync Subsonic playlists ➜ Spotify?")
    parser.add_argument("--import-liked", choices=['y', 'n'], help="Import liked songs from Spotify?")
    parser.add_argument("--import-playlists", choices=['y', 'n'], help="Import playlists from Spotify?")
    parser.add_argument("--playlists", type=str, help="Comma-separated list of playlist names to migrate.")
    return parser.parse_args()

def run():
    args = parse_arguments()

    # Collect y/n inputs upfront
    sync_starred = args.sync_starred or input("Sync Subsonic 'starred' ➜ Spotify 'Liked Songs'? (y/n): ").strip().lower()
    sync_playlists = args.sync_playlists or input("Sync Subsonic playlists ➜ Spotify? (y/n): ").strip().lower()
    import_liked_songs = args.import_liked or input("Do you want to import liked songs from Spotify? (y/n): ").strip().lower()
    import_playlists = args.import_playlists or input("Do you want to import playlists from Spotify? (y/n): ").strip().lower()

    if sync_starred == 'y':
        sync_starred_to_spotify()

    if sync_playlists == 'y':
        sync_playlists_to_spotify()

    if import_liked_songs == 'y':
        sync_likes_and_playcounts()

    if import_playlists == 'y':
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
            return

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
                tn = item['track']['name']
                artists = ", ".join(a['name'] for a in item['track']['artists'])
                alb = item['track']['album']['name']
                sid = search_subsonic_song(tn, artists)
                if sid:
                    enrich_matched_song(sid)
                    ids.append(sid)
                else:
                    missing_albums[alb] = missing_albums.get(alb, 0) + 1
                    missing_songs[tn] = missing_songs.get(tn, 0) + 1

            img = fetch_spotify_playlist_image(pl['id'])
            if create_or_update_subsonic_playlist(name, ids, desc):
                print(f"Playlist '{name}' successfully transferred.")
                if img and set_navidrome_playlist_image(get_subsonic_playlist_id(name), img):
                    print(f"Image for '{name}' set successfully.")

        print("All playlists have been successfully transferred.")

        print("\nTop 15 albums with missing songs:")
        for alb, cnt in sorted(missing_albums.items(), key=lambda x: x[1], reverse=True)[:15]:
            print(f"  - {alb}: {cnt}")

        print("\nTop 10 missing songs:")
        for sn, cnt in sorted(missing_songs.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  - {sn}: {cnt}")

def main():
    global _lyrics_changed
    _lyrics_seen.clear()
    _lyrics_changed = False
    try:
        run()
    finally:
        if _lyrics_changed:
            try:
                request_scan(secrets)
                print("Navidrome scan requested for added lyrics.")
            except Exception:
                print("Lyrics added; scan request failed. Scan Navidrome manually.")


if __name__ == "__main__":
    main()