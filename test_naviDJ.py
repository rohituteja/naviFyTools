"""Plain-assert self-checks for the naviDJ length-trim and fuzzy-artist fixes.

Run:  ./pipenv/bin/python test_naviDJ.py
No framework, no fixtures -- matches this repo's minimal style.
"""

import os
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from naviDJ import (
    _main_impl,
    extract_prompt_entities,
    _trim_to_relevance,
    _context_overlaps_explicit,
    _update_playlist_on_server,
)


def test_fuzzy_matches_typod_artist_only():
    """Typo'd artist name fuzzy-matches the real one, not an unrelated decoy."""
    artists = ["Michael Jackson", "Janet Jackson"]
    ents = extract_prompt_entities("micheal jackson mix", artists, [], [])
    assert ents["artists"] == ["Michael Jackson"], ents["artists"]


def test_vibe_only_prompt_finds_no_artist():
    """No artist named in the prompt -> fuzzy path must not false-positive."""
    artists = ["Michael Jackson", "Janet Jackson", "Daft Punk"]
    ents = extract_prompt_entities("funky groovy", artists, [], [])
    assert ents["artists"] == [], ents["artists"]


def test_correct_spelling_uses_exact_path():
    """Correctly spelled artist uses exact/partial match; fuzzy never fires."""
    artists = ["Logic", "Childish Gambino", "Janet Jackson"]
    ents = extract_prompt_entities("logic and gambino", artists, [], [])
    assert ents["artists"] == ["Logic"], ents["artists"]


def test_trim_keeps_highest_relevance():
    """Trimming an oversized playlist keeps the highest-scoring picks."""
    filtered = [
        {"id": "a", "title": "A", "_relevance_score": 1},
        {"id": "b", "title": "B", "_relevance_score": 9},
        {"id": "c", "title": "C", "_relevance_score": 5},
        {"id": "d", "title": "D", "_relevance_score": 7},
        {"id": "e", "title": "E", "_relevance_score": 3},
    ]
    picks = [{"id": s["id"], "title": s["title"]} for s in filtered]  # 5 picks
    trimmed = _trim_to_relevance(picks, filtered, 3)
    assert [p["id"] for p in trimmed] == ["b", "d", "c"], trimmed


def test_trim_noop_and_missing_score():
    """Already at/under min_songs is a no-op; unknown id defaults to score 0."""
    filtered = [{"id": "a", "_relevance_score": 5}]
    picks = [{"id": "a", "title": "A"}, {"id": "ghost", "title": "G"}]
    assert _trim_to_relevance(list(picks), filtered, 5) == picks  # no-op
    assert _trim_to_relevance(list(picks), filtered, 1) == [{"id": "a", "title": "A"}]


def test_context_discarded_when_no_explicit_artist_overlap():
    """A context playlist sharing none of the requested artists gets discarded."""
    context = [
        {"artist": "The Strokes"},
        {"artist": "Djo"},
        {"artist": "The Voidz & Julian Casablancas"},
    ]
    assert not _context_overlaps_explicit(context, ["Michael Jackson"])


def test_context_kept_when_explicit_artist_present():
    """Overlap (even from a multi-artist credit) keeps the context playlist."""
    context = [
        {"artist": "The Strokes"},
        {"artist": "Michael Jackson & Paul McCartney"},
    ]
    assert _context_overlaps_explicit(context, ["Michael Jackson"])


def _mock_subsonic_response(body):
    response = Mock()
    response.raise_for_status.return_value = None
    response.content = body.encode()
    return response


def test_upload_rejects_subsonic_failure_response():
    namespace = "http://subsonic.org/restapi"
    responses = [
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"><playlists/></subsonic-response>'
        ),
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="failed"><error code="10" message="failed"/></subsonic-response>'
        ),
    ]
    with patch("naviDJ.requests.get", side_effect=responses) as get:
        with redirect_stdout(StringIO()):
            assert not _update_playlist_on_server(
                "test playlist", ["song-1"], "test"
            )
        assert get.call_count == 2


def test_upload_accepts_successful_subsonic_responses():
    namespace = "http://subsonic.org/restapi"
    responses = [
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"><playlists/></subsonic-response>'
        ),
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"><playlist id="playlist-1"/></subsonic-response>'
        ),
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"/>'
        ),
    ]
    with patch("naviDJ.requests.get", side_effect=responses) as get:
        assert _update_playlist_on_server("test playlist", ["song-1"], "test")
        assert get.call_count == 3


def test_upload_failure_exits_nonzero():
    song = {
        "id": "song-1",
        "title": "Test track",
        "artist": "Test artist",
        "album": "Test album",
        "_relevance_score": 1,
    }
    args = SimpleNamespace(
        playlist_name="test playlist",
        prompt="ambient mood",
        min_songs=1,
        chunk_size=500,
    )
    with ExitStack() as stack:
        stack.enter_context(
            patch("naviDJ.fetch_all_subsonic_songs", return_value=[song])
        )
        stack.enter_context(patch("naviDJ.fetch_all_artists", return_value=[]))
        stack.enter_context(patch("naviDJ.fetch_all_genres", return_value=[]))
        stack.enter_context(
            patch(
                "naviDJ.select_focus_metadata_single_call",
                return_value={"artists": [], "genres": [], "albums": []},
            )
        )
        stack.enter_context(patch("naviDJ.fetch_all_playlists", return_value=[]))
        stack.enter_context(
            patch("naviDJ.select_context_playlist_songs", return_value=[])
        )
        stack.enter_context(
            patch("naviDJ.filter_library_by_metadata", return_value=[song])
        )
        stack.enter_context(
            patch(
                "naviDJ.generate_playlist_chunked",
                return_value=[{"id": "song-1", "title": "Test track"}],
            )
        )
        stack.enter_context(patch("naviDJ._song_genres", return_value=[]))
        stack.enter_context(patch("naviDJ._update_playlist_on_server", return_value=False))

        with redirect_stdout(StringIO()):
            try:
                _main_impl(args)
            except SystemExit as exc:
                assert exc.code == 1
            else:
                raise AssertionError("upload failure should exit nonzero")


def test_description_failure_still_counts_as_upload_success():
    namespace = "http://subsonic.org/restapi"
    responses = [
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"><playlists/></subsonic-response>'
        ),
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="ok"><playlist id="playlist-1"/></subsonic-response>'
        ),
        _mock_subsonic_response(
            f'<subsonic-response xmlns="{namespace}" status="failed"><error code="0" message="failed"/></subsonic-response>'
        ),
    ]
    with patch("naviDJ.requests.get", side_effect=responses) as get:
        with redirect_stdout(StringIO()):
            assert _update_playlist_on_server("test playlist", ["song-1"], "test")
        assert get.call_count == 3


def _spotify_oauth_with_cache(cache_path):
    from spotipy.oauth2 import SpotifyOAuth

    return SpotifyOAuth(
        client_id="id",
        client_secret="secret",
        redirect_uri="http://localhost/callback",
        cache_path=cache_path,
    )


def test_spotify_logout_removes_cached_token():
    import app

    with TemporaryDirectory() as tmp:
        cache_path = os.path.join(tmp, ".cache-spotify")
        with open(cache_path, "w") as f:
            f.write("{}")
        oauth = _spotify_oauth_with_cache(cache_path)
        with patch("app.get_spotify_oauth", return_value=oauth):
            response = app.app.test_client().post("/spotify/logout")
        assert response.status_code == 200
        assert not os.path.exists(cache_path)


def test_invalid_grant_refresh_removes_cached_token():
    import app

    with TemporaryDirectory() as tmp:
        cache_path = os.path.join(tmp, ".cache-spotify")
        with open(cache_path, "w") as f:
            f.write("{}")
        oauth = _spotify_oauth_with_cache(cache_path)
        expired = {"refresh_token": "r", "expires_at": 0}
        with patch.object(oauth, "get_cached_token", return_value=expired), \
                patch.object(oauth, "is_token_expired", return_value=True), \
                patch.object(oauth, "refresh_access_token",
                             side_effect=Exception("invalid_grant")):
            assert app.get_valid_token(oauth) is None
        assert not os.path.exists(cache_path)


if __name__ == "__main__":
    for fn in [
        test_fuzzy_matches_typod_artist_only,
        test_vibe_only_prompt_finds_no_artist,
        test_correct_spelling_uses_exact_path,
        test_trim_keeps_highest_relevance,
        test_trim_noop_and_missing_score,
        test_context_discarded_when_no_explicit_artist_overlap,
        test_context_kept_when_explicit_artist_present,
        test_upload_rejects_subsonic_failure_response,
        test_upload_accepts_successful_subsonic_responses,
        test_upload_failure_exits_nonzero,
        test_description_failure_still_counts_as_upload_success,
        test_spotify_logout_removes_cached_token,
        test_invalid_grant_refresh_removes_cached_token,
    ]:
        fn()
        print(f"PASS  {fn.__name__}")
    print("all self-checks passed")
