"""Plain-assert self-checks for the naviDJ length-trim and fuzzy-artist fixes.

Run:  python3 test_naviDJ.py
No framework, no fixtures -- matches this repo's minimal style.
"""

import json
import os
import configparser
import runpy
import subprocess
import sys
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from naviDJ import (
    _candidate_rows,
    _context_overlaps_explicit,
    _context_weight,
    _finalize_mix,
    _is_generated_playlist,
    _main_impl,
    _parse_picks,
    _semantic_bonuses,
    _trim_to_relevance,
    _update_playlist_on_server,
    extract_prompt_entities,
    extract_prompt_tracks,
    filter_library_by_metadata,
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
            patch("naviDJ.select_context_playlist", return_value=([], None))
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


# --- playlist-generation quality checks -----------------------------------


def _song(id, title, artist, album="Album", score=1.0, genres=None, year=None, starred=False):
    return {
        "id": id,
        "title": title,
        "artist": artist,
        "album": album,
        "genres": genres or [],
        "genre": (genres or [None])[0],
        "releaseYear": year,
        "starred": starred,
        "playCount": 0,
        "skipCount": 0,
        "lastPlayTime": 0,
        "_relevance_score": score,
    }


def test_generic_album_title_needs_quotes():
    """'biking music' must not request the album MUSIC; quoting it does."""
    ents = extract_prompt_entities("biking music", [], [], ["MUSIC", "Dune"])
    assert ents["albums"] == [], ents["albums"]
    ents = extract_prompt_entities('play "MUSIC" front to back', [], [], ["MUSIC"])
    assert ents["albums"] == ["MUSIC"], ents["albums"]


def test_longest_entity_match_wins():
    ents = extract_prompt_entities(
        "michael jackson off the wall", ["Michael Jackson"], [], ["Off the Wall", "The Wall"]
    )
    assert ents["albums"] == ["Off the Wall"], ents["albums"]


def test_rerecordings_collapse_as_variants():
    from naviDJ import _dedup_variants

    songs = [
        _song("1", "Jazz (We've Got)", "A Tribe Called Quest"),
        _song("2", "Jazz (We've Got) (Re-Recording)", "A Tribe Called Quest"),
        _song("3", "Jazz (We've Got) - Re-Recorded 2021", "A Tribe Called Quest"),
    ]
    assert len(_dedup_variants(songs)) == 1


def test_genre_match_is_word_bounded():
    ents = extract_prompt_entities("trap workout", [], ["Rap", "Trap"], [])
    assert ents["genres"] == ["Trap"], ents["genres"]


def test_negated_artist_is_excluded_not_requested():
    artists = ["Drake", "Kendrick Lamar"]
    ents = extract_prompt_entities("hip hop but no drake", artists, [], [])
    assert ents["artists"] == [] and ents["excluded"]["artists"] == ["Drake"], ents
    ents = extract_prompt_entities("no drake and some kendrick lamar", artists, [], [])
    assert ents["artists"] == ["Kendrick Lamar"], ents["artists"]
    assert ents["excluded"]["artists"] == ["Drake"], ents["excluded"]


def test_track_requests_need_a_clear_signal():
    songs = [
        _song("1", "Late Night", "Somebody"),
        _song("2", "Off the Wall", "Cover Band"),
        _song("3", "Off the Wall", "Michael Jackson"),
    ]
    assert extract_prompt_tracks("late night jazz", songs) == []
    assert [t["id"] for t in extract_prompt_tracks('"Late Night" then jazz', songs)] == ["1"]
    picked = extract_prompt_tracks(
        "michael jackson off the wall", songs, explicit_artists=["Michael Jackson"]
    )
    assert [t["id"] for t in picked] == ["3"], picked


def test_semantic_bonus_is_graded_by_similarity():
    songs = [_song(str(i), f"t{i}", "a") for i in range(3)]
    bonus = _semantic_bonuses([(0, 0.9), (1, 0.6), (2, 0.3)], songs)
    assert bonus["0"] > bonus["1"] > bonus["2"] > 0, bonus
    assert abs(bonus["0"] - 3.0) < 1e-9 and abs(bonus["2"] - 0.75) < 1e-9, bonus


def test_starred_alone_does_not_qualify_a_song():
    starred_only = _song("s", "Fav", "Someone", starred=True)
    vibe_match = _song("v", "Match", "Other")
    with redirect_stdout(StringIO()):
        pool = filter_library_by_metadata(
            [], [], [], [], [], [], [], [], [],
            all_songs=[starred_only, vibe_match],
            semantic_scores={"v": 1.0},
        )
    assert [s["id"] for s in pool] == ["v"], pool


def test_genre_scoring_ignores_case_and_credits_subgenres():
    exact = _song("e", "E", "A", genres=["jazz"])
    sub = _song("s", "S", "B", genres=["jazz fusion"])
    other = _song("o", "O", "C", genres=["rock"])
    with redirect_stdout(StringIO()):
        pool = filter_library_by_metadata(
            [], ["Jazz"], [], [], [], [], [], [], [], all_songs=[exact, sub, other]
        )
    scores = {s["id"]: s["_relevance_score"] for s in pool}
    assert set(scores) == {"e", "s"} and scores["e"] > scores["s"], scores


def test_finalize_keeps_caps_after_guarantee_and_fill():
    # Artist A dominates relevance; default-mode cap for 10 tracks is 2.
    cands = [_song(f"a{i}", f"A song {i}", "A", album=f"A{i}", score=10 - i * 0.1) for i in range(8)]
    cands += [_song(f"o{i}", f"Other {i}", f"Artist {i}", album=f"O{i}", score=1) for i in range(12)]
    picks = [{"id": f"a{i}", "title": ""} for i in range(8)] + [{"id": "o0", "title": ""}]
    with redirect_stdout(StringIO()):
        out = _finalize_mix(picks, cands, 10)
    by_id = {s["id"]: s for s in cands}
    assert len(out) == 10, len(out)
    assert sum(by_id[i["id"]]["artist"] == "A" for i in out) == 2, out


def test_finalize_album_cap_holds_in_anchor_mode():
    # Anchor artist may take 45%, but no album may exceed its 30% cap.
    cands = [_song(f"x{i}", f"X {i}", "X", album="One Album", score=5) for i in range(8)]
    cands += [_song(f"o{i}", f"Other {i}", f"Artist {i}", album=f"O{i}", score=1) for i in range(12)]
    picks = [{"id": f"x{i}", "title": ""} for i in range(8)]
    with redirect_stdout(StringIO()):
        out = _finalize_mix(picks, cands, 10, mode="anchor", explicit_artists=["X"])
    by_id = {s["id"]: s for s in cands}
    assert len(out) == 10, len(out)
    assert sum(by_id[i["id"]]["album"] == "One Album" for i in out) == 3, out


def test_guarantee_skips_songs_already_in_the_mix():
    # Two of the named artist's top songs are already picked; one more is
    # needed and must be a NEW song, not one of the two already present.
    cands = [_song(f"n{i}", f"Named {i}", "Named", album=f"N{i}", score=9 - i) for i in range(4)]
    cands += [_song(f"o{i}", f"Other {i}", f"Artist {i}", album=f"O{i}", score=1) for i in range(10)]
    picks = [{"id": "n0", "title": ""}, {"id": "n1", "title": ""}] + [
        {"id": f"o{i}", "title": ""} for i in range(8)
    ]
    with redirect_stdout(StringIO()):
        out = _finalize_mix(picks, cands, 10, mode="anchor", explicit_artists=["Named"])
    ids = {i["id"] for i in out}
    assert {"n0", "n1", "n2"} <= ids and len(out) == 10, out


def test_picks_parser_ignores_loose_numbers():
    assert _parse_picks('{"picks": [3, 1, 2]}') == [3, 1, 2]
    assert _parse_picks('Sure! "picks": [4, 5] hope that helps') == [4, 5]
    assert _parse_picks("I picked songs from 1985 and 1987, 12 in total.") is None


def test_candidate_rows_escape_metadata():
    rows = _candidate_rows([_song("1", "Bad\nTitle|5", "A")]).splitlines()
    assert len(rows) == 1 and json.loads(rows[0])[1] == "Bad\nTitle|5", rows


def test_context_weight_scales_with_overlap():
    ctx = [_song(str(i), f"t{i}", "Named" if i == 0 else "Other") for i in range(10)]
    full = _context_weight(ctx, 0.8)
    typical = _context_weight(ctx, 0.6)
    weak = _context_weight(ctx, 0.8, explicit_artists=["Named"])
    assert full == 1.0 and 0.5 < typical < 0.65 and 0.3 <= weak < 0.5, (full, typical, weak)


def test_generated_playlists_are_not_context():
    assert _is_generated_playlist("Road Trip", "naviDJ: road trip vibes", set())
    assert _is_generated_playlist("naviDJ Audit 1", "", set())
    assert _is_generated_playlist("Cooking", "", {"cooking"})
    assert not _is_generated_playlist("Cooking", "my own list", set())


def test_embedding_failure_returns_no_matches_and_cache_survives_growth():
    from embeddings import EmbeddingManager

    cwd = os.getcwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            em = EmbeddingManager(api_type="openai", model_name="test-model", base_url="http://x/v1", api_key="k")
            em.cache["kept"] = __import__("numpy").ones(3, dtype="float32")
            em.check_library_size(10)
            assert "kept" in em.cache
            with patch.object(em, "get_embedding", return_value=None):
                assert em.find_similar_scored("q", ["a", "b", "c"], 2) == []
                assert em.find_similar_indices("q", ["a", "b", "c"], 2) == []
        finally:
            os.chdir(cwd)


def test_llm_not_found_raises_config_error():
    import httpx
    import naviDJ
    from openai import NotFoundError

    err = NotFoundError(
        "404 page not found",
        response=httpx.Response(404, request=httpx.Request("POST", "http://x/v1/chat/completions")),
        body=None,
    )
    fake = Mock()
    fake.chat.completions.create.side_effect = err
    with patch.object(naviDJ, "client", fake), patch.object(naviDJ, "LLM_MODE", "provider"):
        try:
            naviDJ._llm_chat([{"role": "user", "content": "hi"}])
        except naviDJ.LLMConfigError as e:
            assert "Check the provider and model" in str(e)
        else:
            raise AssertionError("expected LLMConfigError")


def test_cli_help_accepts_legacy_mode_alias():
    script = os.path.join(os.path.dirname(__file__), "naviDJ.py")
    for mode in ("provider", "custom", "openai", "ollama"):
        # Help exits before configuring clients or touching real services.
        result = subprocess.run(
            [sys.executable, script, "--llm_mode", mode, "--help"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr


def test_library_stream_reports_nonzero_exit():
    import app

    class InlineThread:
        def __init__(self, target):
            self.target = target

        def start(self):
            self.target()

    for rc in (0, 7):
        process = Mock(stdout=StringIO("porter output\n"))
        process.poll.return_value = rc
        process.wait.return_value = rc
        with patch("app.Thread", InlineThread), \
                patch("app.subprocess.Popen", return_value=process):
            client = app.app.test_client()
            task = client.post("/run_library", json={
                "sync_starred": "n", "sync_playlists": "n",
                "import_liked": "n", "import_playlists": "n",
            }).get_json()
            output = client.get("/stream/" + task["task_id"]).get_data(as_text=True)
        assert "porter output" in output
        assert ("ERROR: Library Porter exited with code 7" in output) == (rc == 7)
        process.wait.assert_called_once()
        assert task["task_id"] not in app.output_queues


def test_spotify_cache_paths_match_from_another_directory():
    import app

    repo = os.path.dirname(os.path.abspath(__file__))
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_dict({"spotify": {"client_id": "id", "client_secret": "secret"}})
    oauth = Mock()
    oauth.get_cached_token.return_value = {"access_token": "test"}
    oauth.is_token_expired.return_value = False
    with TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            for path in (None, "tokens/spotify.json", os.path.join(tmp, "absolute.json")):
                if path is None:
                    cfg.remove_option("spotify", "cache_path")
                else:
                    cfg.set("spotify", "cache_path", path)
                expected = os.path.join(repo, path or ".cache-spotify")
                with patch("app.read_secrets", return_value=cfg), \
                        patch("app.SpotifyOAuth") as web_oauth:
                    app.get_spotify_oauth()
                    assert web_oauth.call_args.kwargs["cache_path"] == expected
                # Auth is lazy now: import must not trigger OAuth; authenticate_spotify does.
                with patch("configparser.ConfigParser", return_value=cfg), \
                        patch.object(cfg, "read"), \
                        patch("spotipy.oauth2.SpotifyOAuth", return_value=oauth) as cli_oauth, \
                        patch("spotipy.Spotify"), patch("builtins.input", side_effect=AssertionError("unexpected login")):
                    porter = runpy.run_path(os.path.join(repo, "portLibrary.py"))
                    assert cli_oauth.call_args is None
                    porter["authenticate_spotify"]()
                assert porter["SPOTIFY_CACHE_PATH"] == expected
                assert cli_oauth.call_args.kwargs["cache_path"] == expected
        finally:
            os.chdir(old_cwd)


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
        test_generic_album_title_needs_quotes,
        test_longest_entity_match_wins,
        test_rerecordings_collapse_as_variants,
        test_genre_match_is_word_bounded,
        test_negated_artist_is_excluded_not_requested,
        test_track_requests_need_a_clear_signal,
        test_semantic_bonus_is_graded_by_similarity,
        test_starred_alone_does_not_qualify_a_song,
        test_genre_scoring_ignores_case_and_credits_subgenres,
        test_finalize_keeps_caps_after_guarantee_and_fill,
        test_finalize_album_cap_holds_in_anchor_mode,
        test_guarantee_skips_songs_already_in_the_mix,
        test_picks_parser_ignores_loose_numbers,
        test_candidate_rows_escape_metadata,
        test_context_weight_scales_with_overlap,
        test_generated_playlists_are_not_context,
        test_embedding_failure_returns_no_matches_and_cache_survives_growth,
        test_llm_not_found_raises_config_error,
        test_cli_help_accepts_legacy_mode_alias,
        test_library_stream_reports_nonzero_exit,
        test_spotify_cache_paths_match_from_another_directory,
    ]:
        fn()
        print(f"PASS  {fn.__name__}")
    print("all self-checks passed")
