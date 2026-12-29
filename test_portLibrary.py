"""Pure/offline tests for Library Porter matching, dedupe and dry-run."""

import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock, patch

from spotipy.exceptions import SpotifyException

import test_music_processing as base


def load_porter():
    with patch("configparser.ConfigParser.read"), \
         patch("spotipy.oauth2.SpotifyOAuth"), \
         patch("spotipy.Spotify"):
        spec = importlib.util.spec_from_file_location(
            "porter_unit_under_test", Path(__file__).with_name("portLibrary.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def track_item(track_id, name, artists, duration_ms=200000, uri=None, item=None):
    tr = {
        "id": track_id, "name": name, "artists": [{"name": a} for a in artists],
        "duration_ms": duration_ms, "uri": uri or (f"spotify:track:{track_id}" if track_id else None),
        "type": "track", "is_local": not track_id,
    }
    obj = {"track": tr, "is_local": not track_id}
    if item:
        obj["item"] = tr
    return obj


class FakePlaylistSpotify:
    def __init__(self, items, ignore_positions=False, noop_delete=False,
                 fail_add=False):
        self.items = list(items)
        self.remove_calls = []
        self.add_calls = []
        self.ignore_positions = ignore_positions
        self.noop_delete = noop_delete
        self.fail_add = fail_add

    def playlist(self, playlist_id, fields=None):
        return {"snapshot_id": f"snap-{len(self.items)}"}

    def playlist_items(self, playlist_id, limit=100, offset=0):
        page = self.items[offset:offset + limit]
        return {
            "items": page, "total": len(self.items),
            "next": "next" if offset + limit < len(self.items) else None,
        }

    def playlist_remove_specific_occurrences_of_items(self, playlist_id, payload, snapshot_id=None):
        self.remove_calls.append(json.loads(json.dumps(payload)))
        if self.noop_delete:
            return {"snapshot_id": "fake"}
        if self.ignore_positions:
            uris = {entry["uri"] for entry in payload}
            self.items = [
                it for it in self.items
                if (it.get("track") or {}).get("uri") not in uris
            ]
            return {"snapshot_id": "fake"}
        positions = set()
        for entry in payload:
            assert entry.get("positions"), "omitting positions removes all copies"
            positions.update(entry["positions"])
        self.items = [it for i, it in enumerate(self.items) if i not in positions]
        return {"snapshot_id": "fake"}

    def playlist_remove_all_occurrences_of_items(self, playlist_id, uris, snapshot_id=None):
        uris = set(uris)
        self.items = [
            it for it in self.items
            if (it.get("track") or {}).get("uri") not in uris
        ]
        return {"snapshot_id": "fake"}

    def playlist_add_items(self, playlist_id, uris, position=None):
        if self.fail_add:
            raise AssertionError("add failed")
        self.add_calls.append((list(uris), position))
        new = []
        for uri in uris:
            tid = uri.split(":")[-1]
            new.append(track_item(tid, tid, ["Artist"]))
        if position is None:
            self.items.extend(new)
        else:
            for offset, it in enumerate(new):
                self.items.insert(position + offset, it)
        return {"snapshot_id": "fake"}


class PorterMatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.porter = load_porter()

    def test_remaster_suffixes_are_stripped_without_losing_real_years(self):
        p = self.porter
        self.assertEqual(p.clean_song_title("1979 - Remastered 2012"), "1979")
        self.assertEqual(p.clean_song_title("1999 - 2019 Remaster"), "1999")
        self.assertEqual(p.clean_song_title("Summer of 1969 - Remastered 2003"), "Summer of 1969")
        self.assertEqual(p.clean_song_title("Hey Jude - Remastered 2015"), "Hey Jude")
        self.assertEqual(p.clean_song_title("Song - Remastered 2011"), "Song")
        self.assertEqual(p.clean_song_title("Soft. Machine"), "Soft. Machine")
        self.assertEqual(p.clean_song_title("(Interlude)"), "(Interlude)")
        self.assertEqual(p.clean_song_title("Paranoid (2012 - Remaster)"), "Paranoid")
        self.assertEqual(p.clean_song_title("Headlines (Explicit Version)"), "Headlines")
        self.assertEqual(p.clean_song_title("Big Shot (with Travis Scott)"), "Big Shot")
        self.assertEqual(p.clean_song_title("Stayin' Alive (From \"Saturday Night Fever\" Soundtrack)"), "Stayin' Alive")

    def test_title_and_artist_matching_handles_formatting_variants(self):
        p = self.porter
        cases = [
            ("Hey Jude", "The Beatles", {"name": "Hey Jude - Remastered 2015", "artists": [{"name": "The Beatles"}]}, True),
            ("One Dance", "Drake", {"name": "One Dance", "artists": [{"name": "Drake"}, {"name": "Wizkid"}, {"name": "Kyla"}]}, True),
            ("EARFQUAKE", "Tyler, The Creator", {"name": "EARFQUAKE", "artists": [{"name": "Tyler, The Creator"}]}, True),
            ("Soft. Machine", "Soft. Machine", {"name": "Soft Machine", "artists": [{"name": "Soft. Machine"}]}, True),
            ("Big Shot", "Kendrick Lamar • Travis Scott", {"name": "Big Shot (with Travis Scott)", "artists": [{"name": "Kendrick Lamar"}, {"name": "Travis Scott"}]}, True),
            ("All Star", "Smash Mouth • Gregory D. Camp", {"name": "All Star", "artists": [{"name": "Smash Mouth"}]}, True),
            ("Song - Remastered 2011", "Artist", {"name": "Song", "artists": [{"name": "Artist"}]}, True),
            ("Song", "Artist", {"name": "Song - Live 2015", "artists": [{"name": "Artist"}]}, False),
            ("Song (Interlude)", "Artist", {"name": "Song", "artists": [{"name": "Artist"}]}, False),
        ]
        for title, artist, track, expected in cases:
            self.assertEqual(p._is_reasonable_spotify_match(title, artist, track), expected,
                             (title, artist, track["name"]))

    def test_version_tags_match_same_version_different_formatting(self):
        p = self.porter
        self.assertTrue(p._is_reasonable_spotify_match(
            "Song (Live)", "Artist",
            {"name": "Song - Live at Wembley", "artists": [{"name": "Artist"}]},
        ))
        self.assertTrue(p._is_reasonable_spotify_match(
            "Song - Remastered 2011", "Artist",
            {"name": "Song", "artists": [{"name": "Artist"}]},
        ))

    def test_duration_does_not_hard_reject(self):
        p = self.porter
        self.assertTrue(p._is_reasonable_spotify_match(
            "Song", "Artist",
            {"name": "Song", "artists": [{"name": "Artist"}], "duration_ms": 600000},
        ))

    def test_search_uses_limit_10_and_picks_best_candidate(self):
        p = self.porter
        calls = []

        class FakeSearch:
            def search(self, q, type, limit):
                calls.append((q, limit))
                return {"tracks": {"items": [
                    {"id": "wrong", "name": "Totally Different", "artists": [{"name": "Other"}],
                     "duration_ms": 1000, "uri": "spotify:track:wrong", "type": "track"},
                    {"id": "right", "name": "Hey Jude - Remastered 2015",
                     "artists": [{"name": "The Beatles"}], "duration_ms": 431000,
                     "uri": "spotify:track:right", "type": "track"},
                ]}}

        with patch.object(p, "get_spotify", return_value=FakeSearch()):
            found = p.search_spotify_track(
                "Hey Jude", "The Beatles", duration_ms=430000, preferred_ids={"right"}
            )
        self.assertEqual(found["id"], "right")
        self.assertEqual(calls[0][1], 10)
        self.assertIn('track:"Hey Jude"', calls[0][0])

    def test_fallback_query_runs_only_when_first_has_no_passing_result(self):
        p = self.porter
        queries = []

        class FakeSearch:
            def search(self, q, type, limit):
                queries.append(q)
                if len(queries) == 1:
                    return {"tracks": {"items": []}}
                return {"tracks": {"items": [
                    {"id": "right", "name": "Hey Jude", "artists": [{"name": "The Beatles"}],
                     "duration_ms": 431000, "uri": "spotify:track:right", "type": "track"}
                ]}}

        with patch.object(p, "get_spotify", return_value=FakeSearch()):
            found = p.search_spotify_track("Hey Jude", "The Beatles")
        self.assertEqual(found["id"], "right")
        self.assertEqual(len(queries), 2)

    def test_auth_error_is_fatal_not_no_match(self):
        p = self.porter

        class FakeSearch:
            def search(self, q, type, limit):
                raise SpotifyException(401, -1, "expired", reason="UNAUTHORIZED")

        with patch.object(p, "get_spotify", return_value=FakeSearch()):
            with self.assertRaises(p.PorterFatalError):
                p.search_spotify_track("Song", "Artist")

    def test_liked_recording_check_prevents_duplicate_cross_release(self):
        p = self.porter
        index = p.RecordingIndex([{
            "id": "old", "uri": "spotify:track:old", "name": "Song",
            "artists": ["Artist"], "duration_ms": 200000, "isrc": "US123",
        }])
        self.assertTrue(index.has({
            "id": "new", "uri": "spotify:track:new", "name": "Song - Remastered 2011",
            "artists": ["Artist"], "duration_ms": 200100, "isrc": "",
        }))
        self.assertFalse(index.has({
            "id": "other", "uri": "spotify:track:other", "name": "Different",
            "artists": ["Artist"], "duration_ms": 200000, "isrc": "",
        }))


class PorterPlaylistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.porter = load_porter()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.porter.JOURNAL_DIR = os.path.join(self.tmp.name, "journals")
        self.porter.REPORT_DIR = os.path.join(self.tmp.name, "reports")
        self.porter._sp = None

    def test_pagination_follows_next(self):
        p = self.porter

        class Fake:
            def current_user_playlists(self, limit=50, offset=0):
                pages = {
                    0: {"items": [{"id": "a"}], "next": "page2"},
                    1: {"items": [{"id": "b"}], "next": None},
                }
                return pages[offset]

        p._sp = Fake()
        self.assertEqual([x["id"] for x in p.get_all_user_playlists()], ["a", "b"])

    def test_parser_accepts_item_and_track_shapes(self):
        p = self.porter
        raw = [
            track_item("a", "Song A", ["Artist"], item=True),
            {"track": None, "item": None},
        ]
        parsed = p.parse_playlist_items(raw)
        self.assertEqual(parsed[0]["track"]["id"], "a")
        self.assertIsNone(parsed[1]["track"])

    def test_duplicate_planner_keeps_first_and_reports_local(self):
        p = self.porter
        parsed = p.parse_playlist_items([
            track_item("a", "A", ["Artist"]),
            track_item("b", "B", ["Artist"]),
            track_item("a", "A", ["Artist"]),
            track_item("a", "A", ["Artist"]),
            track_item("c", "C", ["Artist"]),
            {"track": {"id": None, "uri": "spotify:local:x", "name": "Local", "artists": [],
                       "duration_ms": 0, "is_local": True, "type": "track"}, "is_local": True},
            {"track": {"id": None, "uri": "spotify:local:x", "name": "Local", "artists": [],
                       "duration_ms": 0, "is_local": True, "type": "track"}, "is_local": True},
        ])
        plan = p.plan_duplicate_removals(parsed)
        self.assertEqual(plan["remove"], {"spotify:track:a": [2, 3]})
        self.assertEqual(len(plan["local_duplicates"]), 1)
        kept_uris = [e["track"]["uri"] for e in plan["keep"] if e["track"]]
        self.assertEqual(kept_uris, [
            "spotify:track:a", "spotify:track:b", "spotify:track:c",
            "spotify:local:x", "spotify:local:x",
        ])

    def test_duplicate_planner_dedupes_same_isrc_different_ids(self):
        p = self.porter
        item1 = track_item("a", "Song - Remastered 2011", ["Artist"])
        item1["track"]["external_ids"] = {"isrc": "US123"}
        item2 = track_item("b", "Song - Remastered 2011", ["Artist"])
        item2["track"]["external_ids"] = {"isrc": "US123"}
        parsed = p.parse_playlist_items([item1, item2])
        plan = p.plan_duplicate_removals(parsed)
        self.assertEqual(plan["remove"], {"spotify:track:b": [1]})
        self.assertEqual([e["track"]["id"] for e in plan["keep"]], ["a"])
        self.assertEqual(plan["suspects"], [])

    def test_subsonic_duplicate_planner_keeps_first_id_and_isrc(self):
        p = self.porter
        entries = [
            {"position": 0, "id": "1", "title": "A", "artist": "X", "duration_ms": 1000, "isrc": "US1"},
            {"position": 1, "id": "1", "title": "A", "artist": "X", "duration_ms": 1000, "isrc": "US1"},
            {"position": 2, "id": "2", "title": "A (Remastered 2020)", "artist": "X", "duration_ms": 1000, "isrc": "US1"},
            {"position": 3, "id": "3", "title": "B", "artist": "Y", "duration_ms": 1000, "isrc": "US2"},
        ]
        plan = p.plan_subsonic_duplicate_removals(entries)
        self.assertEqual(plan["remove_indexes"], [1, 2])
        self.assertEqual([e["id"] for e in plan["keep"]], ["1", "3"])

    def test_cleanup_positions_re_reads_and_preserves_order(self):
        p = self.porter
        items = [track_item("a", "A", ["Artist"]), track_item("b", "B", ["Artist"])]
        items += [track_item("a", "A", ["Artist"]) for _ in range(130)]
        items.append(track_item("c", "C", ["Artist"]))
        fake = FakePlaylistSpotify(items)
        p._sp = fake
        summary, after = p.cleanup_playlist_duplicates("pl", position_mode="positions")
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["after_duplicate_count"], 0)
        self.assertEqual(len(fake.remove_calls), 2)
        for call in fake.remove_calls:
            for entry in call:
                self.assertTrue(entry["positions"])
        self.assertEqual([e["track"]["id"] for e in after], ["a", "b", "c"])

    def test_matcher_rejects_wrong_versions_and_loose_artists(self):
        p = self.porter
        cases = [
            ("Song (David Guetta Remix)", "Artist", {"name": "Song (Tiesto Remix)", "artists": [{"name": "Artist"}]}, False),
            ("One Dance feat. Y (Live)", "Artist", {"name": "One Dance", "artists": [{"name": "Artist"}]}, False),
            ("One Dance feat. Y - Remix", "Artist", {"name": "One Dance", "artists": [{"name": "Artist"}]}, False),
            ("Live Forever", "Artist", {"name": "Live Forever - Live at Knebworth", "artists": [{"name": "Artist"}]}, False),
            ("Anti-Hero (Live)", "Artist", {"name": "Anti-Social (Live)", "artists": [{"name": "Artist"}]}, False),
            ("Interlude Pt. 1", "Artist", {"name": "Interlude Pt. 2", "artists": [{"name": "Artist"}]}, False),
            ("6 Ft Under", "Artist", {"name": "6", "artists": [{"name": "Artist"}]}, False),
            ("Song", "!!!", {"name": "Song", "artists": [{"name": "Anyone"}]}, False),
            ("Song", "Earth, Wind & Fire", {"name": "Song", "artists": [{"name": "Fire"}]}, False),
        ]
        for title, artist, track, expected in cases:
            self.assertEqual(
                p._is_reasonable_spotify_match(title, artist, track), expected,
                (title, artist, track["name"], track["artists"]),
            )

    def test_oauth_error_is_fatal(self):
        p = self.porter
        from spotipy.oauth2 import SpotifyOauthError

        class FakeSearch:
            def search(self, q, type, limit):
                raise SpotifyOauthError("invalid_grant")

        with patch.object(p, "get_spotify", return_value=FakeSearch()):
            with self.assertRaises(p.PorterFatalError):
                p.search_spotify_track("Song", "Artist")

    def test_cleanup_reinsert_mode_uses_journal_and_preserves_order(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("b", "B", ["Artist"]),
            track_item("a", "A", ["Artist"]),
            track_item("c", "C", ["Artist"]),
            track_item("a", "A", ["Artist"]),
        ])
        p._sp = fake
        summary, after = p.cleanup_playlist_duplicates("pl", position_mode="reinsert")
        self.assertTrue(summary["verified"])
        self.assertEqual([e["track"]["id"] for e in after], ["a", "b", "c"])
        self.assertTrue(os.listdir(self.porter.JOURNAL_DIR))

    def test_ignored_positions_restores_track_and_aborts(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("b", "B", ["Artist"]),
            track_item("a", "A", ["Artist"]),
            track_item("c", "C", ["Artist"]),
        ], ignore_positions=True)
        p._sp = fake
        with self.assertRaises(p.PorterFatalError) as ctx:
            p.cleanup_playlist_duplicates("pl", position_mode="positions")
        self.assertIn("journal", str(ctx.exception))
        self.assertEqual([e["track"]["id"] for e in fake.items], ["a", "b", "c"])
        self.assertTrue(os.listdir(p.JOURNAL_DIR))

    def test_journal_write_failure_aborts_before_delete(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("a", "A", ["Artist"]),
        ])
        p._sp = fake
        blocker = os.path.join(self.tmp.name, "not-a-dir")
        Path(blocker).write_text("x")
        p.JOURNAL_DIR = blocker
        with self.assertRaises(p.PorterFatalError):
            p.cleanup_playlist_duplicates("pl", position_mode="positions")
        self.assertEqual(fake.remove_calls, [])

    def test_noop_delete_aborts_with_progress_guard(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("a", "A", ["Artist"]),
        ], noop_delete=True)
        p._sp = fake
        with self.assertRaises(p.PorterFatalError):
            p.cleanup_playlist_duplicates("pl", position_mode="positions")
        self.assertEqual(len(fake.remove_calls), 1)

    def test_restore_failure_aborts_with_journal_path(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("b", "B", ["Artist"]),
            track_item("a", "A", ["Artist"]),
        ], ignore_positions=True, fail_add=True)
        p._sp = fake
        with self.assertRaises(p.PorterFatalError) as ctx:
            p.cleanup_playlist_duplicates("pl", position_mode="positions")
        self.assertIn("journal", str(ctx.exception))

    def test_report_only_mode_makes_no_writes(self):
        p = self.porter
        fake = FakePlaylistSpotify([
            track_item("a", "A", ["Artist"]),
            track_item("a", "A", ["Artist"]),
        ])
        p._sp = fake
        summary, keep = p.cleanup_playlist_duplicates("pl", position_mode="report")
        self.assertTrue(summary["report_only"])
        self.assertEqual(summary["would_remove"], 1)
        self.assertEqual(fake.remove_calls, [])
        self.assertEqual(len(keep), 1)

    def test_sync_playlists_dry_run_never_writes(self):
        p = self.porter

        class DryFake:
            def me(self):
                return {"id": "me"}

            def current_user_playlists(self, limit=50, offset=0):
                return {"items": [
                    {"id": "pl1", "name": "Mix", "owner": {"id": "me"}, "collaborative": False},
                ], "next": None}

            def playlist_items(self, playlist_id, limit=100, offset=0):
                return {"items": [
                    track_item("a", "A", ["Artist"]),
                    track_item("a", "A", ["Artist"]),
                ][offset:offset + limit], "next": None}

            def search(self, q, type, limit):
                return {"tracks": {"items": [
                    {"id": "b", "name": "B", "artists": [{"name": "Artist"}],
                     "duration_ms": 200000, "uri": "spotify:track:b", "type": "track"}
                ]}}

            def __getattr__(self, name):
                if name.startswith("playlist_") or name in ("user_playlist_create",):
                    raise AssertionError(f"dry-run called write API {name}")
                raise AttributeError(name)

        p._sp = DryFake()
        root = ET.fromstring(
            '<subsonic-response status="ok"><playlists>'
            '<playlist name="Mix" id="nd1"/>'
            '<playlist name="Daily Mix" id="nd2"/>'
            '<playlist name="naviDJ" id="nd3"/>'
            '</playlists></subsonic-response>'
        )
        get_resp = Mock(content=b"")
        pl_root = ET.fromstring(
            '<subsonic-response status="ok"><playlist>'
            '<entry id="s1" title="A" artist="Artist" duration="200"/>'
            '<entry id="s2" title="B" artist="Artist" duration="200"/>'
            '</playlist></subsonic-response>'
        )
        with patch.object(p, "_check_subsonic_response", side_effect=[root, pl_root, pl_root]):
            with patch("requests.get", return_value=get_resp):
                report = p.sync_playlists_to_spotify(dry_run=True)
        entry = report["playlists"][0]
        self.assertEqual(entry["cleanup"]["would_remove"], 1)
        self.assertEqual(entry["would_add"], 1)
        self.assertTrue(report["dry_run"])
        skipped = {e["name"]: e.get("skipped") for e in report["playlists"][1:]}
        self.assertEqual(skipped, {"Daily Mix": "local-only playlist", "naviDJ": "local-only playlist"})

    def test_subsonic_unique_ids(self):
        p = self.porter
        self.assertEqual(p.unique_ids(["a", "b", "a", None, "b", "c"]), ["a", "b", "c"])

    def test_report_is_private(self):
        p = self.porter
        path = p.write_run_report({"ok": True})
        self.assertIsNotNone(path)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.porter.REPORT_DIR).st_mode), 0o700)
        self.assertEqual(json.loads(Path(path).read_text()), {"ok": True})


if __name__ == "__main__":
    unittest.main()
