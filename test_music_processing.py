"""Generated audio and mocked APIs only. Run: python -m unittest -v test_music_processing"""

import base64
import configparser
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, patch
import xml.etree.ElementTree as ET

from mutagen.flac import FLAC, Picture
from mutagen.aiff import AIFF
from mutagen.id3 import TALB, TPE1, TPE2
from mutagen.oggopus import OggOpus
from PIL import Image
import requests

import music_processing as music
import export_rockbox

# These production modules read configuration at import time. Keep tests isolated.
with patch("configparser.ConfigParser.read"):
    import portGenres

REAL_APPLY_GENRES = music.apply_genres


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def response(status=200, data=None, headers=None):
    result = Mock(status_code=status, headers=headers or {})
    result.json.return_value = data
    if status >= 400:
        result.raise_for_status.side_effect = requests.HTTPError("mock HTTP error")
    return result


LYRICS = {"duration": 3, "plainLyrics": "Test words\nSecond line", "syncedLyrics": "[00:00.00]Test words"}


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install ffmpeg/ffprobe for integration tests")
class AudioFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory(prefix="navify-fixture-")
        cls.sample = Path(cls.fixture.name) / "sample.flac"
        music.run_audio([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-ar", "96000", "-sample_fmt", "s32", "-c:a", "flac",
            "-metadata", "title=Song", "-metadata", "artist=Artist", "-metadata", "album=Album",
            "-metadata", "album_artist=Album Artist", "-metadata", "track=1/10",
            "-metadata", "date=2025", "-metadata", "comment=Keep this", str(cls.sample),
        ])
        image = io.BytesIO()
        Image.new("RGB", (640, 480), "#2374ab").save(image, "JPEG", progressive=True)
        picture = Picture()
        picture.type, picture.mime, picture.data = 3, "image/jpeg", image.getvalue()
        picture.width, picture.height = 640, 480
        audio = FLAC(cls.sample)
        audio.add_picture(picture)
        audio.save()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="navify-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.sample = self.source / "sample.flac"
        shutil.copy2(self.sample_fixture(), self.sample)
        self.library = self.root / "library"
        self.library.mkdir()
        self.output = self.root / "opus"
        self.config = configparser.ConfigParser(interpolation=None)
        self.config.read_dict({
            "music_directory": {"music_dir": str(self.library)},
            "navidrome": {"music_folder": str(self.root)},
            "lyrics": {"enabled": "false"},
            "subsonic": {"base_url": "https://example.invalid/rest", "user": "test", "password": "test"},
        })
        self.messages = []
        # Genre enrichment is the production default; keep unrelated tests offline.
        # Genre-specific tests restore REAL_APPLY_GENRES explicitly.
        self.genres_patch = patch.object(music, "apply_genres", return_value=False)
        self.genres_patch.start()
        self.addCleanup(self.genres_patch.stop)
        # Fail any accidental real network request.
        self.network = patch("requests.get", side_effect=AssertionError("Unmocked network request"))
        self.network.start()
        self.addCleanup(self.network.stop)

    @classmethod
    def sample_fixture(cls):
        return cls.sample

    def target(self):
        return self.library / "Album Artist - Album" / "01 - Song.flac"

    def import_sample(self, **kwargs):
        return music.import_track(self.sample, self.library, log=self.messages.append, **kwargs)

    def client(self, data=LYRICS):
        return types.SimpleNamespace(lookup=Mock(return_value=data))


class AudioTests(AudioFixture):
    def test_import_twice_skips_the_library_layout(self):
        self.assertEqual(self.import_sample(), "imported")
        before = self.target().read_bytes()
        self.assertEqual(self.import_sample(), "skipped")
        self.assertEqual(self.target().read_bytes(), before)
        self.assertEqual(list(self.library.rglob("*.flac")), [self.target()])

    def test_relative_name_uses_one_flat_layout_with_track_and_disc_prefixes(self):
        track = music.inspect_audio(self.sample)
        self.assertEqual(track.relative_name(".opus"), ("Album Artist - Album", "01 - Song.opus"))
        track.tags["disc"] = "2/2"
        self.assertEqual(track.relative_name(".flac"), ("Album Artist - Album", "2-01 - Song.flac"))
        track.tags.clear()
        self.assertEqual(track.relative_name(".flac"), ("Album Artist - Album", "Song.flac"))

    def test_lossless_import_is_byte_identical_and_keeps_full_size_artwork(self):
        before = digest(self.sample)
        self.assertEqual(self.import_sample(), "imported")
        self.assertEqual(digest(self.sample), before)
        self.assertEqual(digest(self.target()), before)
        with Image.open(self.target().parent / "cover.jpg") as image:
            self.assertEqual(image.size, (640, 480))
        self.assertEqual(FLAC(self.target()).pictures[0].data, FLAC(self.sample).pictures[0].data)
        audio = FLAC(self.target())
        self.assertEqual((audio.info.sample_rate, audio.info.bits_per_sample), (96000, 24))

    def test_import_never_replaces_existing_file_or_cover(self):
        self.import_sample()
        self.target().write_bytes(b"existing destination")
        cover = self.target().parent / "cover.jpg"
        cover.write_bytes(b"existing cover")
        self.assertEqual(self.import_sample(), "skipped")
        self.assertEqual(self.target().read_bytes(), b"existing destination")
        self.assertEqual(cover.read_bytes(), b"existing cover")

    def test_other_common_lossless_formats(self):
        for suffix, codec in ((".m4a", "alac"), (".wav", "pcm_s24le"), (".aiff", "pcm_s24be"),
                              (".wv", "wavpack"), (".tta", "tta")):
            with self.subTest(suffix=suffix):
                source = self.source / ("sample" + suffix)
                music.run_audio(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.sample), "-vn",
                                 "-map_metadata", "0", "-c:a", codec, str(source)])
                if suffix == ".aiff":
                    # AIFF native NAME/AUTH lacks album/album-artist. Real tagged
                    # AIFF files use ID3, which FFmpeg's AIFF muxer doesn't write.
                    audio = AIFF(source)
                    audio.add_tags()
                    audio.tags.add(TPE1(encoding=3, text=["Artist"]))
                    audio.tags.add(TALB(encoding=3, text=["Album"]))
                    audio.tags.add(TPE2(encoding=3, text=["Album Artist"]))
                    audio.save()
                info = music.inspect_audio(source, decode=True)
                self.assertEqual((info.title, info.artist, info.album), ("Song", "Artist", "Album"))
                self.assertEqual(music.import_track(source, self.library), "imported")

    def test_rejects_lossy_even_with_lossless_extension(self):
        lossy = self.source / "lossy.m4a"
        music.run_audio(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.sample), "-vn",
                         "-c:a", "aac", str(lossy)])
        with self.assertRaisesRegex(ValueError, "not lossless"):
            music.import_track(lossy, self.library)
        renamed = lossy.with_suffix(".flac")
        lossy.rename(renamed)
        with self.assertRaisesRegex(ValueError, "not lossless"):
            music.import_track(renamed, self.library)
        self.assertEqual(list(self.library.iterdir()), [])

    def test_rejects_hybrid_wavpack_header(self):
        wavpack = self.source / "sample.wv"
        music.run_audio(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.sample), "-vn",
                         "-c:a", "wavpack", str(wavpack)])
        data = bytearray(wavpack.read_bytes())
        data[24] |= 8
        wavpack.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Hybrid/lossy"):
            music.inspect_audio(wavpack)

    def test_rejects_missing_tags_and_corrupt_audio(self):
        audio = FLAC(self.sample)
        del audio["album"]
        audio.save()
        with self.assertRaisesRegex(ValueError, "Missing album"):
            self.import_sample()
        self.sample.write_bytes(b"not audio")
        with self.assertRaises(ValueError):
            self.import_sample()

    def test_rejects_truncated_file_during_full_decode(self):
        data = self.sample.read_bytes()
        self.assertGreater(len(data), 40000)
        for cut in (len(data) // 2, len(data) - 20000):
            with self.subTest(cut=cut):
                self.sample.write_bytes(data[:cut])
                with self.assertRaises(ValueError):
                    self.import_sample()
                self.assertEqual(list(self.library.iterdir()), [])

    def test_full_files_pass_sample_count_validation_including_aiff(self):
        aiff = self.sample.with_suffix(".aiff")
        music.run_audio(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.sample), "-vn",
                         "-map_metadata", "0", "-c:a", "pcm_s24be", str(aiff)])
        audio = AIFF(aiff)
        audio.add_tags()
        audio.tags.add(TPE1(encoding=3, text=["Artist"]))
        audio.tags.add(TALB(encoding=3, text=["Album"]))
        audio.save()
        for path in (self.sample, aiff):
            with self.subTest(suffix=path.suffix):
                self.assertEqual(music.inspect_audio(path, decode=True).duration, 3)

    def test_decode_without_sample_count_is_rejected(self):
        real_run = music.run_audio
        def run(args, **kwargs):
            result = real_run(args, **kwargs)
            if args[0] == "ffmpeg":
                result.stderr = b"no sample count"
            return result
        with patch.object(music, "run_audio", side_effect=run):
            with self.assertRaisesRegex(ValueError, "sample count"):
                music.inspect_audio(self.sample, decode=True)

    def test_decoded_sample_count_tolerance_boundary(self):
        real_run = music.run_audio
        minimum = 3 * 96000 - 96000 // 1000
        for count in (minimum, minimum - 1):
            with self.subTest(count=count):
                def run(args, **kwargs):
                    result = real_run(args, **kwargs)
                    if args[0] == "ffmpeg":
                        result.stderr = f"Number of samples: {count}".encode()
                    return result
                with patch.object(music, "run_audio", side_effect=run):
                    if count == minimum:
                        music.inspect_audio(self.sample, decode=True)
                    else:
                        with self.assertRaisesRegex(ValueError, "incomplete"):
                            music.inspect_audio(self.sample, decode=True)

    def test_paths_are_sanitized_and_escaped_symlink_is_rejected(self):
        audio = FLAC(self.sample)
        audio["title"], audio["album"] = ["../../Bad:Title"], ["CON"]
        audio.save()
        self.assertEqual(self.import_sample(), "imported")
        self.assertTrue(next(self.library.rglob("*.flac")).resolve().is_relative_to(self.library.resolve()))
        outside = self.root / "outside"
        outside.mkdir()
        with self.assertRaises(ValueError):
            music.local_song_path(self.library, "../source/sample.flac")
        try:
            (self.library / "Escape").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlinks unavailable")
        with self.assertRaises(ValueError):
            music.destination(self.library, ("Escape", "file.flac"))

    def test_publish_is_no_clobber_and_cleans_temporary_files(self):
        target = self.library / "file.flac"
        self.assertTrue(music.publish(self.sample, target))
        before = digest(target)
        self.assertFalse(music.publish(self.sample, target))
        with patch("music_processing.os.link", side_effect=OSError("unsupported filesystem")):
            with self.assertRaises(OSError):
                music.publish(self.sample, self.library / "other.flac")
        self.assertEqual(digest(target), before)
        self.assertEqual([p.name for p in self.library.iterdir()], ["file.flac"])

    def test_music_dir_is_required_and_must_be_existing_absolute_path(self):
        for value in ("", "relative", str(self.root / "missing"), "/"):
            self.config["music_directory"]["music_dir"] = value
            with self.assertRaises(ValueError):
                music.music_root(self.config)

    def test_music_dir_must_be_inside_existing_non_root_music_folder(self):
        self.config["navidrome"]["music_folder"] = str(self.library)
        self.assertEqual(music.music_root(self.config), self.library.resolve())
        self.config["music_directory"]["music_dir"] = str(self.source)
        with self.assertRaisesRegex(ValueError, "inside"):
            music.music_root(self.config)
        self.config["music_directory"]["music_dir"] = str(self.library)
        for folder in ("", "relative", str(self.root / "missing"), "/"):
            with self.subTest(folder=folder):
                self.config["navidrome"]["music_folder"] = folder
                with self.assertRaises(ValueError):
                    music.music_root(self.config)
        self.config.remove_section("navidrome")
        with self.assertRaises(ValueError):
            music.music_root(self.config)

    def test_music_dir_resolved_symlink_cannot_escape_music_folder(self):
        self.config["navidrome"]["music_folder"] = str(self.library)
        link = self.library / "escape"
        link.symlink_to(self.source, target_is_directory=True)
        self.config["music_directory"]["music_dir"] = str(link)
        with self.assertRaisesRegex(ValueError, "inside"):
            music.music_root(self.config)

    def test_porter_lyrics_never_touch_master(self):
        before_bytes = self.sample.read_bytes()
        before = self.sample.stat()
        self.assertTrue(music.enrich_lyrics(self.sample, client=self.client()))
        after = self.sample.stat()
        self.assertEqual(self.sample.read_bytes(), before_bytes)
        for field in ("st_ino", "st_uid", "st_gid", "st_mode", "st_mtime_ns"):
            self.assertEqual(getattr(after, field), getattr(before, field), field)
        self.assertEqual(self.sample.with_suffix(".lrc").read_text(), LYRICS["syncedLyrics"])
        self.assertNotIn("lyrics", FLAC(self.sample))

    def test_adds_timed_sidecar_and_plain_embedded_lyrics_without_reencoding(self):
        audio_before = self.decoded_digest(self.sample)
        self.assertTrue(music.enrich_lyrics(self.sample, embed=True, client=self.client()))
        self.assertEqual(self.sample.with_suffix(".lrc").read_text(), LYRICS["syncedLyrics"])
        self.assertEqual(FLAC(self.sample)["lyrics"], [LYRICS["plainLyrics"]])
        self.assertEqual(self.decoded_digest(self.sample), audio_before)
        self.assertEqual(FLAC(self.sample).pictures[0].data, FLAC(self.sample_fixture()).pictures[0].data)

    def decoded_digest(self, path):
        return music.run_audio(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                "-map", "0:a:0", "-f", "md5", "-"]).stdout

    def test_plain_fallback_and_preserve_existing_lyrics(self):
        data = {**LYRICS, "syncedLyrics": None}
        client = self.client(data)
        self.assertTrue(music.enrich_lyrics(self.sample, embed=True, client=client))
        self.assertEqual(self.sample.with_suffix(".txt").read_text(), data["plainLyrics"])
        before = digest(self.sample)
        self.assertFalse(music.enrich_lyrics(self.sample, client=client))
        self.assertEqual(client.lookup.call_count, 1)
        self.assertEqual(digest(self.sample), before)

    def test_preserve_existing_sidecar_without_fetching(self):
        self.sample.with_suffix(".lrc").write_text("owner lyrics")
        client = self.client()
        self.assertFalse(music.enrich_lyrics(self.sample, client=client))
        client.lookup.assert_not_called()
        self.assertEqual(self.sample.with_suffix(".lrc").read_text(), "owner lyrics")

    def test_missing_lyrics_and_network_failures_are_nonfatal(self):
        before = digest(self.sample)
        for client in (self.client(None), types.SimpleNamespace(lookup=Mock(side_effect=requests.Timeout))):
            self.assertFalse(music.enrich_lyrics(self.sample, client=client, log=self.messages.append))
        self.assertEqual(digest(self.sample), before)

    def test_failed_tag_write_preserves_master_and_saves_sidecar(self):
        before = digest(self.sample)
        def bad_save(audio, text):
            Path(audio.filename).write_bytes(b"bad write")
            raise OSError("read-only")
        with patch("music_processing.set_plain_lyrics", side_effect=bad_save):
            self.assertTrue(music.enrich_lyrics(self.sample, embed=True, client=self.client(), log=self.messages.append))
        self.assertEqual(digest(self.sample), before)
        self.assertTrue(self.sample.with_suffix(".lrc").exists())
        self.assertFalse(list(self.source.glob(".navify-*")))

    def test_import_copies_fetched_sidecars_to_final_basename(self):
        with patch.object(music.lyrics_client, "lookup", return_value=LYRICS):
            self.assertEqual(self.import_sample(lyrics=True), "imported")
        self.assertEqual(self.target().with_suffix(".lrc").read_text(), LYRICS["syncedLyrics"])
        self.assertEqual(FLAC(self.target())["lyrics"], [LYRICS["plainLyrics"]])
        self.assertNotIn("lyrics", FLAC(self.sample))

    def musicbrainz(self, genres):
        import portGenres
        return [patch.object(music, "apply_genres", REAL_APPLY_GENRES),
                patch.object(music, "official_genres", return_value=set()),
                patch.object(portGenres, "genres_for_track", return_value=genres),
                patch.object(portGenres, "load_mb_cache"), patch.object(portGenres, "save_mb_cache")]

    def test_musicbrainz_genres_overwrite_existing_and_keep_moods(self):
        audio = FLAC(self.sample)
        audio["genre"] = ["old genre"]
        audio.save()
        before = digest(self.sample)
        patches = self.musicbrainz(["pop", "chill", "80s"])
        for p in patches:
            p.start()
        try:
            self.assertEqual(self.import_sample(), "imported")
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(FLAC(self.target())["genre"], ["pop", "chill", "80s"])
        self.assertEqual(digest(self.sample), before)
        self.assertEqual(self.decoded_digest(self.target()), self.decoded_digest(self.sample))

    def test_existing_genres_kept_when_musicbrainz_has_none(self):
        audio = FLAC(self.sample)
        audio["genre"] = ["shoegaze"]
        audio.save()
        patches = self.musicbrainz([])
        for p in patches:
            p.start()
        try:
            self.assertEqual(self.import_sample(), "imported")
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(FLAC(self.target())["genre"], ["shoegaze"])

    def test_genre_lookup_failure_is_nonfatal(self):
        with patch.object(music, "apply_genres", side_effect=RuntimeError("offline")):
            self.assertEqual(self.import_sample(), "imported")
        self.assertIn("Genres unavailable; continuing with original tags.", self.messages)

    def test_lyrics_client_retries_non_json_rate_limit_and_honors_retry_after(self):
        client = music.LyricsClient()
        track = music.inspect_audio(self.sample)
        with patch("requests.get", side_effect=[
            response(429, headers={"Retry-After": "2"}), response(data=LYRICS),
        ]) as get, patch("music_processing.time.sleep") as sleep, patch("music_processing.random.uniform", return_value=0):
            self.assertEqual(client.lookup(track), LYRICS)
        self.assertEqual(get.call_count, 2)
        self.assertGreaterEqual(sleep.call_args_list[1].args[0], 1.9)
        self.assertIn("naviFyTools/", get.call_args.kwargs["headers"]["User-Agent"])
        self.assertEqual(get.call_args.kwargs["params"]["duration"], 3)

    def test_lyrics_client_missing_instrumental_and_duration_mismatch(self):
        for result in (response(404), response(data={**LYRICS, "instrumental": True}),
                       response(data={**LYRICS, "duration": 300})):
            with self.subTest(response=result):
                with patch("requests.get", return_value=result):
                    self.assertIsNone(music.LyricsClient().lookup(music.inspect_audio(self.sample)))

    def test_scan_checks_api_status(self):
        with patch("requests.get", return_value=response(data={"subsonic-response": {"status": "ok"}})) as get:
            music.request_scan(self.config)
            self.assertTrue(get.call_args.args[0].endswith("/startScan"))
        with patch("requests.get", return_value=response(data={"subsonic-response": {"status": "failed"}})):
            with self.assertRaises(ValueError):
                music.request_scan(self.config)

    def test_rockbox_exports_opus_tags_attached_picture_and_baseline_cover(self):
        self.sample.with_suffix(".lrc").write_text(LYRICS["syncedLyrics"], encoding="utf-8")
        audio = FLAC(self.sample)
        audio["lyrics"] = [LYRICS["plainLyrics"]]
        audio.save()
        before = {p.name: digest(p) for p in self.source.iterdir()}
        self.assertEqual(export_rockbox.export_track(self.sample, self.output), "exported")
        target = self.output / "Album Artist - Album" / "01 - Song.opus"
        audio = OggOpus(target)
        for tag in ("title", "artist", "album", "albumartist", "date", "description", "lyrics"):
            self.assertEqual(audio[tag], FLAC(self.sample)[tag])
        picture = Picture(base64.b64decode(audio["metadata_block_picture"][0]))
        self.assertEqual(picture.data, FLAC(self.sample).pictures[0].data)
        cover = target.parent / "cover.jpg"
        with Image.open(cover) as image:
            self.assertEqual((image.size, image.mode, image.format), ((200, 200), "RGB", "JPEG"))
            self.assertFalse(image.info.get("progressive") or image.info.get("progression"))
        self.assertEqual(target.with_suffix(".lrc").read_text(), LYRICS["syncedLyrics"])
        self.decoded_digest(target)
        exported = digest(target)
        self.assertEqual(export_rockbox.export_track(self.sample, self.output), "skipped")
        self.assertEqual(digest(target), exported)
        self.assertEqual({p.name: digest(p) for p in self.source.iterdir()}, before)

    def test_rockbox_uses_folder_art_if_no_embedded_art(self):
        audio = FLAC(self.sample)
        audio.clear_pictures()
        audio.save()
        Image.new("RGB", (400, 900)).save(self.source / "cover.png")
        self.assertEqual(export_rockbox.export_track(self.sample, self.output), "exported")
        with Image.open(self.output / "Album Artist - Album" / "cover.jpg") as image:
            self.assertEqual(image.size, (200, 200))

    def test_rockbox_failed_audio_publish_leaves_no_orphan_companions(self):
        self.sample.with_suffix(".lrc").write_text(LYRICS["syncedLyrics"])
        self.sample.with_suffix(".txt").write_text(LYRICS["plainLyrics"])
        real_publish = music.publish
        def publish(source, target):
            if Path(target).suffix == ".opus":
                raise OSError("audio publication failed")
            return real_publish(source, target)
        with patch.object(export_rockbox, "publish", side_effect=publish):
            with self.assertRaisesRegex(OSError, "audio publication failed"):
                export_rockbox.export_track(self.sample, self.output)
        self.assertFalse(any(p.is_file() for p in self.output.rglob("*")))

    def test_rockbox_audio_publish_race_skips_companions(self):
        self.sample.with_suffix(".lrc").write_text(LYRICS["syncedLyrics"])
        with patch.object(export_rockbox, "publish", return_value=False) as publish:
            self.assertEqual(export_rockbox.export_track(self.sample, self.output), "skipped")
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(publish.call_args.args[1].suffix, ".opus")
        self.assertFalse(any(p.is_file() for p in self.output.rglob("*")))

    def test_real_export_cli_and_non_overlapping_folder_guard(self):
        config = self.root / "config.ini"
        config.write_text("")
        command = [sys.executable, str(music.APP_DIR / "export_rockbox.py"), "--config", str(config),
                   "--source", str(self.source), "--output", str(self.output)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"exported": 1', result.stdout)
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertIn('"skipped": 1', result.stdout)
        result = subprocess.run(command[:-1] + [str(self.source / "nested")], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-overlapping", result.stderr)


class WebTests(AudioFixture):
    def setUp(self):
        super().setUp()
        with patch("configparser.ConfigParser.read"):
            import app
        self.web = app
        self.config_path = self.root / "config.ini"
        with self.config_path.open("w") as file:
            self.config.write(file)
        self.config_patch = patch.object(app, "SECRETS_FILE", str(self.config_path))
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.old_upload_root = app.app.config.get("UPLOAD_ROOT")
        app.app.config["UPLOAD_ROOT"] = str(self.root / "uploads")
        self.addCleanup(lambda: app.app.config.update(UPLOAD_ROOT=self.old_upload_root) if self.old_upload_root else app.app.config.pop("UPLOAD_ROOT", None))
        self.client_app = app.app.test_client()

    def upload(self, files=None):
        files = files or [(io.BytesIO(self.sample.read_bytes()), "../../source.flac")]
        result = self.client_app.post("/upload_music", data={"files": files}, content_type="multipart/form-data")
        result.request.input_stream.close()
        return result

    def result(self, result):
        self.assertEqual(result.status_code, 202, result.get_data(as_text=True))
        stream = self.client_app.get("/stream/" + result.json["task_id"])
        messages = stream.get_data(as_text=True)
        line = next(line for line in messages.splitlines() if line.startswith("data: IMPORT_JSON:"))
        counts = json.loads(line[len("data: IMPORT_JSON:"):])
        return counts, messages

    def test_upload_endpoint_processes_audio_and_requests_one_scan(self):
        with patch.object(music, "request_scan") as scan:
            counts, messages = self.result(self.upload())
        self.assertEqual(counts, {"imported": 1, "skipped": 0, "failed": 0})
        self.assertTrue(self.target().exists())
        self.assertEqual(messages.count(f"Resolved MUSIC_DIR: {self.library.resolve()}"), 1)
        scan.assert_called_once()
        self.assertEqual(list((self.root / "uploads").iterdir()), [])

    def test_upload_mixed_batch_retains_failed_and_skipped_originals(self):
        self.import_sample()
        with patch.object(music, "request_scan") as scan:
            counts, messages = self.result(self.upload([
                (io.BytesIO(self.sample.read_bytes()), "sample.flac"),
                (io.BytesIO(b"broken"), "broken.flac"),
            ]))
        self.assertEqual(counts, {"imported": 0, "skipped": 1, "failed": 1})
        self.assertIn("Retained uploads for recovery:", messages)
        self.assertEqual(len(list((self.root / "uploads").rglob("*.flac"))), 2)
        scan.assert_not_called()

    def test_scan_failure_does_not_turn_successful_import_into_failure(self):
        with patch.object(music, "request_scan", side_effect=ValueError("mock offline")):
            counts, messages = self.result(self.upload())
        self.assertEqual(counts["imported"], 1)
        self.assertIn("scan request failed", messages)

    def test_upload_rejects_unconfigured_root_empty_request_and_parallel_import(self):
        self.assertEqual(self.client_app.post("/upload_music").status_code, 400)
        with patch.object(self.web, "read_secrets", return_value=configparser.ConfigParser()):
            self.assertEqual(self.upload().status_code, 400)
        self.web.upload_lock.acquire()
        try:
            self.assertEqual(self.upload().status_code, 409)
        finally:
            self.web.upload_lock.release()
        self.assertEqual(self.client_app.post("/upload_music", headers={"Origin": "https://evil.invalid"}).status_code, 403)

    def test_upload_limit_is_reported_and_lock_released(self):
        with patch.dict(self.web.app.config, {"MAX_CONTENT_LENGTH": 20}):
            result = self.upload()
        self.assertEqual(result.status_code, 413)
        self.assertIn("2 GiB", result.json["message"])
        self.assertFalse(self.web.upload_lock.locked())

    def test_new_settings_appear_on_existing_configs_and_round_trip(self):
        self.config.remove_section("navidrome")
        with self.config_path.open("w") as file:
            self.config.write(file)
        page = self.client_app.get("/").get_data(as_text=True)
        self.assertIn('id="uploadForm"', page)
        self.assertIn('name="rockbox.source_dir"', page)
        self.assertIn('name="lyrics.enabled"', page)
        self.assertIn('name="navidrome.music_folder"', page)
        self.assertEqual(self.client_app.post("/update_config", json={
            "music_directory": {"music_dir": str(self.library)},
            "navidrome": {"music_folder": str(self.root)},
            "lyrics": {"enabled": "true"}, "rockbox": {"source_dir": "D:\\Lossless", "output_dir": "D:\\Opus"},
        }).status_code, 200)
        config = music.load_config(self.config_path)
        self.assertEqual(config.get("rockbox", "output_dir"), "D:\\Opus")
        self.assertEqual(config.get("navidrome", "music_folder"), str(self.root))
        self.assertTrue(config.getboolean("lyrics", "enabled"))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install ffmpeg/ffprobe")
class PorterTests(AudioFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with patch("spotipy.oauth2.SpotifyOAuth") as oauth, patch("spotipy.Spotify"), \
             patch("configparser.ConfigParser.read"):
            oauth.return_value.get_cached_token.return_value = {"access_token": "mock"}
            oauth.return_value.is_token_expired.return_value = False
            spec = importlib.util.spec_from_file_location("porter_under_test", music.APP_DIR / "portLibrary.py")
            cls.porter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.porter)

    def setUp(self):
        super().setUp()
        self.song = self.root / "_FLACS" / "Album Artist - Album" / "01 - Song.flac"
        self.song.parent.mkdir(parents=True)
        shutil.copy2(self.sample, self.song)
        self.porter.secrets = configparser.ConfigParser()
        self.porter.secrets.read_dict({
            "music_directory": {"music_dir": str(self.root / "_FLACS")},
            "navidrome": {"music_folder": str(self.root)},
        })
        self.porter.LYRICS_ENABLED = True
        self.porter._lyrics_seen.clear()
        self.porter._lyrics_changed = False
        self.porter.SUBSONIC_BASE_URL = "http://navidrome.invalid/rest"
        self.porter.SUBSONIC_AUTH_PARAMS = {**self.porter.SUBSONIC_AUTH_PARAMS, "u": "test", "p": "test"}
        self.porter._navidrome_token = None

    def test_porter_maps_getsong_path_and_enriches_only_once_per_id(self):
        song = ET.fromstring('<subsonic-response><song path="_FLACS/Album Artist - Album/01 - Song.flac"/></subsonic-response>')
        with patch.object(self.porter, "_check_subsonic_response", return_value=song), \
             patch("requests.get") as get, patch.object(self.porter, "enrich_lyrics", return_value=True) as enrich:
            self.porter.enrich_matched_song("id")
            self.porter.enrich_matched_song("id")
        enrich.assert_called_once_with(self.song.resolve())
        get.assert_called_once()
        self.assertTrue(self.porter._lyrics_changed)

    def test_porter_real_path_writes_sidecar_without_changing_master(self):
        reply = response()
        reply.content = b'<subsonic-response status="ok"><song path="_FLACS/Album Artist - Album/01 - Song.flac"/></subsonic-response>'
        before_bytes, before = self.song.read_bytes(), self.song.stat()
        with patch("requests.get", return_value=reply) as get, \
             patch.object(music.lyrics_client, "lookup", return_value=LYRICS):
            self.porter.enrich_matched_song("real")
        self.assertEqual(self.song.with_suffix(".lrc").read_text(), LYRICS["syncedLyrics"])
        self.assertEqual(self.song.read_bytes(), before_bytes)
        for field in ("st_ino", "st_uid", "st_gid", "st_mode", "st_mtime_ns"):
            self.assertEqual(getattr(self.song.stat(), field), getattr(before, field), field)
        self.assertTrue(get.call_args.args[0].endswith("/getSong"))
        self.assertTrue(self.porter._lyrics_changed)

    def test_porter_synthetic_path_writes_nothing_and_explains_player_setting(self):
        reply = response()
        reply.content = b'<subsonic-response status="ok"><song path="Artist/Album/01 - Song.flac"/></subsonic-response>'
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch("requests.get", return_value=reply), patch("builtins.print") as log, \
             patch.object(music.lyrics_client, "lookup") as lookup:
            self.porter.enrich_matched_song("synthetic")
        lookup.assert_not_called()
        self.assertFalse(self.porter._lyrics_changed)
        self.assertEqual({p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}, before)
        self.assertIn(f"enable Report Real Path for player {self.porter.SUBSONIC_AUTH_PARAMS['c']}", log.call_args.args[0])

    def test_porter_disabled_or_escaping_paths_never_write(self):
        with patch.object(self.porter, "enrich_lyrics") as enrich, patch("requests.get") as get:
            self.porter.LYRICS_ENABLED = False
            self.porter.enrich_matched_song("disabled")
            get.assert_not_called()
            self.porter.LYRICS_ENABLED = True
            for path in ("../outside.flac", "missing.flac", ""):
                root = ET.fromstring(f'<subsonic-response><song path="{path}"/></subsonic-response>')
                with patch.object(self.porter, "_check_subsonic_response", return_value=root):
                    self.porter.enrich_matched_song(path)
            enrich.assert_not_called()

    def test_porter_uploads_cover_through_navidrome_native_api(self):
        image = MagicMock(status_code=200, headers={"Content-Type": "image/jpeg"})
        jpeg = io.BytesIO()
        Image.new("RGB", (8, 8), "#2374ab").save(jpeg, "JPEG")
        image.iter_content.return_value = [jpeg.getvalue()]
        image.__enter__.return_value = image
        login = response(data={"token": "native-token"})
        upload = response(data={"status": "ok"})
        with patch("requests.get", return_value=image) as get, \
             patch("requests.post", side_effect=[login, upload, upload]) as post:
            self.assertTrue(self.porter.set_navidrome_playlist_image("pl-1", "https://spotify.invalid/cover"))
            self.assertTrue(self.porter.set_navidrome_playlist_image("pl-1", "https://spotify.invalid/cover"))
        self.assertTrue(get.call_args.kwargs["stream"])
        self.assertEqual(post.call_count, 3)
        self.assertEqual(post.call_args_list[0].args[0], "http://navidrome.invalid/auth/login")
        self.assertEqual(post.call_args_list[0].kwargs["json"], {"username": "test", "password": "test"})
        for call in post.call_args_list[1:]:
            self.assertEqual(call.args[0], "http://navidrome.invalid/api/playlist/pl-1/image")
            self.assertEqual(call.kwargs["headers"], {"X-ND-Authorization": "Bearer native-token"})
            filename, payload, content_type = call.kwargs["files"]["image"]
            self.assertEqual(filename, "cover.png")
            self.assertEqual(content_type, "image/png")
            self.assertTrue(payload.startswith(b"\x89PNG\r\n\x1a\n"))
            with Image.open(io.BytesIO(payload)) as decoded:
                self.assertEqual(decoded.format, "PNG")
                self.assertEqual(decoded.size, (8, 8))

    def test_porter_cover_upload_rejects_bad_image_and_http_error(self):
        self.porter._navidrome_token = "native-token"
        for content_type, chunks in (
            ("text/html", [b"<html>not an image</html>"]),
            ("image/jpeg", [b"x" * (self.porter.MAX_PLAYLIST_IMAGE_BYTES + 1)]),
        ):
            image = MagicMock(status_code=200, headers={"Content-Type": content_type})
            image.iter_content.return_value = chunks
            image.__enter__.return_value = image
            with patch("requests.get", return_value=image), patch("requests.post") as post, \
                 patch("builtins.print") as log:
                self.assertFalse(self.porter.set_navidrome_playlist_image("pl-1", "https://spotify.invalid/cover"))
            post.assert_not_called()
            self.assertIn("failed to fetch image", log.call_args.args[0])

        image = MagicMock(status_code=200, headers={"Content-Type": "image/jpeg"})
        jpeg = io.BytesIO()
        Image.new("RGB", (8, 8), "#2374ab").save(jpeg, "JPEG")
        image.iter_content.return_value = [jpeg.getvalue()]
        image.__enter__.return_value = image
        denied = response(403, data={})
        with patch("requests.get", return_value=image), \
             patch("requests.post", return_value=denied), patch("builtins.print") as log:
            self.assertFalse(self.porter.set_navidrome_playlist_image("pl-1", "https://spotify.invalid/cover"))
        self.assertIn("upload failed", log.call_args.args[0])

    def test_porter_requests_single_scan_after_enrichment(self):
        def run():
            self.porter._lyrics_changed = True
        with patch.object(self.porter, "run", side_effect=run), patch.object(self.porter, "request_scan") as scan:
            self.porter.main()
        scan.assert_called_once()


if __name__ == "__main__":
    unittest.main()
