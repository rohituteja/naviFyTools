# An AI DJ for Navidrome and Playlist Syncing for Spotify <-> Navidrome/Subsonic 

A set of utilities for syncing playlists between Subsonic/Navidrome and Spotify and an AI powered DJ script to use with your music server to generate playlists as you please.

## Features
- **naviDJ.py**: AI-powered playlist generator for Subsonic/Navidrome. Generation uses saved `provider/model` defaults in `llm_config.json`; default is local Qwen4 through the stinkyserver router.
    - **Semantic Optimization**: Uses embedding-based similarity search to pre-filter your library, reducing token usage by 80-90% and speeding up generation.
    - **Chunked Generation**: Processes large song lists in configurable batches to handle context window limits and improve accuracy.
    - **Stratified Pool Selection**: Songs are tiered by metadata score (high/medium/low) and sampled proportionally for balanced playlists.
    - **Context Awareness**: Adds smarter focus via context playlists and albums from your library.
- **portLibrary.py**: Syncs starred/liked songs and playlists between Spotify and Subsonic/Navidrome (both directions).
- **portGenres.py**: Updates local music file genres using MusicBrainz tags.
- **Lossless uploads**: Stage, validate, and add tagged audio to the home-server library without re-encoding or replacing existing files.
- **Lyrics**: Optional shared LRCLIB enrichment for uploads and existing Library Porter matches.
- **export_rockbox.py**: Separate manual Opus VBR128 export for the Windows/Rockbox library.
- **Web App**: Modern web interface with configuration management, Spotify login, run history, web-only feedback, and real-time output.

**Note on Open WebUI**: You can use Open WebUI as a proxy for Ollama by selecting the `ollama` JSON provider and pointing its URL to Open WebUI. Native Ollama uses `/api/chat` and `/api/tags`; compatible providers use chat completions and `/models`, with discovery fallback for Open WebUI. The Open WebUI 0.9.x `chat_id` workaround remains for compatible providers.

**Generation defaults**: Browser/API run overrides cannot change provider or model. Edit saved defaults in the web UI or `llm_config.json`; embedding settings remain editable in `secrets.txt`. Compatible providers receive `chat_template_kwargs.enable_thinking`; native Ollama receives `think`.

## Web App (Flask UI)

A simple web interface is now available for managing your naviFy tools!

- **Run the web app:**
  ```
  python app.py
  ```
- Open your browser to [http://localhost:5000](http://localhost:5000)
- Features:
  - Edit `secrets.txt` and saved `llm_config.json` generation defaults from the web UI
  - Run the AI DJ (naviDJ.py) and Library Porter (portLibrary.py) from your browser
  - View real-time output from scripts in the browser
  - History keeps every run in `playlist_history.json`, with web/manual, CLI, Daily Mix cron, and auto source tags; feedback is saved only through this web UI
  - For a manual Daily Mix CLI run, pass `--run_source cli` to avoid cron label inference

**Features:**
- **Spotify OAuth Integration**: Built-in Spotify authentication with token caching and refresh.
- **Configuration Management**: Edit `secrets.txt` and `llm_config.json` from the web UI.
- **Model Picker**: Discover models from saved stinkyserver and Ollama providers; saved models remain selectable if discovery fails.
- **Script Execution**: Run the AI DJ (`naviDJ.py`) and Library Porter (`portLibrary.py`) from your browser.
- **Real-time Output**: View live logs for long-running jobs in the browser.
- **Playlist Chooser**: When importing playlists from Spotify, select from your owned playlists in the UI.
- You must have a valid `secrets.txt` file set up before using the web app. `llm_config.example.json` is the generation-provider template; existing INI generation settings are converted on the first LLM settings save.

> **Heads up:**
> You can serve this Flask app and, using tools like [Tailscale](https://tailscale.com/), make it accessible over HTTPS. This enables installable PWA (Progressive Web App) features on mobile and desktop browsers.

---

## Setup

1. **Clone this repo**
2. **Install dependencies**
   - Python 3.10+
   - Use a virtual environment: `python3 -m venv .venv`, then
     `source .venv/bin/activate` and `python -m pip install -r requirements.txt`.
     Do not run `pip install -r requirements.txt` against a PEP 668 system Python
     or bypass its externally-managed protection.
   - For uploads, lyrics enrichment, and Rockbox export: install **FFmpeg and ffprobe**
     on PATH. The export needs an FFmpeg build with the **libopus** encoder.
     The foobar2000 GUI/encoder bundle alone is not sufficient.
3. **Create a `secrets.txt` file in the repo root:**

```ini
[music_directory]
# Existing absolute master lossless folder, inside MUSIC_FOLDER.
MUSIC_DIR = /srv/music/_FLACS

[navidrome]
# Same tree as Navidrome's MusicFolder, absolute, existing, and never /.
MUSIC_FOLDER = /srv/music

[lyrics]
ENABLED = false

[rockbox]
# Used only on the machine running the manual export.
SOURCE_DIR =
OUTPUT_DIR =

[llm]
# Embeddings stay independent from generation providers.
EMBEDDING_PROVIDER = stinkyembed
EMBEDDING_MODEL = stinkyembed

[stinkyembed]
BASE = http://127.0.0.1:3537/v1
API_KEY = local
ROLE = embedding

[subsonic]
BASE_URL = <your-subsonic-url>
# Admin user required for startScan after imports/lyrics additions.
USER = <your-username>
PASSWORD = <your-password>
API_VERSION = 1.16.1
CLIENT = naviFy_scripts

[spotify]
CLIENT_ID = <your-spotify-client-id>
CLIENT_SECRET = <your-spotify-client-secret>
REDIRECT_URI = http://localhost:5000/
CACHE_PATH = .cache-spotify
SCOPE = user-read-private user-read-playback-state user-library-read user-library-modify playlist-read-private playlist-modify-public playlist-modify-private
```

4. **Create generation defaults:** copy `llm_config.example.json` to `llm_config.json`
   and edit its `models.providers` entries and `agents.defaults.model.primary`
   (`provider/model`). The example wires only `stinkyserver` (OpenAI-compatible)
   and `ollama` (native Ollama). `naviDJ` stores chunk, thinking, picker, and
   metadata defaults alongside them. The file is ignored because it contains
   provider credentials. Existing INI generation values are used only as a
   compatibility fallback and are migrated on the first LLM settings save.

   Compatible providers discover models at `GET {baseUrl}/models`; native Ollama
   uses `GET {baseUrl}/api/tags` (with compatible `/models` fallback for Open
   WebUI). Discovery never changes the saved provider or model. Embedding
   provider settings remain in `secrets.txt`, so `stinkyembed` is not a generation
   provider. Relative Spotify `CACHE_PATH` values resolve against the repository
   directory in both the web app and Library Porter; absolute paths are kept unchanged.

### Nightly naviDJ self-improvement

`navidj_self_improve.py` reads saved feedback from `playlist_history.json` and
uses an isolated provider chat client; it does not import naviDJ globals,
contact Subsonic, or use embeddings. It processes all unprocessed nonempty
feedback newest first (bounded per run), with prompt and compact track context.

- `python3 navidj_self_improve.py --review` is read-only locally: it prints the
  proposed guidance, exact diff, source run IDs, model, and thinking selection.
- `--apply` atomically writes `navidj_guidance.json` only after that report has
  been reviewed and approved, then records a safe overview in
  `navidj_self_improve_last_run.json`. Guidance, overview, locks, and temporary
  files are ignored by git. Corrupt guidance disables guidance for generation but
  makes apply fail without replacing the corrupt file. `--review` writes neither file.
- `naviDJ.selfImprovement.model` is independent of the main DJ model. Omit it or
  set it to `null` to follow the main selection; an explicitly saved provider/model
  must exist and invalid selections fail without fallback. `thinking` defaults to
  `on`; boolean mode is used without level metadata, while explicit levels require
  saved capability/map metadata and fail when unsupported.
- Guidance is injected only into picker prompts as soft suggestions. Explicit
  prompts and exclusions win; candidate filtering is unchanged.
- Settings UI exposes independent self-improvement provider/model/thinking controls,
  including “Use main DJ model.” Duplicate internal `stinkyembed`/legacy provider
  cards are hidden; embedding backend settings remain in `secrets.txt`, and one
  embedding-model selector remains available.
- History tab fetches `GET /self_improvement/last_run` for a bounded overview above
  playlist runs. It refreshes on tab activation and every 30 seconds while visible;
  raw feedback, rules, logs, and credentials are not included.

Cron enablement requires review approval. After approval, configure the runtime
user with read/write access to history, guidance, and their locks. Target midnight
Central (`America/Chicago`). Debian cron on this host runs in UTC and does not support
per-user `CRON_TZ`; the approved `/etc/cron.d/navidj-self-improve` entry therefore uses
an hourly root job guarded by `TZ=America/Chicago date +%H:%M = 00:00`. Root matches
the existing root-owned history and service runtime. No live playlist generation is
part of the self-improvement job.

For a manual apply, `--approved-report-hash` requires the exact reviewed report;
a different model proposal is refused before guidance is written.

- **Get your API keys:**
  - [OpenAI API key](https://platform.openai.com/account/api-keys)
  - [Spotify Developer credentials](https://developer.spotify.com/dashboard/applications) (see setup guide below)
  - Subsonic/Navidrome: Use your server's credentials
  - Ollama: Set up your local Ollama server and use its URL if you'd like

### Spotify API Setup Guide

To use the Spotify OAuth authentication, you need to create a Spotify application:

1. **Create a Spotify App:**
   - Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
   - Click "Create App"
   - Fill in the required information:
     - **App name**: `naviFy Tools` (or any name you prefer)
     - **App description**: `Music library sync and AI DJ tools`
     - **Redirect URI**: `http://localhost:5000/` (recommended) or `http://localhost:5000/spotify/callback`
     - **Website**: Can be left blank or set to your domain
   - Click "Save"

2. **Get Your Credentials:**
   - Copy the **Client ID** and **Client Secret** to your `secrets.txt`.
3. **Configure Redirect URIs:**
   - In your Spotify app settings, add the redirect URI that matches your setup:
     - **Local development**: `http://localhost:5000/` (or `http://localhost:5000/spotify/callback`)
     - **Custom domain**: `https://yourdomain.com/` (if hosting publicly)
     - **Custom port**: `http://localhost:8080/` (if using a different port)
   - **Important**: The redirect URI in your Spotify app settings must exactly match the `REDIRECT_URI` in your `secrets.txt` file.
   - The web app supports both returning to `/` with a `?code=...` and `/spotify/callback`.

4. **Update Your Configuration:**
   - In your `secrets.txt`, set:
     ```
     [spotify]
     CLIENT_ID = your-client-id-here
     CLIENT_SECRET = your-client-secret-here
     REDIRECT_URI = http://localhost:5000/
     ```

**Note:** If you change the port or domain where you host the Flask app, remember to update both your Spotify app settings and the `REDIRECT_URI` in your `secrets.txt` file.

## Semantic Optimization (Recommended)

When using Ollama or OpenAI, you can configure an `EMBEDDING_MODEL` to significantly improve performance. 

**Benefits:**
- **Drastically Faster**: Reduces the song list sent to the LLM, making generation much faster.
- **Cost Efficient**: Drops token usage by up to 90% while maintaining identical playlist quality.
- **Batch Processing**: Automatically uses batch API calls for local caches to speed up initial library indexing.

**Setup for Ollama embeddings:**
1. Pull an embedding model:
   ```bash
   ollama pull nomic-embed-text
   ```
2. Set `EMBEDDING_MODEL = nomic-embed-text` in `[llm]` and point
   `EMBEDDING_PROVIDER` to your Ollama provider section.

**Setup for OpenAI-compatible embeddings:**
1. Set `EMBEDDING_MODEL = text-embedding-3-small` in `[llm]` and point
   `EMBEDDING_PROVIDER` to your OpenAI provider section.

**Embedding Cache:**
Embeddings are cached locally (e.g., `embeddings_cache_nomic-embed-text.pkl`) to avoid redundant calls. The cache automatically updates if your library grows or you change models.

---

## Usage

### Web App (Recommended)
1. **Start the web app:** `python app.py`
2. **Open browser** to [http://localhost:5000](http://localhost:5000)
3. **Configure Settings**: Use the configuration tab to manage `secrets.txt` and saved `llm_config.json` defaults.

### Command Line Usage

#### naviDJ.py
Generate a playlist using AI:
```bash
python naviDJ.py --playlist_name "My Playlist" --prompt "energetic summer road trip" --min_songs 40
```
**Warning:** Generating a DJ playlist replaces the contents of an existing
server playlist with the same name. Use a new name to preserve an existing mix.

- **Arguments**:
  - `--playlist_name`: Name of the playlist (default: naviDJ).
  - `--prompt`: The vibe description (required if not interactive).
  - `--min_songs`: Target number of songs (default: 35).
  - `--chunk_size`: Songs per batch (default from saved `llm_config.json`, fallback 200).
  - `--llm_provider` / `--llm_model`: Optional confirmation arguments; values must match saved JSON defaults, otherwise run is rejected. `--llm_mode` remains an alias for `--llm_provider`.
  - `--run_source`: History tag `cli`, `cron`, or `auto` (web app passes `web`). Daily Mix CLI runs default to `cron`.

#### portLibrary.py
Sync playlists and likes:
```bash
python portLibrary.py --sync-starred y --sync-playlists y --import-liked y --import-playlists y
```
- **Note**: By default, this script ignores playlists named `naviDJ` to avoid circular syncs. When syncing TO Spotify, it only adds missing songs (does not overwrite).
- Imports Spotify playlist cover art into Navidrome via its native API; missing or failed images do not block track transfer.

#### portGenres.py
Update local music tags:
```bash
python portGenres.py /path/to/your/music --dry-run
```
- Uses MusicBrainz to update `GENRE` tags. Richer genres help `naviDJ` filter more effectively.
- Pass an explicit folder when running this standalone script. Uploads call its
  MusicBrainz helpers on staged files only, not the existing library.

### Home-server lossless uploads

1. In web configuration, set `navidrome.music_folder` to Navidrome's **existing
   absolute MusicFolder** and `music_directory.music_dir` to the **existing absolute
   master lossless folder inside it**, then save. Neither may be `/`. For example,
   use `/srv/music` and `/srv/music/_FLACS`. No fallback to the repository or its
   parent. Each upload batch logs the resolved `MUSIC_DIR`.
2. The naviFyTools process needs write access to that folder. Navidrome must scan the
   same tree. In containers, mount it into both applications.
3. Open **upload music**, select tagged lossless files, and upload. Supported:
   FLAC, ALAC/M4A, PCM WAV/AIFF, APE, lossless WavPack, and TTA. Title, artist,
   and album are required; album artist falls back to artist. Lossy M4A and
   hybrid/lossy WavPack are rejected. There are no archive uploads or automatic downloads.
4. Files are staged in this repository's ignored `uploads/batch-*` directories,
   outside the music tree. Audio is fully decoded for validation, then copied,
   **never re-encoded**. Imported files use
   `Album Artist - Album/NN - Title.ext` (disc 2+ gets a disc prefix; missing track
   numbers omit the prefix). Filenames are sanitized for Windows too.
5. Attached artwork stays unchanged. An optional full-resolution `cover.jpg`
   is extracted without Rockbox resizing. Existing audio, covers, and sidecars
   are not overwritten. Different titles that sanitize to the same destination
   are reported as skipped, not renamed or silently replaced.
6. Genres are always set from MusicBrainz, the same way `portGenres.py` does:
   MusicBrainz tags (all of them, including moods/eras) replace the file's genre
   tag, and existing genres are kept only when MusicBrainz has no tags. Lookup
   failures are nonfatal; the file imports with its original genres.
7. The result reports imported/skipped/failed files and requests a Navidrome scan.
   Wait for indexing, then run Library Porter again to match newly available music.
   Scan failure is a warning; imported audio remains in the library.
   The configured Subsonic user must be a Navidrome **admin** for `startScan`.

Maximum **2 GiB per request**, one active upload/import per Flask process. Reverse
proxies may need larger upload limits and timeouts, and SSE buffering disabled.
Use the existing single-process app; this is not a distributed job runner.
Allow disk space for staging, a processing copy, and a destination copy. FFmpeg,
lyrics, and import processing use temporary directories, normally `/tmp`; reserve
several GiB there for a 2 GiB upload (including processing/tagging copies), not
just on the music filesystem. If needed, set `TMPDIR` to a spacious directory
outside the scanned tree before starting the process.
Atomic no-overwrite publication needs hard-link support **within the destination
filesystem** (usual local Linux/macOS/NTFS filesystems). Unsupported/read-only
destinations fail safely; no overwrite fallback is used.

Successfully imported upload originals are removed from staging. **Skipped and
failed originals stay there**, with the recovery directory shown in the output.
If the server stops mid-import, inspect `uploads/batch-*` before retrying or
removing anything; there is no automatic resume or retention cleanup. Browser
disconnects do not cancel server-side work. Existing library files are never deleted.

**Keep this app private or behind authenticated access.** It does not provide
application login, and uploads/settings can write files. Cross-site upload
checks are not a substitute for authentication.

**Never run the web app from `MUSIC/naviFyTools` or any other directory inside
Navidrome's scanned music tree.** Keep the repository, upload staging, and
temporary files outside that tree. Verify the Navidrome service account can read
an imported file before enabling routine uploads; these instructions do not
change service configuration or permissions automatically.

### Shared lyrics

Set `lyrics.enabled = true` in configuration to opt in. Requests send the track's
title, artist, album, and measured duration to [LRCLIB](https://lrclib.net/docs),
not the audio. No API key is needed. Requests are sequential and throttled;
429/503 responses honor `Retry-After`. No fuzzy lyrics search is used.

- Preserve existing embedded lyrics or same-basename `.lrc`/`.txt` lyrics.
- Save synced lyrics as `.lrc`; plain-only lyrics use `.txt`. Uploads also embed
  plain text on their private processing copy where supported, without re-encoding.
  Library Porter writes **sidecars only** and never rewrites the master audio.
- Missing/instrumental lyrics, API errors, and unwritable tags are nonfatal.
- Spotify-to-local likes and playlist imports enrich each matched song once per
  run. The server's `getSong` path must map exactly inside the configured
  `MUSIC_FOLDER`, not relative to `MUSIC_DIR`; inaccessible, missing, or escaping paths are skipped. No
  filename guessing or server-to-local path-prefix replacement is attempted.
- In Navidrome's **Players** UI, enable **Report Real Path** for the player named
  by `[subsonic] CLIENT` only. Do not enable global `Subsonic.DefaultReportRealPath`.
  Before enabling routine lyrics enrichment, verify one `getSong` returns a real
  path such as `_FLACS/Album Artist - Album/01 - Song.flac`, relative to MusicFolder.
  Synthetic paths cannot locate the file; Porter logs the player-setting hint.
- Library Porter requests one scan after adding lyrics. Navidrome/client lyrics
  display depends on their version and `LyricsPriority` configuration.

### Separate Windows/Rockbox export

Run this manually on Invincible, **not as part of the home-server import**.
The source can be an accessible local copy or share of the lossless library.
Source and output must be absolute, separate, non-overlapping folders.

```powershell
python export_rockbox.py --source "D:\Music\Lossless" --output "D:\Stuff\Audio\_OPUSLIBRARY"
```

Or save `rockbox.source_dir` and `rockbox.output_dir` in the configuration on
**Invincible**, then run `python export_rockbox.py`. Optional `--config` selects
another config file. The default is `secrets.txt` beside the script.

- Opus **VBR 128 kbps**, with tags and attached pictures transferred.
- Preset naming: `Album Artist - Album/NN - Title.opus`, matching imports (same
  disc-prefix and missing-track rules). If migrating from the old `Title.opus`
  layout, clear the **export-only OUTPUT_DIR** and re-export once to avoid
  duplicates. Never clear the lossless source or master library.
- Rockbox `cover.jpg`: **200×200 RGB baseline/non-progressive JPEG**. This affects
  only export sidecars, never master artwork. Original attached art is transferred.
  Existing folder art is used if no embedded picture is available.
- Copy same-basename `.lrc`/`.txt` lyrics alongside the export. Rockbox lyrics
  display depends on the plugin/client; embedded lyrics transfer where supported.
- Skip existing destination audio and companions; never modify/delete source
  files. Per-file failures are reported; any failure gives a nonzero exit code.

No automatic server-to-Windows transfer, iPod sync, destructive mirroring, or
built-in scheduler is added. Existing cron workflows remain unchanged.

---

## Troubleshooting

- **"INVALID_CLIENT: Invalid redirect URI"**: Ensure your Spotify dashboard URI matches `secrets.txt` EXACTLY.
- **Slow Generation**: Ensure `EMBEDDING_MODEL` is configured to enable semantic pre-filtering.
- **Parse Errors**: Check the real-time logs in the web app. If using local models, ensure they are capable of outputting valid JSON (recommended: `gpt-4o-mini`, `qwen3.6:35b`, `gemma3n`).

---

## License
GPL-3.0

## Tests

Run isolated checks without writing to music services:

```bash
python test_naviDJ.py
python -m unittest -v test_run_history test_llm_config test_navidj_self_improve test_self_improvement_web
node --test test_app.js
python -m unittest -v test_music_processing
```

The music tests generate their own lossless audio and artwork, run FFmpeg/Opus
and Flask entry points, and mock lyrics/Spotify/Navidrome calls. They do not
modify real music or playlists. Install FFmpeg/ffprobe to run the audio cases.

Node.js 18+ is only needed for the dependency-free frontend checks, not to run the app.
