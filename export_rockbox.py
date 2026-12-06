"""Manual, additive lossless -> Opus VBR128 export. Never modifies the source."""

import argparse
import base64
import json
from pathlib import Path
import tempfile

import mutagen
from mutagen.flac import Picture
from mutagen.id3 import ID3
from mutagen.oggopus import OggOpus

from music_processing import (
    INPUT_OPTIONS, LOSSLESS_EXTENSIONS, attached_picture, destination, inspect_audio, load_config,
    publish, run_audio, write_cover,
)


def export_track(source, output):
    source, output = Path(source), Path(output).resolve()
    track = inspect_audio(source)
    target = destination(output, track.relative_name(".opus", rockbox=True))
    if target.exists() or target.is_symlink():
        return "skipped"
    with tempfile.TemporaryDirectory(prefix="navify-opus-") as work:
        encoded = Path(work) / "track.opus"
        run_audio([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", *INPUT_OPTIONS, "-i", str(source),
            "-map", "0:a:0", "-map_metadata", "0", "-vn",
            "-c:a", "libopus", "-b:a", "128k", "-vbr", "on",
            "-compression_level", "10", str(encoded),
        ])
        audio = OggOpus(encoded)
        # FFmpeg normalizes some names and flattens multi-value tags. Restore
        # text tags from the source where Mutagen exposes a portable mapping.
        original = mutagen.File(source, easy=True)
        if original is not None and original.tags and not isinstance(original.tags, ID3):
            for key, values in original.tags.items():
                if key.lower() in {"encoder", "metadata_block_picture"}:
                    continue
                if isinstance(values, list) and all(isinstance(v, str) for v in values):
                    audio[key] = values
        picture = attached_picture(source)
        cover = Path(work) / "cover.jpg"
        if picture:
            # Preserve the attached picture on the copy, and provide the
            # small baseline JPEG sidecar used by Rockbox.
            pic = Picture()
            pic.type, pic.mime, pic.data = picture.type, picture.mime, picture.data
            pic.width, pic.height = getattr(picture, "width", 0), getattr(picture, "height", 0)
            audio["metadata_block_picture"] = [base64.b64encode(pic.write()).decode("ascii")]
            write_cover(picture, cover, rockbox=True)
        else:
            for name in ("cover.jpg", "cover.jpeg", "cover.png", "folder.jpg", "folder.png", "front.jpg"):
                image = source.parent / name
                if image.is_file():
                    pic = Picture()
                    pic.data = image.read_bytes()
                    write_cover(pic, cover, rockbox=True)
                    break
        audio.save()
        # Prepare all companions before publishing the audio.
        companions = [(source.with_suffix(s), target.with_suffix(s)) for s in (".lrc", ".txt")
                      if source.with_suffix(s).is_file()]
        for src, dst in companions:
            publish(src, destination(output, dst.relative_to(output).parts))
        if cover.exists():
            publish(cover, destination(output, (*target.relative_to(output).parts[:-1], "cover.jpg")))
        if not publish(encoded, target):
            return "skipped"
    return "exported"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to secrets.txt beside this script.")
    parser.add_argument("--source", type=Path, help="Accessible lossless source folder (never modified).")
    parser.add_argument("--output", type=Path, help="Separate Opus export folder.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    source_value = args.source or config.get("rockbox", "source_dir", fallback="")
    output_value = args.output or config.get("rockbox", "output_dir", fallback="")
    source, output = Path(source_value).expanduser(), Path(output_value).expanduser()
    if not source_value or not source.is_absolute() or not source.is_dir():
        parser.error("Set an existing absolute --source or rockbox.SOURCE_DIR.")
    if not output_value or not output.is_absolute():
        parser.error("Set an absolute --output or rockbox.OUTPUT_DIR.")
    source, output = source.resolve(), output.resolve()
    if source.is_relative_to(output) or output.is_relative_to(source):
        parser.error("Source and output must be separate, non-overlapping folders.")
    counts = {"exported": 0, "skipped": 0, "failed": 0}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in LOSSLESS_EXTENSIONS:
            continue
        if not path.resolve().is_relative_to(source):
            continue
        try:
            status = export_track(path, output)
            counts[status] += 1
            print(f"{status}: {path.relative_to(source)}", flush=True)
        except Exception as exc:
            counts["failed"] += 1
            print(f"failed: {path.relative_to(source)} ({exc})", flush=True)
    print(json.dumps(counts), flush=True)
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
