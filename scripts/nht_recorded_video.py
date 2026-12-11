"""Reuse a recorded-camera export for another playback rate."""

from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def _video_info(ffprobe, path):
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-of", "json",
           "-show_entries", "stream=codec_name,nb_frames,r_frame_rate,avg_frame_rate", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
        stream = json.loads(result.stdout)["streams"][0]
        rate = Fraction(stream["avg_frame_rate"])
        if stream["codec_name"] == "h264" and rate > 0 and rate == Fraction(stream["r_frame_rate"]):
            return int(stream["nb_frames"]), rate
    except (OSError, subprocess.CalledProcessError, KeyError, IndexError, ValueError, ZeroDivisionError):
        pass
    return None


def reuse_recorded_video(out: Path, update: int, fps: int, frames: int) -> bool:
    """Reuse a complete CFR H.264 video from this run and checkpoint, if available."""
    target = out / "recorded_gt_nht.mp4"
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or fps < 1 or frames < 1:
        return False
    if target.exists():
        return _video_info(ffprobe, target) == (frames, fps)
    ffmpeg = shutil.which("ffmpeg")
    for source in sorted(out.parent.glob(f"update{update}_*/recorded_gt_nht.mp4")):
        info = _video_info(ffprobe, source)
        if not info or info[0] != frames:
            continue
        source_rate = info[1]
        try:
            if source_rate == fps:
                os.link(source, target)
            elif ffmpeg:
                ratio = source_rate / fps
                scale = f"*{ratio.numerator}/{ratio.denominator}"
                timestamps = f"setts=pts=PTS{scale}:dts=DTS{scale}:duration=DURATION{scale}"
                with tempfile.TemporaryDirectory(dir=out, prefix=".retiming-") as temp:
                    encoded = Path(temp) / target.name
                    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
                           "-map", "0:v:0", "-an", "-c:v", "copy", "-bsf:v", timestamps,
                           "-movflags", "+faststart", str(encoded)]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                    if _video_info(ffprobe, encoded) != (frames, fps):
                        continue
                    # Publish only a finalized video. A concurrent export can win this race.
                    os.link(encoded, target)
            else:
                continue
        except FileExistsError:
            return _video_info(ffprobe, target) == (frames, fps)
        except (OSError, subprocess.CalledProcessError):
            continue
        print(f"Reused {source} ({source_rate} fps) for {frames:,} recorded frames at {fps} fps.",
              flush=True)
        return True
    return False
