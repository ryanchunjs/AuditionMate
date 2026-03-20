"""
youtube.py
Downloads audio from a YouTube URL and saves it as an MP3.

Requires: yt-dlp and ffmpeg
  - yt-dlp is installed via requirements.txt
  - ffmpeg must be installed on your system:
      Mac:   brew install ffmpeg
      Linux: sudo apt install ffmpeg

Usage (from pipeline):
    from src.youtube import download_youtube_audio
    audio_path = download_youtube_audio(url, output_dir="data/recordings")
"""

import os
import re
import yt_dlp


def _safe_filename(url: str) -> str:
    """
    Derive a filesystem-safe filename from a YouTube URL.
    Uses the video ID so filenames are short and unique.
    e.g. https://www.youtube.com/watch?v=dQw4w9WgXcQ → dQw4w9WgXcQ.mp3
    """
    match = re.search(r'(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})', url)
    video_id = match.group(1) if match else "youtube_audio"
    return f"{video_id}.mp3"


def download_youtube_audio(url: str, output_dir: str = "data/recordings") -> str:
    """
    Download the best available audio stream from a YouTube URL
    and save it as an MP3 in output_dir.

    Args:
        url:        Full YouTube URL, e.g. 'https://www.youtube.com/watch?v=...'
                    Unlisted videos work fine. Playlists are not supported.
        output_dir: Directory to save the MP3 into.

    Returns:
        Path to the downloaded MP3 file.

    Raises:
        ValueError:  If the URL doesn't look like a valid YouTube link.
        RuntimeError: If yt-dlp fails to download (e.g. private video,
                      geo-restriction, or YouTube API change).
    """
    # Basic URL validation — catch obvious mistakes early
    if not re.search(r'(youtube\.com|youtu\.be)', url):
        raise ValueError(
            f"URL does not appear to be a YouTube link: '{url}'\n"
            "Expected format: https://www.youtube.com/watch?v=XXXXXXXXXXX"
        )

    os.makedirs(output_dir, exist_ok=True)
    filename = _safe_filename(url)
    output_path = os.path.join(output_dir, filename)

    # Skip download if we already have this video cached
    if os.path.exists(output_path):
        print(f"          Audio already downloaded: {output_path}")
        return output_path

    print(f"          Downloading audio from YouTube...")
    print(f"          URL: {url}")

    # yt-dlp options:
    #   format:          prefer best audio-only stream (no video download)
    #   outtmpl:         output path template (without extension — yt-dlp adds it)
    #   postprocessors:  convert to MP3 at 192kbps using ffmpeg
    #   quiet:           suppress yt-dlp's verbose output
    #   no_warnings:     suppress non-fatal warnings
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(output_dir, os.path.splitext(filename)[0]),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(
            f"yt-dlp failed to download the video.\n"
            f"Common causes: private video, geo-restriction, or YouTube "
            f"API change (try: pip install --upgrade yt-dlp)\n"
            f"Original error: {e}"
        )

    if not os.path.exists(output_path):
        raise RuntimeError(
            f"Download appeared to succeed but MP3 not found at: {output_path}\n"
            "Make sure ffmpeg is installed (brew install ffmpeg on Mac)."
        )

    print(f"          Saved to: {output_path}")
    return output_path
