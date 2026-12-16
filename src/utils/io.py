"""
src/utils/io.py
================
Video I/O helpers for the VISTA-J inference pipeline.

Used by: scripts/infer_video.py, scripts/infer_sahi.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


def open_video(path: str) -> cv2.VideoCapture:
    """Open a video file and return the capture object."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    return cap


def video_info(cap: cv2.VideoCapture) -> dict:
    """Extract width, height, FPS, and frame count from a VideoCapture."""
    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def create_video_writer(
    output_path: str,
    cap: cv2.VideoCapture,
    fourcc: str = "mp4v",
) -> cv2.VideoWriter:
    """Create a VideoWriter matching the input video's resolution and FPS."""
    info = video_info(cap)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*fourcc),
        info["fps"],
        (info["width"], info["height"]),
    )
    if not writer.isOpened():
        raise IOError(f"Cannot open video writer: {output_path}")
    return writer


def iter_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
    """Yield frames from a VideoCapture until end of stream."""
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame


def process_video(
    input_path: str,
    output_path: str,
    process_fn,
    *args,
    show: bool = False,
    save: bool = True,
    fourcc: str = "mp4v",
    **kwargs,
) -> dict:
    """
    Run *process_fn* on every frame of *input_path* and optionally write output.

    process_fn(frame, frame_idx, *args, **kwargs) -> annotated_frame (BGR np.ndarray)

    Returns stats dict with frames processed, avg ms/frame, FPS, resolution.
    """
    import time

    cap = open_video(input_path)
    info = video_info(cap)

    writer = None
    if save:
        writer = create_video_writer(output_path, cap, fourcc=fourcc)

    frame_idx = 0
    total_ms = 0.0

    try:
        for frame in iter_frames(cap):
            t0 = time.perf_counter()
            annotated = process_fn(frame, frame_idx, *args, **kwargs)
            dt = (time.perf_counter() - t0) * 1000
            total_ms += dt

            if save and writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("VISTA-J", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    return {
        "frames": frame_idx,
        "avg_ms_per_frame": total_ms / frame_idx if frame_idx else 0.0,
        "fps": info["fps"],
        "resolution": (info["width"], info["height"]),
    }


def ensure_dir(path: str) -> Path:
    """Create directory (and parents) if missing; return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
