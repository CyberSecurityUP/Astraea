from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PreprocessingResult:
    faces: list[np.ndarray] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    audio_segments: list[np.ndarray] = field(default_factory=list)
    sample_rate: int = 16000


def extract_faces(image: np.ndarray, min_face_size: int = 40) -> list[np.ndarray]:
    """Detect and crop faces using MTCNN (facenet_pytorch)."""
    try:
        from facenet_pytorch import MTCNN
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mtcnn = MTCNN(keep_all=True, min_face_size=min_face_size, device=device)
        boxes, _ = mtcnn.detect(image)
        if boxes is None:
            return []
        faces = []
        for box in boxes:
            x1, y1, x2, y2 = [int(b) for b in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            face = image[y1:y2, x1:x2]
            if face.size > 0:
                faces.append(face)
        return faces
    except ImportError:
        # Fallback: return whole image as single face
        return [image]


def extract_frames(video_path: str, n_frames: int = 32) -> list[np.ndarray]:
    """Uniformly sample n_frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def extract_audio(video_path: str) -> tuple[np.ndarray, int]:
    """Extract audio from video using librosa."""
    import librosa

    audio, sr = librosa.load(video_path, sr=16000, mono=True)
    return audio, sr


def segment_audio(audio: np.ndarray, sr: int, segment_length: float = 4.0) -> list[np.ndarray]:
    """Split audio into fixed-length segments."""
    samples_per_seg = int(sr * segment_length)
    segments = []
    for start in range(0, len(audio), samples_per_seg):
        seg = audio[start : start + samples_per_seg]
        if len(seg) == samples_per_seg:
            segments.append(seg)
        elif len(seg) > sr:  # keep segments > 1s
            padded = np.pad(seg, (0, samples_per_seg - len(seg)))
            segments.append(padded)
    return segments
