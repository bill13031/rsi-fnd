import base64
import json
import mimetypes
from pathlib import Path

def normalize(value):
    value = str(value).strip().lower()
    if value not in ("real", "fake"):
        raise ValueError(f"Expected real/fake, got {value!r}")
    return value

def content(sample, fields, max_frames):
    # Explicit allowlist prevents accidental inclusion of ground truth.
    items = [{"type": "text", "text": json.dumps(
        {k: sample[k] for k in fields if k in sample}, ensure_ascii=False)}]
    frames = [Path(p) for p in sample["frames"] if Path(p).suffix.lower() in
              (".jpg", ".jpeg", ".png", ".webp")]
    if not frames:
        raise ValueError(f"No image frames for {sample['video_id']}")
    n = min(max_frames, len(frames))
    indices = [round(i * (len(frames)-1) / max(1, n-1)) for i in range(n)]
    for i in indices:
        p = frames[i]
        mime = mimetypes.guess_type(p)[0] or "image/jpeg"
        data = base64.b64encode(p.read_bytes()).decode()
        items.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
    return items

