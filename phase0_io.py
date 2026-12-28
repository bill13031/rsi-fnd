from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Iterator


class JsonlDataset:
    def __init__(self, path: str | Path, frames_dir: str | Path) -> None:
        self.path = Path(path)
        self.frames_dir = Path(frames_dir)
        self.samples: list[dict[str, Any]] = []
        self._video_id_to_index: dict[str, int] = {}
        self.reload()

    def reload(self) -> list[dict[str, Any]]:
        self.samples = []
        self._video_id_to_index = {}

        if not self.path.exists():
            return self.samples

        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {self.path} at line {line_number}") from exc
                sample = self._attach_frame_fields(sample)
                self._add_sample_to_memory(sample)

        return self.samples

    def clear(self) -> None:
        self.samples = []
        self._video_id_to_index = {}

    def load_all(self) -> list[dict[str, Any]]:
        return [dict(sample) for sample in self.samples]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def get_sample(
        self,
        index: int | None = None,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_index = self._resolve_index(index=index, video_id=video_id)
        return self.samples[resolved_index]

    def sample(self, sample_size: int, seed: int = 0) -> list[dict[str, Any]]:
        if sample_size < 0:
            raise ValueError("sample_size must be >= 0")
        if sample_size >= len(self.samples):
            return [dict(sample) for sample in self.samples]

        rng = random.Random(seed)
        sampled_rows = rng.sample(self.samples, sample_size)
        return [dict(sample) for sample in sampled_rows]

    def edit_sample(
        self,
        index: int | None = None,
        video_id: str | None = None,
        updates: dict[str, Any] | None = None,
        drop_fields: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        resolved_index = self._resolve_index(index=index, video_id=video_id)
        sample = self.samples[resolved_index]

        for field_name in drop_fields or []:
            sample.pop(field_name, None)

        if updates:
            if "video_id" in updates:
                new_video_id = str(updates["video_id"])
                old_video_id = str(sample["video_id"])
                if new_video_id != old_video_id and new_video_id in self._video_id_to_index:
                    raise ValueError(f"Duplicate video_id: {new_video_id}")
                sample["video_id"] = new_video_id
                del self._video_id_to_index[old_video_id]
                self._video_id_to_index[new_video_id] = resolved_index

            for field_name, value in updates.items():
                if field_name == "video_id":
                    continue
                sample[field_name] = value

            self._attach_frame_fields(sample)

        return sample

    def add_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        sample = self._attach_frame_fields(dict(sample))
        return self._add_sample_to_memory(sample)

    def append_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        sample = self._attach_frame_fields(dict(sample))
        self._ensure_parent_dir(self.path)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
        return self._add_sample_to_memory(sample)

    def append_sample_by_video_id(self, video_id: str, source_dataset: "JsonlDataset") -> dict[str, Any]:
        source_sample = source_dataset.get_sample(video_id=video_id)
        return self.append_sample(source_sample)

    def save(self, output_path: str | Path | None = None) -> Path:
        save_path = Path(output_path) if output_path is not None else self.path
        self._ensure_parent_dir(save_path)
        with save_path.open("w", encoding="utf-8") as handle:
            for sample in self.samples:
                handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
        return save_path

    def get_frame_dir(
        self,
        index: int | None = None,
        video_id: str | None = None,
        sample: dict[str, Any] | None = None,
    ) -> Path:
        target_sample = self._resolve_sample(index=index, video_id=video_id, sample=sample)
        return Path(target_sample["frame_dir"])

    def get_frame_paths(
        self,
        index: int | None = None,
        video_id: str | None = None,
        sample: dict[str, Any] | None = None,
    ) -> list[Path]:
        target_sample = self._resolve_sample(index=index, video_id=video_id, sample=sample)
        return [Path(path) for path in target_sample["frames"]]

    def has_sample(self, video_id: str) -> bool:
        return video_id in self._video_id_to_index

    def _resolve_sample(
        self,
        index: int | None = None,
        video_id: str | None = None,
        sample: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if sample is not None:
            return sample
        return self.get_sample(index=index, video_id=video_id)

    def _resolve_index(self, index: int | None, video_id: str | None) -> int:
        if index is not None and video_id is not None:
            raise ValueError("Use either index or video_id, not both")
        if index is None and video_id is None:
            raise ValueError("Either index or video_id must be provided")
        if index is not None:
            return index
        if video_id not in self._video_id_to_index:
            raise KeyError(f"Unknown video_id: {video_id}")
        return self._video_id_to_index[video_id]

    def _add_sample_to_memory(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "video_id" not in sample:
            raise ValueError("Sample must contain 'video_id'")

        video_id = str(sample["video_id"])
        if video_id in self._video_id_to_index:
            raise ValueError(f"Duplicate video_id: {video_id}")

        sample["video_id"] = video_id
        self._video_id_to_index[video_id] = len(self.samples)
        self.samples.append(sample)
        return sample

    def _attach_frame_fields(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "video_id" not in sample:
            raise ValueError("Sample must contain 'video_id'")

        video_id = str(sample["video_id"])
        frame_dir = self.frames_dir / video_id
        frames: list[str] = []
        if frame_dir.is_dir():
            frames = [str(path) for path in sorted(frame_dir.iterdir()) if path.is_file()]

        sample["video_id"] = video_id
        sample["frame_dir"] = str(frame_dir)
        sample["frames"] = frames
        return sample

    @staticmethod
    def _ensure_parent_dir(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
