import hashlib
import json
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


OLLAMA_MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$"


class AdapterArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=1)

    @field_validator("path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        candidate = PurePosixPath(value)
        if candidate.is_absolute() or ".." in candidate.parts or value.strip() != value:
            raise ValueError("adapter 文件必须使用安全的相对路径")
        if not candidate.parts or value in {"", "."}:
            raise ValueError("adapter 文件路径不能为空")
        return value


class AdapterManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    adapter_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,63}$")
    base_model: str = Field(min_length=1)
    runtime_model: str = Field(pattern=OLLAMA_MODEL_PATTERN)
    framework: Literal["peft_lora", "merged_ollama"]
    training_data_scope: Literal["synthetic", "authorized_anonymized"]
    training_steps: int = Field(ge=1)
    trainable_parameters: int = Field(ge=1)
    initial_loss: float = Field(ge=0, allow_inf_nan=False)
    final_loss: float = Field(ge=0, allow_inf_nan=False)
    created_at: datetime
    artifacts: list[AdapterArtifact] = Field(min_length=1)


def load_adapter_manifest(manifest_path: str | Path) -> AdapterManifest:
    with open(manifest_path, "r", encoding="utf-8") as manifest_file:
        payload = json.load(manifest_file)
    return AdapterManifest.model_validate(payload)


def verify_adapter_artifacts(
    manifest: AdapterManifest,
    artifact_root: str | Path,
) -> None:
    root = Path(artifact_root).resolve()
    for artifact in manifest.artifacts:
        artifact_path = (root / artifact.path).resolve()
        if root not in artifact_path.parents:
            raise ValueError("adapter 文件路径超出交付目录")
        if not artifact_path.is_file():
            raise FileNotFoundError("adapter 交付文件不存在")
        if artifact_path.stat().st_size != artifact.size_bytes:
            raise ValueError("adapter 文件大小与 manifest 不一致")

        digest = hashlib.sha256()
        with open(artifact_path, "rb") as artifact_file:
            for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != artifact.sha256:
            raise ValueError("adapter 文件哈希与 manifest 不一致")
