"""Admission limits are shared by the gateway and scoring service."""

MAX_JD_UTF8_BYTES = 4096
MAX_SCORING_INPUT_TOKENS = 8192


class ModelInputTooLongError(ValueError):
    pass


def validate_jd_text(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("岗位需求不能为空")
    if len(value.encode("utf-8")) > MAX_JD_UTF8_BYTES:
        raise ValueError(f"岗位需求不能超过 {MAX_JD_UTF8_BYTES} UTF-8 字节，请精简后提交；系统不会截断岗位要求")
    return value
