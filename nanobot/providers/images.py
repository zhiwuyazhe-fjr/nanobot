from __future__ import annotations

import asyncio
import base64
import io
import os
from collections import OrderedDict
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isqrt
from threading import Lock
from typing import Any, cast

from loguru import logger
from PIL import Image, ImageOps

# A soft transport target, including base64 expansion, rather than an API size limit.
INLINE_IMAGE_BYTE_BUDGET = 1_000_000
_DEFAULT_LONG_EDGE = 2048
_SMALL_IMAGE_BYTES = 64_000


def _positive_env(name: str) -> int | None:
    try:
        value = int(os.environ.get(name, 0))
    except ValueError:
        return None
    return value if value > 0 else None


def _default_long_edge(size: tuple[int, int]) -> int:
    short, long = sorted(size)
    if long <= 2 * short:
        return _DEFAULT_LONG_EDGE
    # Allow up to 1024 pixels across text in a scrolling screenshot or panorama.
    # At a fixed aspect ratio, area = short_edge**2 * long / short.
    pixels = _DEFAULT_LONG_EDGE**2
    short_edge = min(_DEFAULT_LONG_EDGE // 2, max(1, isqrt(pixels * short // long)))
    return min(long * short_edge // short, pixels // short_edge)


@dataclass(frozen=True)
class _InlineImage:
    container: dict[str, Any]
    key: str
    detail: object

    @property
    def url(self) -> str:
        return cast(str, self.container[self.key])


def _inline_images(body: dict[str, Any]) -> Iterator[_InlineImage]:
    items = body.get("input", body.get("messages"))
    # Responses also accepts a plain-text input string.
    if not isinstance(items, list):
        return
    for item in cast(list[dict[str, Any]], items):
        content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
        if not isinstance(content, list):
            continue
        for block in cast(list[dict[str, Any]], content):
            container = block
            key = "image_url"
            if block.get("type") == "image_url" and isinstance(block.get("image_url"), dict):
                container = cast(dict[str, Any], block["image_url"])
                key = "url"
            elif block.get("type") != "input_image":
                continue
            url = container.get(key)
            if (
                isinstance(url, str)
                and url.startswith("data:image/") and ";base64," in url
            ):
                yield _InlineImage(container, key, container.get("detail"))


_EncodeKey = tuple[bytes, str, tuple[int, int], int]
_Encoded = tuple[int, str]


class _EncodeCache:
    def __init__(self, limit: int = 32 * 1024 * 1024) -> None:
        self.limit = limit
        self.size = 0
        self.entries: OrderedDict[_EncodeKey, _Encoded] = OrderedDict()
        self.lock = Lock()

    def get(self, key: _EncodeKey) -> _Encoded | None:
        with self.lock:
            if (value := self.entries.get(key)) is not None:
                self.entries.move_to_end(key)
            return value

    def put(self, key: _EncodeKey, value: _Encoded) -> None:
        # Charge metadata too, including candidates that didn't beat the original.
        cost = 512 + len(value[1])
        if cost > self.limit:
            return
        with self.lock:
            if key in self.entries:
                return
            while self.size + cost > self.limit:
                _, evicted = self.entries.popitem(last=False)
                self.size -= 512 + len(evicted[1])
            self.entries[key] = value
            self.size += cost


_encode_cache = _EncodeCache()


@dataclass
class _ImageCopy:
    target: _InlineImage
    source: Image.Image
    format: str
    digest: bytes
    original_bytes: int
    fitted_size: tuple[int, int]
    primary_only: bool
    sent_bytes: int | None  # None until a required wire copy has been produced.
    sent_size: tuple[int, int]

    def encode(self, quality: int, scale: float) -> None:
        if self.format == "PNG" and scale == 1 and quality != 85:
            return
        if scale < 1 and self.target.detail == "original":
            return
        size = (ceil(self.fitted_size[0] * scale), ceil(self.fitted_size[1] * scale))
        key = (self.digest, self.format, size, quality if self.format == "JPEG" else 0)
        encoded = _encode_cache.get(key)
        if encoded is None:
            image = self.source
            if size != image.size:
                image = image.resize(  # pyright: ignore[reportUnknownMemberType]
                    size, Image.Resampling.LANCZOS, reducing_gap=2.0,
                )
            output = io.BytesIO()
            image.save(output, format=self.format, quality=quality, optimize=True)
            raw = output.getvalue()
            url = ""
            # A required primary picture can be larger than a highly compressed MPF original.
            if self.primary_only or size != self.source.size or len(raw) < self.original_bytes:
                url = f"data:image/{self.format.lower()};base64,{base64.b64encode(raw).decode()}"
            encoded = (len(raw), url)
            _encode_cache.put(key, encoded)
        raw_bytes, url = encoded
        if self.sent_bytes is None or raw_bytes < self.sent_bytes:
            self.sent_bytes = raw_bytes
            self.sent_size = size
            self.target.container[self.target.key] = url


async def prepare_inline_images(body: dict[str, Any]) -> dict[str, Any]:
    """Fit provider-bound copies to pixel and transport limits off the event loop."""
    total_bytes = sum(len(image.url) for image in _inline_images(body))
    if not total_bytes:
        return body
    max_edge = _positive_env("NANOBOT_INLINE_IMAGE_MAX_EDGE")
    byte_budget = _positive_env("NANOBOT_INLINE_IMAGE_BYTE_BUDGET") or INLINE_IMAGE_BYTE_BUDGET
    return await asyncio.to_thread(_prepare_copies, body, total_bytes, max_edge, byte_budget)


async def prepare_message_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare public image_url messages before provider-specific conversion."""
    prepared = await prepare_inline_images({"messages": messages})
    return cast(list[dict[str, Any]], prepared["messages"])


def _prepare_copies(
    body: dict[str, Any], total_bytes: int, max_edge: int | None, byte_budget: int,
) -> dict[str, Any]:
    input_key = "input" if "input" in body else "messages"
    prepared = {**body, input_key: deepcopy(body[input_key])}
    blocks = list(_inline_images(prepared))
    small_image_bytes = min(_SMALL_IMAGE_BYTES, byte_budget // len(blocks))
    copies: list[_ImageCopy] = []
    try:
        for block in blocks:
            try:
                raw = base64.b64decode(block.url.split(";base64,", 1)[1], validate=True)
                with Image.open(io.BytesIO(raw)) as original:
                    # Gain-map JPEGs may open as animated MPO or as plain JPEG with an MPF index.
                    primary_only = original.format in ("JPEG", "MPO") and "mp" in original.info
                    edge_limit = max_edge or _default_long_edge(original.size)
                    resize = block.detail != "original" and max(original.size) > edge_limit
                    compress = total_bytes > byte_budget and len(block.url) > small_image_bytes
                    if not (primary_only or resize or compress):
                        continue
                    if not primary_only and getattr(original, "is_animated", False) is True:
                        continue
                    # Preserve PNG pixels and transparency instead of flattening them into JPEG.
                    format = "PNG" if (
                        original.format == "PNG" or "A" in original.getbands()
                        or "transparency" in original.info
                    ) else "JPEG"
                    source = ImageOps.exif_transpose(original)
                    if format == "JPEG" and source.mode != "RGB":
                        source = source.convert("RGB")
                    fitted_size = source.size
                    if resize:
                        long_edge = max(source.size)
                        fitted_size = (
                            max(1, round(source.width * edge_limit / long_edge)),
                            max(1, round(source.height * edge_limit / long_edge)),
                        )
                    copies.append(_ImageCopy(
                        target=block, source=source, format=format, digest=sha256(raw).digest(),
                        original_bytes=len(raw), fitted_size=fitted_size, primary_only=primary_only,
                        sent_bytes=None if primary_only or resize else len(raw), sent_size=source.size,
                    ))
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                logger.info("Inline image preparation skipped: type={}", type(exc).__name__)

        if not copies:
            return body

        # Required sizing and format conversions apply even when the batch fits the byte budget.
        copies.sort(key=lambda image: image.original_bytes, reverse=True)
        sent_bytes = total_bytes
        steps = ((85, 1.0), (75, 1.0), (65, 1.0), (65, 0.85), (65, 0.75), (65, 0.65), (65, 0.5))
        for quality, scale in steps:
            for image in copies:
                if sent_bytes <= byte_budget and image.sent_bytes is not None:
                    continue
                before_bytes = len(image.target.url)
                image.encode(quality, scale)
                sent_bytes += len(image.target.url) - before_bytes
            if sent_bytes <= byte_budget:
                break
        logger.info(
            "Inline images prepared: count={} encoded_bytes_before={} "
            "encoded_bytes_after={} budget={} budget_met={} images={}",
            len(blocks), total_bytes, sent_bytes, byte_budget, sent_bytes <= byte_budget,
            [{
                "before_size": image.source.size, "after_size": image.sent_size,
                "before_bytes": image.original_bytes, "after_bytes": image.sent_bytes,
            } for image in copies[:16]],
        )
        return prepared
    finally:
        for image in copies:
            image.source.close()
