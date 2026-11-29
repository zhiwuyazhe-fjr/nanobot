from __future__ import annotations

import asyncio
import base64
import io
import os
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, isqrt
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


@dataclass
class _ImageCopy:
    target: _InlineImage
    source: Image.Image
    format: str
    original_bytes: int
    original_size: tuple[int, int]
    sent_bytes: int
    sent_size: tuple[int, int]

    def encode(self, quality: int, scale: float, *, must_resize: bool) -> None:
        if self.format == "PNG" and scale == 1 and quality != 85:
            return
        image = self.source
        if scale < 1:
            if self.target.detail == "original":
                return
            image = image.resize(  # pyright: ignore[reportUnknownMemberType]
                (ceil(image.width * scale), ceil(image.height * scale)),
                Image.Resampling.LANCZOS,
            )
        output = io.BytesIO()
        image.save(output, format=self.format, quality=quality, optimize=True)
        raw = output.getvalue()
        # A heavily compressed original can grow when resized and still needs the pixel cap.
        if must_resize or len(raw) < self.sent_bytes:
            self.sent_bytes = len(raw)
            self.sent_size = image.size
            mime = "image/png" if self.format == "PNG" else "image/jpeg"
            self.target.container[self.target.key] = f"data:{mime};base64,{base64.b64encode(raw).decode()}"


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
                    edge_limit = max_edge or _default_long_edge(original.size)
                    resize = block.detail != "original" and max(original.size) > edge_limit
                    compress = total_bytes > byte_budget and len(block.url) > small_image_bytes
                    if not (resize or compress):
                        continue
                    if getattr(original, "is_animated", False) is True:
                        continue
                    # Preserve PNG pixels and transparency instead of flattening them into JPEG.
                    format = "PNG" if (
                        original.format == "PNG" or "A" in original.getbands()
                        or "transparency" in original.info
                    ) else "JPEG"
                    source = ImageOps.exif_transpose(original)
                    if format == "JPEG" and source.mode != "RGB":
                        source = source.convert("RGB")
                    size = source.size
                    if resize:
                        source.thumbnail((edge_limit, edge_limit), Image.Resampling.LANCZOS)
                    copies.append(_ImageCopy(block, source, format, len(raw), size, len(raw), size))
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                logger.info("Inline image preparation skipped: type={}", type(exc).__name__)

        if not copies:
            return body

        # Fit every oversized still even if an earlier image satisfied the batch byte target.
        copies.sort(key=lambda image: image.original_bytes, reverse=True)
        sent_bytes = total_bytes
        steps = ((85, 1.0), (75, 1.0), (65, 1.0), (65, 0.85), (65, 0.75), (65, 0.65), (65, 0.5))
        for quality, scale in steps:
            for image in copies:
                must_resize = max(image.sent_size) > max(image.source.size)
                if sent_bytes <= byte_budget and not must_resize:
                    continue
                before_bytes = len(image.target.url)
                image.encode(quality, scale, must_resize=must_resize)
                sent_bytes += len(image.target.url) - before_bytes
            if sent_bytes <= byte_budget:
                break
        logger.info(
            "Inline images prepared: count={} encoded_bytes_before={} "
            "encoded_bytes_after={} budget={} budget_met={} images={}",
            len(blocks), total_bytes, sent_bytes, byte_budget, sent_bytes <= byte_budget,
            [{
                "before_size": image.original_size, "after_size": image.sent_size,
                "before_bytes": image.original_bytes, "after_bytes": image.sent_bytes,
            } for image in copies[:16]],
        )
        return prepared
    finally:
        for image in copies:
            image.source.close()
