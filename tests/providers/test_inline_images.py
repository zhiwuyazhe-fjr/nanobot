from __future__ import annotations

import base64
import io
import json
import random
from types import SimpleNamespace

import pytest
from aiohttp import web
from PIL import Image, ImageDraw

from nanobot.providers.anthropic_provider import AnthropicProvider
from nanobot.providers.azure_openai_provider import AzureOpenAIProvider
from nanobot.providers.base import ProviderCallContext
from nanobot.providers.bedrock_provider import BedrockProvider
from nanobot.providers.github_copilot_provider import GitHubCopilotProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import ModelAPICapabilities, find_by_name
from nanobot.providers.xai_grok_provider import XAIGrokProvider
from nanobot.session.image_attachments import persist_user_image_blocks
from nanobot.session.manager import Session


@pytest.fixture(scope="module")
def image_blocks():
    noise = random.Random(234).randbytes(900 * 1800)
    screenshot = Image.frombytes("L", (900, 1800), noise).point(lambda x: 240 + x // 16)
    jpeg = io.BytesIO()
    screenshot.save(jpeg, "JPEG", quality=95)
    transparent = io.BytesIO()
    Image.new("RGBA", (700, 700), (20, 60, 100, 80)).save(transparent, "PNG", compress_level=0)
    thumbnail = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(thumbnail, "JPEG", quality=95)
    images = [("jpeg", jpeg.getvalue())] * 3 + [("png", transparent.getvalue()), ("jpeg", thumbnail.getvalue())]
    return [
        {"type": "image_url", "image_url": {
            "url": f"data:image/{mime};base64,{base64.b64encode(raw).decode()}",
        }}
        for mime, raw in images
    ]


def _messages(blocks):
    return [{"role": "user", "content": [{"type": "text", "text": "Read these images."}, *blocks]}]


def _mpf_jpeg(size, *, hdr_xmp=False, quality=35):
    red = Image.frombytes("L", size, random.Random(6805).randbytes(size[0] * size[1]))
    primary = Image.merge("RGB", (red, Image.new("L", size, 110), Image.new("L", size, 35)))
    gain_map = Image.new("L", (16, 16), 245)
    xmp = (
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" '
        b'hdrgm:Version="1.0"/></rdf:RDF>'
    )
    data = io.BytesIO()
    primary.save(data, "MPO", save_all=True, append_images=[gain_map], quality=quality,
                 xmp=xmp if hdr_xmp else b"")
    return data.getvalue()


@pytest.fixture
async def image_peer(monkeypatch):
    requests = []
    reject = {"images": False, "text": False}

    async def handle(request):
        body = await request.json()
        requests.append((request.path, body))
        if request.path.endswith("responses"):
            has_images = "input_image" in json.dumps(body["input"])
            if reject["images"] and (has_images or reject["text"]):
                return web.json_response({"error": {
                    "type": "invalid_request_error", "code": "unsupported_image",
                    "message": "This Responses API does not support input_image.",
                }}, status=400)
            output = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "answer", "annotations": []}]}]
            response = {
                "id": f"resp_{len(requests)}", "object": "response", "created_at": 1,
                "status": "completed", "model": body["model"], "output": output,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            }
            events = [
                {"type": "response.output_text.delta", "delta": "answer"},
                {"type": "response.output_item.done", "output_index": 0, "item": output[0]},
                {"type": "response.completed", "response": response},
            ]
        elif request.path.endswith("messages"):
            response = {
                "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": "answer"}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5},
            }
            events = [
                {"type": "message_start", "message": {**response, "content": [], "stop_reason": None}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "answer"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 5}},
                {"type": "message_stop"},
            ]
        else:
            response = {
                "id": "chat_1", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            events = [{
                "id": "chat_1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}],
            }]
        if not body.get("stream"):
            return web.json_response(response)
        data = "".join(f"event: {event.get('type', 'message')}\ndata: {json.dumps(event)}\n\n" for event in events)
        return web.Response(text=data, content_type="text/event-stream")

    async def token(_request):
        return web.json_response({"token": "copilot-fixture", "expires_at": 4_000_000_000})

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_post("/{path:.*}", handle)
    app.router.add_get("/copilot_token", token)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", requests, reject
    finally:
        await runner.cleanup()


def _provider(adapter, url, monkeypatch):
    if adapter == "azure":
        return AzureOpenAIProvider(api_key="fixture", api_base=url, default_model="gpt-5.4")
    if adapter == "anthropic":
        return AnthropicProvider(api_key="fixture", api_base=url)
    if adapter == "copilot":
        monkeypatch.setenv("NANOBOT_COPILOT_BASE_URL", f"{url}/v1")
        monkeypatch.setenv("NANOBOT_COPILOT_TOKEN_URL", f"{url}/copilot_token")
        monkeypatch.setattr("nanobot.providers.github_copilot_provider._load_github_token",
                            lambda: SimpleNamespace(access="github-fixture"))
        return GitHubCopilotProvider(default_model="github-copilot/gpt-5.4-mini")
    if adapter == "xai":
        monkeypatch.setattr("nanobot.providers.xai_grok_provider.DEFAULT_XAI_GROK_URL", f"{url}/v1/responses")
        monkeypatch.setattr("nanobot.providers.xai_grok_provider.get_xai_oauth_token",
                            lambda **_: SimpleNamespace(access="xai-fixture"))
        return XAIGrokProvider(extra_body={"tools": []})
    spec = find_by_name("deepseek" if adapter == "deepseek" else "openai")
    return OpenAICompatProvider(
        api_key="fixture", api_base=f"{url}/v1", spec=spec,
        default_model="deepseek-v4-flash-vision-exp" if adapter == "deepseek" else "gpt-5.4",
        model_api=ModelAPICapabilities(("chat_completions",), "chat_completions") if adapter == "chat"
        else ModelAPICapabilities(("responses",), "responses") if adapter != "deepseek" else None,
        extra_body={"tools": []},
    )


def _received_images(body):
    images = []
    for item in body.get("input", body.get("messages", [])):
        content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block["type"] == "input_image":
                images.append(base64.b64decode(block["image_url"].split(",", 1)[1]))
            elif block["type"] == "image_url":
                images.append(base64.b64decode(block["image_url"]["url"].split(",", 1)[1]))
            elif block["type"] == "image":
                images.append(base64.b64decode(block["source"]["data"]))
    return images


def _assert_prepared(images, blocks):
    assert len(images) == 5
    assert sum(4 * ((len(raw) + 2) // 3) + len("data:image/jpeg;base64,") for raw in images) <= 1_000_000
    for raw in images[:3]:
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (900, 1800)
    with Image.open(io.BytesIO(images[3])) as image:
        assert image.mode == "RGBA"
        assert image.size == (700, 700)
        assert image.getpixel((0, 0)) == (20, 60, 100, 80)
    assert images[4] == base64.b64decode(blocks[4]["image_url"]["url"].split(",", 1)[1])


@pytest.mark.parametrize("adapter", ["openai", "azure", "deepseek", "copilot", "xai", "chat", "anthropic"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_providers_prepare_image_copies(image_peer, image_blocks, monkeypatch, adapter, streaming):
    url, requests, _ = image_peer
    provider = _provider(adapter, url, monkeypatch)
    messages = _messages(image_blocks)
    original = json.dumps(messages)
    try:
        call = provider.chat_stream if streaming else provider.chat
        result = await call(messages)
        assert result.content == "answer"
        assert result.finish_reason == "stop"
        assert len(requests) == 1
        _assert_prepared(_received_images(requests[0][1]), image_blocks)
        assert json.dumps(messages) == original
    finally:
        await provider.aclose()


@pytest.mark.parametrize("byte_budget", [None, 500_000], ids=["defaults", "lower-byte-budget"])
async def test_chat_sends_phone_photo_within_image_limits(image_peer, monkeypatch, byte_budget):
    url, requests, _ = image_peer
    monkeypatch.delenv("NANOBOT_INLINE_IMAGE_MAX_EDGE", raising=False)
    if byte_budget is None:
        monkeypatch.delenv("NANOBOT_INLINE_IMAGE_BYTE_BUDGET", raising=False)
    else:
        monkeypatch.setenv("NANOBOT_INLINE_IMAGE_BYTE_BUDGET", str(byte_budget))
    size = (1008, 756)
    texture = Image.frombytes("L", size, random.Random(29).randbytes(size[0] * size[1]))
    photo = texture.resize((4032, 3024), Image.Resampling.BILINEAR).convert("RGB")
    jpeg = io.BytesIO()
    photo.save(jpeg, "JPEG", quality=90)
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode()
    messages = _messages([{"type": "image_url", "image_url": {"url": data_url}}])
    provider = _provider("chat", url, monkeypatch)
    try:
        result = await provider.chat(messages)
        assert result.content == "answer"
        sent_url = requests[0][1]["messages"][0]["content"][-1]["image_url"]["url"]
        assert len(sent_url) <= (byte_budget or 1_000_000)
        with Image.open(io.BytesIO(_received_images(requests[0][1])[0])) as sent:
            assert max(sent.size) <= 2048
            assert sent.width / sent.height == pytest.approx(4 / 3, rel=0.002)
        assert messages[0]["content"][-1]["image_url"]["url"] == data_url
    finally:
        await provider.aclose()


@pytest.mark.parametrize("max_edge", [1568, 2048])
async def test_responses_fits_low_byte_images_and_honors_original_detail(image_peer, monkeypatch, max_edge):
    url, requests, _ = image_peer
    monkeypatch.setenv("NANOBOT_INLINE_IMAGE_MAX_EDGE", str(max_edge))
    png = io.BytesIO()
    Image.new("RGBA", (1200, 4000), (35, 90, 140, 128)).save(png, "PNG")
    data_url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    messages = _messages([
        {"type": "image_url", "image_url": {"url": data_url, "detail": detail}}
        for detail in ("auto", "high", "original")
    ])
    provider = _provider("openai", url, monkeypatch)
    try:
        assert (await provider.chat(messages)).content == "answer"
        first, second, original = _received_images(requests[0][1])
        for raw in (first, second):
            with Image.open(io.BytesIO(raw)) as sent:
                assert sent.height == max_edge
                assert sent.getpixel((0, 0))[-1] == 128
        assert original == png.getvalue()
    finally:
        await provider.aclose()


@pytest.mark.parametrize(("size", "quality", "detail"), [
    ((152, 140), 35, "auto"), ((152, 140), 35, "original"), ((2400, 1800), 90, "auto"),
], ids=["tiny", "original-resolution", "over-budget"])
async def test_chat_sends_only_the_primary_jpeg_of_an_mpf_still(
    image_peer, monkeypatch, size, quality, detail,
):
    url, requests, _ = image_peer
    monkeypatch.setenv("NANOBOT_INLINE_IMAGE_MAX_EDGE", "64" if detail == "original" else "2048")
    monkeypatch.delenv("NANOBOT_INLINE_IMAGE_BYTE_BUDGET", raising=False)
    original = _mpf_jpeg(size, quality=quality)
    with Image.open(io.BytesIO(original)) as image:
        assert image.format == "MPO" and image.n_frames == 2
    data_url = "data:image/jpeg;base64," + base64.b64encode(original).decode()
    messages = _messages([{"type": "image_url", "image_url": {"url": data_url, "detail": detail}}])
    provider = _provider("chat", url, monkeypatch)
    try:
        assert (await provider.chat(messages)).content == "answer"
        sent, = _received_images(requests[0][1])
        with Image.open(io.BytesIO(sent)) as image:
            assert image.format == "JPEG" and "mp" not in image.info
            assert sent.count(b"\xff\xd8") == 1
            if size == (152, 140):
                assert image.size == size
            else:
                assert max(image.size) <= 2048
            _, green, blue = image.getpixel((image.width // 2, image.height // 2))
            assert green > blue + 25  # The secondary image is grayscale.
        assert messages[0]["content"][-1]["image_url"]["url"] == data_url
    finally:
        await provider.aclose()


async def test_text_followup_prepares_stored_mpf_and_preserves_animation(image_peer, monkeypatch):
    url, requests, _ = image_peer
    original = _mpf_jpeg((152, 140), hdr_xmp=True)
    with Image.open(io.BytesIO(original)) as image:
        # Pillow exposes Ultra HDR as JPEG even when it carries a second MPF picture.
        assert image.format == "JPEG" and "mp" in image.info
    gif = io.BytesIO()
    Image.new("RGB", (300, 200), "red").save(
        gif, "GIF", save_all=True, append_images=[Image.new("RGB", (300, 200), "blue")], duration=100,
    )
    blocks = [
        {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{base64.b64encode(raw).decode()}"}}
        for mime, raw in [("jpeg", original), ("gif", gif.getvalue())]
    ]
    session = Session(key="websocket:mpf-followup")
    session.add_message("user", persist_user_image_blocks(blocks))
    session.add_message("user", "Continue this topic")
    monkeypatch.setenv("NANOBOT_INLINE_IMAGE_MAX_EDGE", "256")
    monkeypatch.delenv("NANOBOT_INLINE_IMAGE_BYTE_BUDGET", raising=False)
    provider = _provider("chat", url, monkeypatch)
    try:
        history = session.get_history()
        assert (await provider.chat(history)).content == "answer"
        wire = requests[0][1]
        assert "Continue this topic" in json.dumps(wire["messages"])
        photo, animation = _received_images(wire)
        with Image.open(io.BytesIO(photo)) as image:
            assert image.format == "JPEG" and "mp" not in image.info
            assert photo.count(b"\xff\xd8") == 1
        assert animation == gif.getvalue()
        assert session.get_history()[0]["content"][0]["image_url"] == blocks[0]["image_url"]
    finally:
        await provider.aclose()


@pytest.mark.parametrize("size", [(1170, 8000), (8000, 1170)], ids=["scrolling-screenshot", "panorama"])
async def test_chat_keeps_short_axis_detail_within_pixel_budget(image_peer, monkeypatch, size):
    url, requests, _ = image_peer
    monkeypatch.delenv("NANOBOT_INLINE_IMAGE_MAX_EDGE", raising=False)
    monkeypatch.delenv("NANOBOT_INLINE_IMAGE_BYTE_BUDGET", raising=False)
    screenshot = Image.new("L", size, 255)
    draw = ImageDraw.Draw(screenshot)
    for y in range(12, screenshot.height, 36):
        draw.text((16, y), f"Order {y:04d}   Payment received", fill=20, font_size=22)
    png = io.BytesIO()
    screenshot.save(png, "PNG")
    data_url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    assert len(data_url) < 1_000_000
    provider = _provider("chat", url, monkeypatch)
    try:
        result = await provider.chat(_messages([{"type": "image_url", "image_url": {"url": data_url}}]))
        assert result.content == "answer"
        with Image.open(io.BytesIO(_received_images(requests[0][1])[0])) as sent:
            assert min(sent.size) >= 768
            assert sent.width * sent.height <= 2048**2
            assert sent.width / sent.height == pytest.approx(size[0] / size[1], rel=0.002)
    finally:
        await provider.aclose()


@pytest.mark.parametrize("streaming", [False, True])
async def test_bedrock_prepares_images_before_native_conversion(image_blocks, streaming):
    class Client:
        requests = []

        def converse(self, **body):
            self.requests.append(body)
            return {"output": {"message": {"content": [{"text": "answer"}]}}, "stopReason": "end_turn"}

        def converse_stream(self, **body):
            self.requests.append(body)
            return {"stream": iter([
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "answer"}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ])}

    client = Client()
    provider = BedrockProvider(client=client)
    messages = _messages(image_blocks)
    original = json.dumps(messages)
    result = await (provider.chat_stream if streaming else provider.chat)(messages)
    assert result.content == "answer"
    images = [block["image"]["source"]["bytes"] for message in client.requests[0]["messages"]
              for block in message["content"] if "image" in block]
    _assert_prepared(images, image_blocks)
    assert json.dumps(messages) == original


@pytest.mark.parametrize("streaming", [False, True])
async def test_responses_image_rejection_preserves_input_and_original_error(
    image_peer, image_blocks, monkeypatch, streaming,
):
    url, requests, reject = image_peer
    provider = _provider("azure", url, monkeypatch)
    messages = _messages(image_blocks)
    try:
        first = await provider.chat(messages)
        assert first.provider_state is not None
        pending = {"role": "user", "content": "Continue."}
        messages.extend([{"role": "assistant", "content": first.content}, pending])
        original = json.dumps(messages)
        reject["images"] = True
        call = provider.chat_stream_with_retry if streaming else provider.chat_with_retry
        result = await call(messages, provider_context=ProviderCallContext(
            session_id="image-rejection", conversation_state=first.provider_state.with_pending_messages([pending]),
        ))
        assert result.finish_reason == "error"
        assert result.error_status_code == 400
        assert len(requests) == 2
        assert "input_image" in json.dumps(requests[1][1]["input"])
        assert json.dumps(messages) == original
    finally:
        await provider.aclose()


@pytest.mark.parametrize("streaming", [False, True])
async def test_auto_responses_fallback_keeps_prepared_images(image_peer, image_blocks, monkeypatch, streaming):
    url, requests, reject = image_peer
    provider = _provider("deepseek", url, monkeypatch)
    reject["images"] = True
    try:
        result = await (provider.chat_stream if streaming else provider.chat)(_messages(image_blocks))
        assert result.content == "answer"
        assert [path for path, _ in requests] == ["/v1/responses", "/v1/chat/completions"]
        for _, body in requests:
            _assert_prepared(_received_images(body), image_blocks)
    finally:
        await provider.aclose()


@pytest.mark.parametrize("streaming", [False, True])
async def test_model_metadata_does_not_override_preset_image_policy(image_peer, image_blocks, streaming):
    url, requests, _ = image_peer
    provider = OpenAICompatProvider(
        api_key="fixture", api_base=f"{url}/v1", spec=find_by_name("deepseek"),
        default_model="deepseek-v4-pro", extra_body={"tools": []},
    )
    try:
        result = await (provider.chat_stream if streaming else provider.chat)(_messages(image_blocks))
        assert result.content == "answer"
        _assert_prepared(_received_images(requests[0][1]), image_blocks)
        assert "Read these images." in json.dumps(requests[0][1])
    finally:
        await provider.aclose()


async def test_tool_followup_reuses_encodes_and_new_image_rechecks_budget(image_blocks, monkeypatch):
    from nanobot.providers import images

    monkeypatch.setattr(images, "_encode_cache", images._EncodeCache())
    saves = []
    save = Image.Image.save

    def count_save(image, fp, format=None, **params):
        saves.append((format, params.get("optimize")))
        return save(image, fp, format=format, **params)

    monkeypatch.setattr(Image.Image, "save", count_save)
    # A single uncompressed transparent screenshot exceeds the transport budget.
    original = _messages([image_blocks[3]])
    first = await images.prepare_message_images(original)
    assert ("PNG", True) in saves
    saves.clear()
    tool = {"role": "tool", "tool_call_id": "1", "content": "done"}
    followup = await images.prepare_message_images([*original, tool])
    assert followup == [*first, tool] and not saves
    expanded = [*original, tool, *_messages(image_blocks[:3])]
    hot = await images.prepare_message_images(expanded)
    assert ("JPEG", True) in saves
    monkeypatch.setattr(images, "_encode_cache", images._EncodeCache())
    assert await images.prepare_message_images(expanded) == hot


def test_encode_cache_bounds_and_lru():
    from nanobot.providers.images import _EncodeCache

    cache = _EncodeCache(limit=1028)
    a, b, c = [(x, "JPEG", (32, 32), 85) for x in (b"a", b"b", b"c")]
    cache.put(a, (3, ""))  # Not smaller than the original; still charge metadata.
    cache.put(b, (2, "xx"))
    assert cache.get(a) == (3, "")
    cache.put(c, (4, "xxxx"))
    assert cache.get(b) is None and cache.get(c) == (4, "xxxx")
    cache.put(b, (800, "x" * 1024))
    assert cache.get(b) is None and cache.size == cache.limit
