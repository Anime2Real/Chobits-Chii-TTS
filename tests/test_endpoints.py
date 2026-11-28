"""tools/server.py 端点级测试：TestClient + 内存假引擎（不触真实 :9882）。"""
import asyncio
import ctypes
import ctypes.util
import io
import os
import struct
import tempfile
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

import server
from conftest import API_KEY, make_wav

AUTH = {"Authorization": "Bearer " + API_KEY}
# 短探测/默认 WAV 路径要求真实 PCM 帧：假引擎默认返回 0.05s 非静音 PCM
FAKE_PCM = b"\x01\x00" * 1600


class FakeUpstream:
    """httpx 流式响应替身：_proxy_to_engine / _engine_stream_first 用到的最小面。"""

    def __init__(self, status_code=200, chunks=None, content_type="audio/wav"):
        self.status_code = status_code
        self._chunks = [make_wav(FAKE_PCM)] if chunks is None else list(chunks)
        self.headers = {"content-type": content_type}
        self.closed = False

    @property
    def content(self):
        return b"".join(self._chunks)

    async def aiter_raw(self):
        for chunk in self._chunks:
            yield chunk

    async def aread(self):
        return b"".join(self._chunks)

    async def aclose(self):
        self.closed = True


class FakeEngineClient:
    """httpx.AsyncClient 替身：记录 build_request 参数供断言，send 返回假上游或抛异常。"""

    def __init__(self, upstream=None, exc=None, upstreams=None):
        self.requests = []
        self.upstream = upstream or FakeUpstream()
        self.upstreams = list(upstreams or [])
        self.exc = exc

    def build_request(self, method, url, **kwargs):
        self.requests.append({"method": method, "url": url, "kwargs": kwargs})
        return self.requests[-1]

    def _next_upstream(self):
        return self.upstreams.pop(0) if self.upstreams else self.upstream

    async def send(self, req, stream=False):
        if self.exc is not None:
            raise self.exc
        return self._next_upstream()

    async def post(self, url, **kwargs):
        self.requests.append({"method": "POST", "url": url, "kwargs": kwargs})
        return self._next_upstream()


@pytest.fixture
def client():
    with TestClient(server.APP) as c:
        yield c


@pytest.fixture
def fake_engine(monkeypatch):
    engine = FakeEngineClient()
    monkeypatch.setattr(server, "_client", engine)
    return engine


def _wav_data_offset(body: bytes) -> int:
    assert body[:4] == b"RIFF" and body[8:12] == b"WAVE"
    offset = body.find(b"data", 12, 128)
    assert offset > 0
    return offset


def _placeholder_wav(pcm: bytes, rate: int = 32000) -> bytes:
    """0xFFFFFFFF 占位头 + PCM（?stream=1 路径同款头）."""
    header = bytearray(make_wav(b"", rate=rate))
    offset = header.find(b"data")
    struct.pack_into("<I", header, 4, 0xFFFFFFFF)
    struct.pack_into("<I", header, offset + 4, 0xFFFFFFFF)
    return bytes(header) + pcm


def _zero_channel_wav() -> bytes:
    header = bytearray(make_wav(b""))
    struct.pack_into("<H", header, 22, 0)  # fmt chunk 的 channels 字段
    return bytes(header)


class _SFInfo(ctypes.Structure):
    _fields_ = [("frames", ctypes.c_int64), ("samplerate", ctypes.c_int),
                ("channels", ctypes.c_int), ("format", ctypes.c_int),
                ("sections", ctypes.c_int), ("seekable", ctypes.c_int)]


_SNDFILE = ctypes.util.find_library("sndfile")


def _libsndfile_read_frames(data: bytes) -> tuple[int, int]:
    """用系统 libsndfile 读临时 WAV，返回 (头声明帧数, 实际读出帧数)."""
    assert _SNDFILE, "libsndfile not available"
    lib = ctypes.CDLL(_SNDFILE)
    lib.sf_open.restype = ctypes.c_void_p
    lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_SFInfo)]
    lib.sf_readf_short.restype = ctypes.c_int64
    lib.sf_readf_short.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_short),
                                   ctypes.c_int64]
    lib.sf_close.argtypes = [ctypes.c_void_p]
    lib.sf_strerror.restype = ctypes.c_char_p
    lib.sf_strerror.argtypes = [ctypes.c_void_p]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        info = _SFInfo()
        handle = lib.sf_open(path.encode(), 0x10, ctypes.byref(info))  # SFM_READ
        assert handle, lib.sf_strerror(None).decode(errors="replace")
        try:
            buf = (ctypes.c_short * info.frames)()
            read = lib.sf_readf_short(handle, buf, info.frames)
        finally:
            lib.sf_close(handle)
        return info.frames, read
    finally:
        os.unlink(path)


# --- 鉴权 --------------------------------------------------------------------

def test_speech_no_key_401(client):
    resp = client.post("/v1/tts/speech", json={"input": "hi", "voice": "chii"})
    assert resp.status_code == 401


def test_speech_wrong_key_401(client):
    resp = client.post("/v1/tts/speech", json={"input": "hi", "voice": "chii"},
                       headers={"Authorization": "Bearer wrong-key"})
    assert resp.status_code == 401


def test_speech_query_api_key_no_longer_accepted(client):
    resp = client.post("/v1/tts/speech?api_key=" + API_KEY,
                       json={"input": "hi", "voice": "chii"})
    assert resp.status_code == 401


def test_tts_get_query_api_key_no_longer_accepted(client):
    resp = client.get("/tts", params={"text": "hi", "api_key": API_KEY})
    assert resp.status_code == 401


def test_models_requires_key(client):
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=AUTH).status_code == 200


def test_healthz_is_open(client, fake_engine):
    # /healthz 免鉴权浅探活（与 ASR 门面对齐）：无 key / 错 key 都 200，不暴露引擎指纹
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model": "chii-tts"}
    assert client.get("/healthz", headers={"Authorization": "Bearer wrong"}).status_code == 200
    # 不触引擎（浅探活无 GPU 成本）
    assert not fake_engine.requests


def test_healthz_deep_requires_key(client, fake_engine):
    # 深探测是真实合成（有 GPU 成本），配置 key 后与其余端点一样须带
    assert client.get("/healthz/deep").status_code == 401
    assert client.get("/healthz/deep", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/healthz/deep", headers=AUTH).status_code in (200, 503)


def test_no_auth_mode_allows_models_and_speech(client, fake_engine, monkeypatch):
    # 未配置 CHII_TTS_API_KEY 时不鉴权：无需 Authorization 即可调用
    monkeypatch.setattr(server, "_auth", None)
    assert client.get("/v1/models").status_code == 200
    resp = client.get("/tts", params={"text": "こんにちは"})
    assert resp.status_code == 200
    assert len(fake_engine.requests) == 1


def test_no_auth_mode_allows_deep_healthz(client, fake_engine, monkeypatch):
    # 深探测无 key 时同样放行：状态码只反映引擎健康，不因免鉴权变成 401
    monkeypatch.setattr(server, "_auth", None)
    resp = client.get("/healthz/deep")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "ref_ready" in resp.json()
    assert len(fake_engine.requests) == 1


# --- 限流 --------------------------------------------------------------------

def test_rate_limit_429(client, monkeypatch):
    # 鉴权失败也计桶：小限额下前两次 401，第三次 429
    monkeypatch.setattr(server, "RATE_LIMIT", 2)
    assert client.post("/v1/tts/speech", json={"input": "hi"}).status_code == 401
    assert client.post("/v1/tts/speech", json={"input": "hi"}).status_code == 401
    resp = client.post("/v1/tts/speech", json={"input": "hi"})
    assert resp.status_code == 429
    assert resp.json()["message"] == "rate limit exceeded"


def test_rate_limit_does_not_count_other_paths(client, monkeypatch):
    monkeypatch.setattr(server, "RATE_LIMIT", 1)
    client.get("/v1/models")
    client.get("/v1/models")
    # /v1/models 不限流，只计 /tts 与 /v1/tts/speech
    assert client.post("/v1/tts/speech", json={"input": "hi"}).status_code == 401
    assert client.post("/v1/tts/speech", json={"input": "hi"}).status_code == 429


# --- 引擎错误通用化（与 ASR 门面对齐：错误体脱敏，细节只进服务端日志） -------------

def test_tts_engine_4xx_body_sanitized(client, monkeypatch):
    # 引擎 4xx 响应体原样透传会泄漏容器内路径等细节：改写为通用拒绝体，保留状态码语义
    upstream = FakeUpstream(status_code=422,
                            chunks=[b"engine detail: /container/path leaked"],
                            content_type="application/json")
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))
    resp = client.get("/tts", params={"text": "hi"}, headers=AUTH)
    assert resp.status_code == 422  # 保留引擎 4xx 状态码语义
    assert resp.json() == {"message": "speech request rejected"}
    assert "container" not in resp.text  # 引擎内部细节不外泄


def test_tts_engine_5xx_becomes_generic_502(client, monkeypatch):
    upstream = FakeUpstream(status_code=500,
                            chunks=[b"Internal: /app/engine/secret.py traceback"],
                            content_type="application/json")
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))
    resp = client.get("/tts", params={"text": "hi"}, headers=AUTH)
    assert resp.status_code == 502
    assert resp.json() == {"message": "tts engine error"}
    assert "secret" not in resp.text


def test_tts_engine_unreachable_502_generic(client, monkeypatch):
    # 上游不可达对齐 ASR：502 + 通用文案（此前 503 "tts engine unavailable" 含服务名指纹）
    monkeypatch.setattr(server, "_client", FakeEngineClient(exc=httpx.ConnectError("refused")))
    resp = client.get("/tts", params={"text": "hi"}, headers=AUTH)
    assert resp.status_code == 502
    assert resp.json() == {"error": "upstream error: ConnectError"}
    assert "tts" not in resp.text.lower()


def test_speech_wav_upstream_unreachable_502(client, monkeypatch):
    # wav 流式预读首块即上游不可达：状态码同样对齐 502（此前 503）
    monkeypatch.setattr(server, "_client", FakeEngineClient(exc=httpx.ConnectError("refused")))
    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 502
    assert resp.json() == {"message": "tts engine error"}


# --- 端点 → 引擎参数断言 ------------------------------------------------------

def test_tts_get_streaming_forwards_batch_size_1(client, fake_engine):
    resp = client.get("/tts", params={"text": "こんにちは", "streaming_mode": "2"},
                      headers=AUTH)
    assert resp.status_code == 200
    assert len(fake_engine.requests) == 1
    req = fake_engine.requests[0]
    assert req["method"] == "GET" and req["url"] == "/tts"
    params = dict(req["kwargs"]["params"])
    assert params["batch_size"] == 1
    assert params["streaming_mode"] == "2"


def test_tts_get_non_streaming_forwards_default_batch_size(client, fake_engine):
    resp = client.get("/tts", params={"text": "こんにちは"}, headers=AUTH)
    assert resp.status_code == 200
    params = dict(fake_engine.requests[0]["kwargs"]["params"])
    assert params["batch_size"] == 5


def test_tts_get_api_key_param_not_forwarded(client, fake_engine):
    # 即使带了合法 Bearer，query 里的 api_key 也不透传给引擎
    resp = client.get("/tts", params={"text": "hi", "api_key": "whatever"}, headers=AUTH)
    assert resp.status_code == 200
    params = dict(fake_engine.requests[0]["kwargs"]["params"])
    assert "api_key" not in params


def test_tts_post_streaming_forwards_batch_size_1(client, fake_engine):
    resp = client.post("/tts", json={"text": "hi", "streaming_mode": 2, "batch_size": 12},
                       headers=AUTH)
    assert resp.status_code == 200
    payload = fake_engine.requests[0]["kwargs"]["json"]
    assert payload["batch_size"] == 1


def test_speech_wav_streams_with_batch_size_1(client, fake_engine):
    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    payload = fake_engine.requests[0]["kwargs"]["json"]
    assert payload["batch_size"] == 1
    assert payload["streaming_mode"] == 2
    assert payload["media_type"] == "wav"


# --- wav 默认路径：真实 RIFF/data 长度 + 帧数（修引擎流式 data=0 头透传） --------

def test_speech_wav_default_repairs_zero_data_header(client, monkeypatch):
    # 引擎流式首块是 44 字节 data=0 头；默认路径必须整包回填真实长度，
    # 否则 Python wave/libsndfile 只认头里的 0 帧（实测 bug）
    pcm = b"\x11\x00" * 8000
    upstream = FakeUpstream(chunks=(make_wav(b""), pcm[:6000], pcm[6000:]))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    body = resp.content
    assert resp.headers["content-length"] == str(len(body))
    offset = _wav_data_offset(body)
    assert struct.unpack_from("<I", body, 4)[0] == len(body) - 8
    assert struct.unpack_from("<I", body, offset + 4)[0] == len(body) - (offset + 8)
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.getnframes() == len(pcm) // 2
        assert w.readframes(w.getnframes()) == pcm


@pytest.mark.skipif(not _SNDFILE, reason="libsndfile not installed")
def test_speech_wav_default_readable_by_libsndfile(client, monkeypatch):
    # 同一响应交给系统 libsndfile：头声明帧数与实际读出帧数都须非零且一致
    pcm = b"\x22\x00" * 12000
    upstream = FakeUpstream(chunks=(make_wav(b""), pcm))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    frames, read = _libsndfile_read_frames(resp.content)
    assert frames == read == len(pcm) // 2


def test_speech_wav_default_merges_sentences_and_strips_headers(client, monkeypatch):
    # 双句合并：后续句子的引擎头（含跨块拆分）必须剥掉，只保留一份真实长度头
    pcm1 = b"\x33\x00" * 4000
    pcm2 = b"\x44\x00" * 5000
    header = make_wav(b"")
    upstreams = [
        FakeUpstream(chunks=(header, pcm1)),
        # 第二句头拆成两块，验证 _read_stream_head 的跨块累积
        FakeUpstream(chunks=(header[:20], header[20:] + pcm2[:100], pcm2[100:])),
    ]
    engine = FakeEngineClient(upstreams=upstreams)
    monkeypatch.setattr(server, "_client", engine)

    resp = client.post("/v1/tts/speech",
                       json={"input": "こんにちは。さようなら。", "voice": "chii"},
                       headers=AUTH)
    assert resp.status_code == 200
    assert [r["kwargs"]["json"]["text"] for r in engine.requests] == ["こんにちは。", "さようなら。"]
    body = resp.content
    offset = _wav_data_offset(body)
    assert body[offset + 8:] == pcm1 + pcm2
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.getnframes() == (len(pcm1) + len(pcm2)) // 2


def test_speech_wav_default_skips_empty_leading_sentence(client, monkeypatch):
    # 首句引擎返回 200 头 + 空 PCM：不能把空帧当头，后续句子的音频仍须完整返回
    pcm = b"\x55\x00" * 3000
    upstreams = [
        FakeUpstream(chunks=(make_wav(b""),)),
        FakeUpstream(chunks=(make_wav(b""), pcm)),
    ]
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstreams=upstreams))

    resp = client.post("/v1/tts/speech",
                       json={"input": "こんにちは。さようなら。", "voice": "chii"},
                       headers=AUTH)
    assert resp.status_code == 200
    offset = _wav_data_offset(resp.content)
    assert resp.content[offset + 8:] == pcm
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.getnframes() == len(pcm) // 2


def test_speech_wav_default_header_split_inside_data_chunk(client, monkeypatch):
    # 块边界切在 data 标记与 4 字节长度字段之间：只等 data 标记会把长度字段当 PCM
    # 拼进音频（每句多 4 字节）；_read_stream_head 须等完整 data 块头
    pcm = b"\x11\x00" * 800
    header = make_wav(b"")
    upstream = FakeUpstream(chunks=(header[:40], header[40:] + pcm))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii"}, headers=AUTH)
    assert resp.status_code == 200
    offset = _wav_data_offset(resp.content)
    assert resp.content[offset + 8:] == pcm
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.getnframes() == len(pcm) // 2


def test_speech_wav_default_closes_all_upstreams(client, monkeypatch):
    # 多句串行合成：每句完成后都要关闭该句上游响应（不泄漏引擎连接）
    header = make_wav(b"")
    pcm1 = b"\x21\x00" * 1000
    pcm2 = b"\x22\x00" * 1000
    upstreams = [FakeUpstream(chunks=(header, pcm1)),
                 FakeUpstream(chunks=(header, pcm2))]
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstreams=upstreams))

    resp = client.post("/v1/tts/speech",
                       json={"input": "こんにちは。さようなら。", "voice": "chii"},
                       headers=AUTH)
    assert resp.status_code == 200
    assert [u.closed for u in upstreams] == [True, True]


def test_speech_wav_default_all_empty_502(client, monkeypatch):
    # 所有句子都只有 WAV 头、无 PCM：默认路径不再回 200 零帧 WAV
    upstreams = [
        FakeUpstream(chunks=(make_wav(b""),)),
        FakeUpstream(chunks=(make_wav(b""),)),
    ]
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstreams=upstreams))

    resp = client.post("/v1/tts/speech",
                       json={"input": "こんにちは。さようなら。", "voice": "chii"},
                       headers=AUTH)
    assert resp.status_code == 502
    assert resp.json() == {"message": "tts engine error"}
    assert not resp.content.startswith(b"RIFF")


def test_speech_wav_default_midstream_failure_502(client, monkeypatch):
    # 默认路径整包收集后才发响应：收流中途上游断开仍可回 502（而非 500 或截断 200）
    upstream = FakeUpstream(chunks=(make_wav(b""),))

    async def failing_stream():
        yield b"\x77\x00" * 100
        raise httpx.ReadError("boom")

    upstream.aiter_raw = failing_stream
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii"},
                       headers=AUTH)
    assert resp.status_code == 502
    assert resp.json() == {"message": "tts engine error"}
    # 上游异常已被 _append_pcm 转 502；在途信号量须随端点返回释放
    assert upstream.closed
    assert server._inflight_sem._value == server.MAX_INFLIGHT


def test_speech_wav_stream1_midstream_failure_releases_inflight(client, monkeypatch):
    # ?stream=1 已开始推流后上游断开：客户端收到中断（无法追改状态码），
    # 但上游连接与在途信号量都须释放
    upstream = FakeUpstream(chunks=(make_wav(b""),))

    async def failing_stream():
        yield b"\x77\x00" * 100
        raise httpx.ReadError("boom")

    upstream.aiter_raw = failing_stream
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    with pytest.raises(httpx.ReadError):
        client.post("/v1/tts/speech?stream=1",
                    json={"input": "テストです", "voice": "chii"}, headers=AUTH)
    assert upstream.closed
    assert server._inflight_sem._value == server.MAX_INFLIGHT


def test_speech_wav_stream1_keeps_placeholder_header(client, monkeypatch):
    # ?stream=1 是增量播放契约：保留 0xFFFFFFFF 占位头（客户端只定位 data 块），
    # wave 仍可从实际字节读出全部 PCM
    pcm = b"\x30\x75\xd0\x8a" * 4000  # 30000 / -30000 交替，_gain_pcm 不再增益
    upstream = FakeUpstream(chunks=(make_wav(b""), pcm[:2000], pcm[2000:]))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech?stream=1",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    body = resp.content
    assert "content-length" not in resp.headers  # 增量流式: chunked, 不预声明整包长度
    offset = _wav_data_offset(body)
    assert struct.unpack_from("<I", body, 4)[0] == 0xFFFFFFFF
    assert struct.unpack_from("<I", body, offset + 4)[0] == 0xFFFFFFFF
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.readframes(w.getnframes()) == pcm


def test_speech_wav_cosy_default_writes_real_length(client, monkeypatch):
    # Cosy 默认路径同样整包回填：引擎 0xFFFFFFFF 流式头只作分界，响应头写真实长度
    monkeypatch.setattr(server, "ENGINE_KIND", "cosy")
    pcm = b"\x66\x00" * 1000
    upstream = FakeUpstream(chunks=(_placeholder_wav(b""), pcm))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    offset = _wav_data_offset(resp.content)
    assert struct.unpack_from("<I", resp.content, 4)[0] == len(resp.content) - 8
    assert struct.unpack_from("<I", resp.content, offset + 4)[0] == \
        len(resp.content) - (offset + 8)
    assert resp.content[offset + 8:] == pcm
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.getnframes() == len(pcm) // 2


def test_speech_wav_cosy_stream1_uses_normalized_path(client, monkeypatch):
    # 本分支门面不单独分流 cosy：?stream=1 仍走逐句缓冲 + RMS 归一，
    # 只换发 0xFFFFFFFF 占位头，不是引擎字节原样透传
    monkeypatch.setattr(server, "ENGINE_KIND", "cosy")
    pcm = b"\x30\x75\xd0\x8a" * 1000  # 30000 / -30000 交替，_gain_pcm 不再增益
    upstream = FakeUpstream(chunks=(_placeholder_wav(b""), pcm))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech?stream=1",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 200
    offset = _wav_data_offset(resp.content)
    assert struct.unpack_from("<I", resp.content, 4)[0] == 0xFFFFFFFF
    assert struct.unpack_from("<I", resp.content, offset + 4)[0] == 0xFFFFFFFF
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.readframes(w.getnframes()) == pcm


def test_speech_aac_bytes_proxied_unchanged(client, monkeypatch):
    # AAC 仍走非流式一次性代理，字节不被 WAV 逻辑改写
    aac = b"\xff\xf1\x50\x80fake-aac-frames"
    upstream = FakeUpstream(chunks=(aac,), content_type="audio/aac")
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))

    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "aac"},
                       headers=AUTH)
    assert resp.status_code == 200
    assert resp.content == aac


def test_speech_aac_uses_default_batch_size(client, fake_engine):
    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "aac"},
                       headers=AUTH)
    assert resp.status_code == 200
    payload = fake_engine.requests[0]["kwargs"]["json"]
    assert payload["batch_size"] == 5
    assert payload["streaming_mode"] is False


def test_speech_validation_errors(client, fake_engine):
    assert client.post("/v1/tts/speech", json={"input": "", "voice": "chii"},
                       headers=AUTH).status_code == 400
    assert client.post("/v1/tts/speech", json={"input": "hi", "voice": "nobody"},
                       headers=AUTH).status_code == 400
    assert client.post("/v1/tts/speech",
                       json={"input": "hi", "voice": "chii", "response_format": "mp3"},
                       headers=AUTH).status_code == 400
    assert client.post("/v1/tts/speech",
                       json={"input": "hi", "voice": "chii", "speed": 9.0},
                       headers=AUTH).status_code == 400
    assert fake_engine.requests == []  # 校验失败不触引擎


@pytest.mark.parametrize("text", ["！！！", "。。。", "?!。", "…", "、，；", "「」【】"])
def test_speech_all_punctuation_400(client, fake_engine, text):
    # 全标点输入（_split_sentences 为空）：客户端输入退化而非上游故障——
    # 直接 400（此前走到引擎 200 空流 → 门面 502），且不触引擎
    resp = client.post("/v1/tts/speech",
                       json={"input": text, "voice": "chii"}, headers=AUTH)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "no_synthesizable_text"
    assert fake_engine.requests == []


# --- 在途并发排队超时 429：OpenAI 协议侧 error 结构，/tts 透传侧保持 {"message"} ----

def _jam_inflight(monkeypatch):
    # 在途信号量换成 Semaphore(0)：后续请求排队必超时 → 429，不触引擎
    monkeypatch.setattr(server, "QUEUE_TIMEOUT", 0.05)
    server._inflight_sem = asyncio.Semaphore(0)


def test_speech_queue_timeout_openai_error_shape(client, monkeypatch):
    _jam_inflight(monkeypatch)
    resp = client.post("/v1/tts/speech", json={"input": "hi", "voice": "chii"}, headers=AUTH)
    assert resp.status_code == 429
    # OpenAI 路径：标准 error 结构 + 稳定 code（此前回 {"message":...} 非协议形）
    assert resp.json()["error"]["code"] == "queue_timeout"
    assert resp.json()["error"]["message"] == "server busy, queue wait timeout"


def test_speech_queue_timeout_wav_also_openai_shape(client, monkeypatch):
    _jam_inflight(monkeypatch)
    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii", "response_format": "wav"},
                       headers=AUTH)
    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "queue_timeout"


def test_tts_queue_timeout_keeps_message_shape(client, monkeypatch):
    # /tts 透传侧保持 {"message"} 原样（原生 API 客户端按旧契约解析）
    _jam_inflight(monkeypatch)
    resp = client.get("/tts", params={"text": "hi"}, headers=AUTH)
    assert resp.status_code == 429
    assert resp.json() == {"message": "server busy, queue wait timeout"}


# --- 请求体大小上限（413, 超限不触引擎） ----------------------------------------

def test_speech_body_too_large_413(client, fake_engine, monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 64)
    resp = client.post("/v1/tts/speech",
                       json={"input": "a" * 100, "voice": "chii"}, headers=AUTH)
    assert resp.status_code == 413
    # OpenAI 错误协议 + 稳定 code
    assert resp.json()["error"]["code"] == "payload_too_large"
    assert fake_engine.requests == []  # 超限在转发前拦截


def test_tts_post_body_too_large_413(client, fake_engine, monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 64)
    resp = client.post("/tts", json={"text": "a" * 100}, headers=AUTH)
    assert resp.status_code == 413
    assert resp.json()["code"] == "payload_too_large"
    assert fake_engine.requests == []


def test_speech_chunked_body_too_large_413(client, fake_engine, monkeypatch):
    # 无 Content-Length (chunked) 路径: 按流累计兜底, 同样 413
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 64)

    def gen():
        yield b'{"input": "' + b"a" * 100 + b'"}'

    resp = client.post("/v1/tts/speech", content=gen(),
                       headers={**AUTH, "Content-Type": "application/json"})
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"
    assert fake_engine.requests == []


def test_speech_body_under_limit_unaffected(client, fake_engine, monkeypatch):
    # 上限内的正常请求不受影响 (此处 cap 远大于请求体)
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 1024)
    resp = client.post("/v1/tts/speech",
                       json={"input": "テストです", "voice": "chii",
                             "response_format": "aac"}, headers=AUTH)
    assert resp.status_code == 200
    assert len(fake_engine.requests) == 1


# --- ref_audio 路径穿越（端点级） ------------------------------------------------

def test_tts_get_ref_audio_traversal_400(client, fake_engine):
    # 回归: /data/../../etc/passwd 曾可通过 startswith("/data/") 前缀检查
    resp = client.get("/tts", params={"text": "hi",
                                      "ref_audio_path": "/data/../../etc/passwd"},
                      headers=AUTH)
    assert resp.status_code == 400
    assert "ref_audio" in resp.json()["message"]
    assert fake_engine.requests == []


def test_tts_get_ref_audio_aux_traversal_400(client, fake_engine):
    resp = client.get("/tts",
                      params=[("text", "hi"), ("aux_ref_audio_paths", "/data/../x.wav")],
                      headers=AUTH)
    assert resp.status_code == 400
    assert fake_engine.requests == []


# --- /healthz/deep 的 ref_ready 字段（降质不体现在状态码） -----------------------

def test_healthz_deep_has_ref_ready_field(client, fake_engine, monkeypatch):
    monkeypatch.setattr(server, "REF_READY", True)
    resp = client.get("/healthz/deep", headers=AUTH)
    assert resp.status_code == 200  # 假引擎合成成功
    assert resp.json()["ref_ready"] is True
    # ref_ready 不进状态码: 引擎健康但参考文本缺失仍是 200 (降质非变砖, 不惊动监控)
    monkeypatch.setattr(server, "REF_READY", False)
    resp = client.get("/healthz/deep", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["ref_ready"] is False


# --- /healthz/deep 校验 WAV 帧/头（不只看响应非空） ------------------------------

def test_healthz_deep_accepts_wav_with_real_frames(client, fake_engine):
    resp = client.get("/healthz/deep", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["engine"] == "ok"


@pytest.mark.parametrize("body,reason", [
    (make_wav(b""), "0 frames"),                                  # 44 字节 data=0 头
    (_placeholder_wav(FAKE_PCM), "shorter than header"),          # 0xFFFFFFFF 占位头
    (make_wav(FAKE_PCM)[:44], "shorter than header"),             # 头声明长度但 PCM 截断
    (_zero_channel_wav(), "invalid wav"),                         # 非法 channels=0
    (b"definitely-not-a-wav", "invalid wav"),                     # 非法头
])
def test_healthz_deep_rejects_bad_wav(client, monkeypatch, body, reason):
    # 回归: 此前只判 resp.content 非空，200 零帧/坏头会被当作健康
    upstream = FakeUpstream(chunks=(body,))
    monkeypatch.setattr(server, "_client", FakeEngineClient(upstream=upstream))
    resp = client.get("/healthz/deep", headers=AUTH)
    assert resp.status_code == 503
    assert reason in resp.json()["engine"]
