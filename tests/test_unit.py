"""tools/server.py 纯逻辑单元测试（不触网络、不需要引擎）。"""
import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import server
from conftest import make_wav


def _req(headers=None):
    """最小 Request 替身：_extract_key / _client_ip 只用 .headers.get。"""
    return SimpleNamespace(headers=headers or {})


# --- _getenv_int / _getenv_float -------------------------------------------

def test_getenv_int_valid(monkeypatch):
    monkeypatch.setenv("CHII_TTS_FOO", "42")
    assert server._getenv_int("FOO", 7) == 42


def test_getenv_int_invalid_falls_back(monkeypatch):
    monkeypatch.setenv("CHII_TTS_FOO", "abc")
    assert server._getenv_int("FOO", 7) == 7


def test_getenv_int_empty_falls_back(monkeypatch):
    monkeypatch.delenv("CHII_TTS_FOO", raising=False)
    assert server._getenv_int("FOO", 7) == 7


def test_getenv_float_valid(monkeypatch):
    monkeypatch.setenv("CHII_TTS_BAR", "2.5")
    assert server._getenv_float("BAR", 1.0) == 2.5


def test_getenv_float_invalid_falls_back(monkeypatch):
    monkeypatch.setenv("CHII_TTS_BAR", "1.5x")
    assert server._getenv_float("BAR", 1.0) == 1.0


# --- _client_ip -------------------------------------------------------------

def test_client_ip_loopback_trusts_xff_last_hop():
    # 反代把真实 IP 追加在尾部；第一跳可被客户端伪造，必须取末跳
    headers = {"x-forwarded-for": "1.1.1.1, 2.2.2.2, 203.0.113.9"}
    assert server._client_ip("127.0.0.1", headers) == "203.0.113.9"


def test_client_ip_loopback_without_xff():
    assert server._client_ip("127.0.0.1", {}) == "127.0.0.1"


def test_client_ip_direct_ignores_xff():
    headers = {"x-forwarded-for": "203.0.113.9"}
    assert server._client_ip("198.51.100.7", headers) == "198.51.100.7"


# --- _extract_key -----------------------------------------------------------

def test_extract_key_bearer():
    assert server._extract_key(_req({"authorization": "Bearer abc123"})) == "abc123"


def test_extract_key_bearer_case_insensitive():
    assert server._extract_key(_req({"authorization": "bEaReR abc123"})) == "abc123"


def test_extract_key_missing():
    assert server._extract_key(_req()) == ""


def test_extract_key_non_bearer_scheme_ignored():
    assert server._extract_key(_req({"authorization": "Basic abc123"})) == ""


def test_extract_key_never_reads_query():
    # query 里的 api_key 不应再生效：_extract_key 只认 Authorization 头
    req = SimpleNamespace(headers={}, query_params={"api_key": "abc123"})
    assert server._extract_key(req) == ""


# --- _is_streaming ----------------------------------------------------------

@pytest.mark.parametrize("value", [True, 1, 2, "2", "true", "TRUE", " true ", "yes"])
def test_is_streaming_truthy(value):
    assert server._is_streaming(value) is True


@pytest.mark.parametrize("value", [False, 0, None, "", "0", "false", "False", "none", "off", " "])
def test_is_streaming_falsy(value):
    assert server._is_streaming(value) is False


# --- _sanitize_tts_params ---------------------------------------------------

def test_sanitize_whitelist_drops_unknown_keys():
    payload, err = server._sanitize_tts_params([("text", "hi"), ("evil_param", "x")])
    assert err is None
    assert "evil_param" not in payload
    assert payload["text"] == "hi"


def test_sanitize_numeric_clamp():
    payload, err = server._sanitize_tts_params([("batch_size", "100"), ("top_p", "1.7")])
    assert err is None
    assert payload["batch_size"] == 20
    assert payload["top_p"] == 1.0


def test_sanitize_numeric_clamp_low():
    payload, err = server._sanitize_tts_params([("batch_size", "0"), ("speed_factor", "0.01")])
    assert err is None
    assert payload["batch_size"] == 1
    assert payload["speed_factor"] == 0.25


def test_sanitize_int_params_restored_to_int():
    # GET query 全是字符串；钳完必须还原 int，否则引擎 pydantic 对 "5.0" 422
    payload, err = server._sanitize_tts_params(
        [("batch_size", "7"), ("top_k", "30"), ("sample_steps", "16"), ("top_p", "0.9")])
    assert err is None
    assert payload["batch_size"] == 7 and isinstance(payload["batch_size"], int)
    assert payload["top_k"] == 30 and isinstance(payload["top_k"], int)
    assert payload["sample_steps"] == 16 and isinstance(payload["sample_steps"], int)
    assert payload["top_p"] == 0.9 and isinstance(payload["top_p"], float)


def test_sanitize_invalid_numeric_dropped():
    payload, err = server._sanitize_tts_params([("batch_size", "abc")])
    assert err is None
    # 非法数值丢弃后按未显式传处理：注入门面默认值
    assert payload["batch_size"] == 5


def test_sanitize_default_batch_size_injected():
    payload, err = server._sanitize_tts_params([("text", "hi")])
    assert err is None
    assert payload["batch_size"] == 5


def test_sanitize_explicit_batch_size_kept_when_not_streaming():
    payload, err = server._sanitize_tts_params([("batch_size", "9")])
    assert err is None
    assert payload["batch_size"] == 9


def test_sanitize_streaming_pins_batch_size_1():
    # 流式模式 batch_size>1 触发引擎并行批推理 bug：显式传值也被强制钉 1
    payload, err = server._sanitize_tts_params(
        [("text", "hi"), ("streaming_mode", "2"), ("batch_size", "10")])
    assert err is None
    assert payload["batch_size"] == 1


def test_sanitize_streaming_pins_default_batch_size_1():
    payload, err = server._sanitize_tts_params([("text", "hi"), ("streaming_mode", True)])
    assert err is None
    assert payload["batch_size"] == 1


@pytest.mark.parametrize("value", ["false", "0", "off", "none", ""])
def test_sanitize_streaming_string_falsy_not_pinned(value):
    # GET query 里 "false"/"0" 是非空字符串，必须按假处理，不能误钉 batch_size
    payload, err = server._sanitize_tts_params(
        [("text", "hi"), ("streaming_mode", value), ("batch_size", "8")])
    assert err is None
    assert payload["batch_size"] == 8


def test_sanitize_ref_audio_prefix_enforced():
    payload, err = server._sanitize_tts_params([("ref_audio_path", "/etc/passwd")])
    assert payload is None
    assert err is not None


def test_sanitize_ref_audio_prefix_ok_last_wins():
    payload, err = server._sanitize_tts_params(
        [("ref_audio_path", "/data/a.wav"), ("ref_audio_path", "/data/b.wav")])
    assert err is None
    assert payload["ref_audio_path"] == "/data/b.wav"


def test_sanitize_aux_ref_audio_paths_collected():
    payload, err = server._sanitize_tts_params(
        [("aux_ref_audio_paths", "/data/x.wav"), ("aux_ref_audio_paths", "/data/y.wav")])
    assert err is None
    assert payload["aux_ref_audio_paths"] == ["/data/x.wav", "/data/y.wav"]


def test_sanitize_text_too_long():
    payload, err = server._sanitize_tts_params([("text", "a" * 2001)])
    assert payload is None
    assert "超长" in err


def test_sanitize_media_type_invalid():
    payload, err = server._sanitize_tts_params([("media_type", "exe")])
    assert payload is None
    assert err is not None


# --- _text_lang_for（合成语言三级优先级 + cosy 语言面收窄） -------------------------

@pytest.mark.parametrize("lang", ["zh", "ja", "auto", "en", "yue", "ko", "auto_yue"])
def test_text_lang_gpt_sovits_accepts_full_client_whitelist(monkeypatch, lang):
    monkeypatch.setattr(server, "ENGINE_KIND", "gpt-sovits")
    monkeypatch.setattr(server, "TEXT_LANG_PIN", "")
    assert server._text_lang_for("whatever", lang) == lang


@pytest.mark.parametrize("lang", ["zh", "ja", "auto"])
def test_text_lang_cosy_accepts_subset(monkeypatch, lang):
    monkeypatch.setattr(server, "ENGINE_KIND", "cosy")
    monkeypatch.setattr(server, "TEXT_LANG_PIN", "")
    assert server._text_lang_for("whatever", lang) == lang


@pytest.mark.parametrize("lang", ["en", "ko", "yue", "auto_yue"])
def test_text_lang_cosy_rejects_gpt_sovits_only_langs(monkeypatch, lang):
    # cosy shim 对 en/ko/yue 只会按日文音读成乱码：不得透传，须落回判定路径
    monkeypatch.setattr(server, "ENGINE_KIND", "cosy")
    monkeypatch.setattr(server, "TEXT_LANG_PIN", "")
    assert server._text_lang_for("テストです", lang) == "ja"      # 假名占比判 ja
    assert server._text_lang_for("你好世界", lang) == "zh"        # 汉字无假名判 zh
    assert server._text_lang_for("hello world", lang) == "auto"   # 无中日文字回退 auto


def test_text_lang_pin_wins_over_cosy_whitelist(monkeypatch):
    # env 钉死优先级最高：cosy 白名单收窄不影响钉死值
    monkeypatch.setattr(server, "ENGINE_KIND", "cosy")
    monkeypatch.setattr(server, "TEXT_LANG_PIN", "ja")
    assert server._text_lang_for("hello", "en") == "ja"


# --- _InflightHold / _acquire_inflight --------------------------------------

def test_inflight_hold_release_idempotent():
    async def run():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        hold = server._InflightHold(sem)
        hold.release()
        hold.release()  # 第二次 release 必须是 no-op
        # 只释放了一次：能再拿一个槽位，但拿不到第二个
        await asyncio.wait_for(sem.acquire(), 0.1)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(sem.acquire(), 0.05)
    asyncio.run(run())


def test_inflight_hold_release_without_semaphore_is_noop():
    hold = server._InflightHold(None)
    hold.release()
    hold.release()


def test_acquire_inflight_success():
    async def run():
        server._inflight_sem = asyncio.Semaphore(2)
        hold, busy = await server._acquire_inflight()
        assert busy is None
        assert hold is not None
        hold.release()
    try:
        asyncio.run(run())
    finally:
        server._inflight_sem = None


def test_acquire_inflight_queue_timeout_429(monkeypatch):
    monkeypatch.setattr(server, "QUEUE_TIMEOUT", 0.05)

    async def run():
        server._inflight_sem = asyncio.Semaphore(1)
        await server._inflight_sem.acquire()  # 占满唯一槽位
        hold, busy = await server._acquire_inflight()
        assert hold is None
        assert busy is not None
        assert busy.status_code == 429
        assert json.loads(bytes(busy.body))["message"] == "server busy, queue wait timeout"
    try:
        asyncio.run(run())
    finally:
        server._inflight_sem = None


def test_speech_cancel_during_default_collect_releases_inflight():
    """默认 wav 整包收集在端点内完成：任务取消（CancelledError 属 BaseException）
    也必须释放信号量，否则在途名额永久少一个。"""
    body = json.dumps({"input": "テストです", "voice": "chii"}).encode()

    class _FakeRequest:
        def __init__(self):
            self.headers = {"content-length": str(len(body))}
            self.query_params = {}

        async def stream(self):
            yield body

    class _BlockingUpstream:
        status_code = 200
        headers = {"content-type": "audio/wav"}

        def __init__(self):
            self.closed = False

        async def aiter_raw(self):
            yield make_wav(b"")
            await asyncio.Event().wait()  # 取消点：模拟长合成未收完

        async def aclose(self):
            self.closed = True

    class _FakeClient:
        def __init__(self, upstream):
            self.upstream = upstream

        def build_request(self, method, url, **kwargs):
            return None

        async def send(self, req, stream=False):
            return self.upstream

    async def run():
        upstream = _BlockingUpstream()
        old_client = server._client
        server._client = _FakeClient(upstream)
        server._inflight_sem = asyncio.Semaphore(server.MAX_INFLIGHT)
        try:
            task = asyncio.create_task(server.openai_audio_speech(_FakeRequest()))
            await asyncio.sleep(0.05)  # 让端点拿到信号量并进入收流
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            server._client = old_client
        return upstream.closed, server._inflight_sem._value

    closed, available = asyncio.run(run())
    assert closed
    assert available == server.MAX_INFLIGHT


# --- BIND 非回环守卫（对齐 ASR：未配 TLS 拒绝启动，而非仅告警） --------------------

def test_bind_non_loopback_without_tls_refuses_startup():
    # 模块级守卫在 import 时执行：子进程设 CHII_TTS_BIND=0.0.0.0 不配 TLS 导入即须退出
    env = dict(os.environ, CHII_TTS_BIND="0.0.0.0")
    env.pop("CHII_TTS_SSL_CERTFILE", None)
    env.pop("CHII_TTS_SSL_KEYFILE", None)
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    proc = subprocess.run([sys.executable, "-c", "import server"],
                          cwd=tools_dir, env=env, capture_output=True, timeout=120)
    assert proc.returncode != 0
    # 子进程 stderr 编码随 locale（utf-8/gbk），两种编码都要能匹配到报错文案
    assert any("拒绝启动".encode(enc) in proc.stderr for enc in ("utf-8", "gbk"))
    assert b"CHII_TTS_SSL_CERTFILE" in proc.stderr


# --- 鉴权默认关闭：未配置 CHII_TTS_API_KEY 时不再拒绝启动 ------------------------

def test_no_api_key_imports_without_auth():
    # 默认免鉴权：不设 key 模块仍可导入；启用 key 后的端点校验见 test_endpoints.py
    env = dict(os.environ)
    env.pop("CHII_TTS_API_KEY", None)
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    proc = subprocess.run([sys.executable, "-c", "import server"],
                          cwd=tools_dir, env=env, capture_output=True, timeout=120)
    assert proc.returncode == 0


# --- 启动校验：非法 ENGINE_KIND / TEXT_LANG 拒绝启动（与 BIND/TLS 守卫同款） --------

def _import_server_in_subprocess(env_overrides):
    env = dict(os.environ, **env_overrides)
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    return subprocess.run([sys.executable, "-c", "import server"],
                          cwd=tools_dir, env=env, capture_output=True, timeout=120)


@pytest.mark.parametrize("value", ["GPT-SOVITS", "cosy-voice", "cosy ", " gpt-sovits"])
def test_engine_kind_invalid_refuses_startup(value):
    # typo/大小写/带空格都不静默容错：配错引擎模式比启动失败更糟（乱码/截断）
    proc = _import_server_in_subprocess({"CHII_TTS_ENGINE_KIND": value})
    assert proc.returncode != 0
    assert b"CHII_TTS_ENGINE_KIND" in proc.stderr


@pytest.mark.parametrize("value", ["gpt-sovits", "cosy"])
def test_engine_kind_valid_imports(value):
    assert _import_server_in_subprocess({"CHII_TTS_ENGINE_KIND": value}).returncode == 0


def test_engine_kind_unset_defaults_and_imports():
    env = dict(os.environ)
    env.pop("CHII_TTS_ENGINE_KIND", None)
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    assert subprocess.run([sys.executable, "-c", "import server"],
                          cwd=tools_dir, env=env, capture_output=True, timeout=120).returncode == 0


@pytest.mark.parametrize("value", ["japanese", "JA", " ja", "ja,zh"])
def test_text_lang_pin_invalid_refuses_startup(value):
    proc = _import_server_in_subprocess({"CHII_TTS_TEXT_LANG": value})
    assert proc.returncode != 0
    assert b"CHII_TTS_TEXT_LANG" in proc.stderr


@pytest.mark.parametrize("value", ["", "ja", "zh", "auto", "en", "yue", "ko", "auto_yue"])
def test_text_lang_pin_valid_imports(value):
    assert _import_server_in_subprocess({"CHII_TTS_TEXT_LANG": value}).returncode == 0


# --- _read_body_capped（请求体大小上限） ----------------------------------------

class _FakeBodyRequest:
    """最小 Request 替身：headers.get + async stream()；consumed 记录流是否被读。"""

    def __init__(self, chunks=(), headers=None):
        self._chunks = list(chunks)
        self.headers = headers or {}
        self.consumed = False

    async def stream(self):
        self.consumed = True
        for chunk in self._chunks:
            yield chunk


def _read(req):
    return asyncio.run(server._read_body_capped(req))


def test_read_body_capped_content_length_precheck(monkeypatch):
    # Content-Length 超限直接 413, 不消耗请求体 (超大 JSON 不进内存的关键)
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 10)
    req = _FakeBodyRequest(chunks=[b"x" * 100], headers={"content-length": "100"})
    body, err = _read(req)
    assert body is None
    assert err.status_code == 413
    assert json.loads(bytes(err.body))["code"] == "payload_too_large"
    assert not req.consumed


def test_read_body_capped_stream_fallback(monkeypatch):
    # 无 Content-Length (chunked): 按流累计, 未超限正常返回完整体
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 10)
    req = _FakeBodyRequest(chunks=[b"abc", b"defg"])
    body, err = _read(req)
    assert err is None
    assert body == b"abcdefg"


def test_read_body_capped_stream_over_limit(monkeypatch):
    # 无 Content-Length 但累计超限 → 413
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 5)
    req = _FakeBodyRequest(chunks=[b"abc", b"def"])
    body, err = _read(req)
    assert body is None
    assert err.status_code == 413
    assert json.loads(bytes(err.body))["code"] == "payload_too_large"


def test_read_body_capped_invalid_content_length_falls_back(monkeypatch):
    # 非法 Content-Length 不崩溃: 视为未知, 走累计兜底
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 100)
    req = _FakeBodyRequest(chunks=[b"{}"], headers={"content-length": "not-a-number"})
    body, err = _read(req)
    assert err is None
    assert body == b"{}"


def test_read_body_capped_empty_body(monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 100)
    body, err = _read(_FakeBodyRequest())
    assert err is None
    assert body == b""


# --- _ref_audio_path_allowed（ref_audio 路径穿越防护） ---------------------------

@pytest.mark.parametrize("path", [
    "/data/../../etc/passwd",
    "/data/../secret.wav",
    "/data/..",
    "/data/../..",
    "/etc/passwd",
    "/datax/models/a.wav",        # 前缀相近但不同的目录
    "/data",                      # 前缀目录本身, 不是其内文件
    "/data/",
    "relative/data/a.wav",
])
def test_ref_audio_traversal_rejected(path):
    assert not server._ref_audio_path_allowed(path)


@pytest.mark.parametrize("path", [
    "/data/models/ref_audio.wav",
    "/data/a.wav",
    "/data/./models/ref_audio.wav",    # 归一化后落在前缀内 → 放行
    "/data//models//ref_audio.wav",    # 冗余分隔符折叠 → 放行
    "/data/sub/../a.wav",
])
def test_ref_audio_normalized_allowed(path):
    assert server._ref_audio_path_allowed(path)


def test_ref_audio_local_dir_not_a_file_rejected(monkeypatch, tmp_path):
    # 宿主机本地可见时的 defense-in-depth: 目录不是可用参考音频
    monkeypatch.setattr(server, "REF_AUDIO_PREFIX", str(tmp_path))
    subdir = tmp_path / "sub"
    subdir.mkdir()
    assert not server._ref_audio_path_allowed(str(subdir))
    # 本地常规文件 → 放行
    real = tmp_path / "real.wav"
    real.write_bytes(b"x")
    assert server._ref_audio_path_allowed(str(real))


def test_ref_audio_local_symlink_escape_rejected(monkeypatch, tmp_path):
    # 前缀内符号链接指向外部文件: 字面上在前缀内, realpath 复核须拒绝
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    outside = tmp_path / "outside.wav"  # 与前缀平级, realpath 落出前缀
    outside.write_bytes(b"x")
    link = prefix / "link.wav"
    try:
        os.symlink(str(outside), str(link))
    except (OSError, NotImplementedError):
        pytest.skip("当前环境无法创建符号链接 (Windows 需开发者模式/管理员)")
    monkeypatch.setattr(server, "REF_AUDIO_PREFIX", str(prefix))
    assert not server._ref_audio_path_allowed(str(link))
    # 真实文件仍放行, 复核不误伤
    real = prefix / "real.wav"
    real.write_bytes(b"x")
    assert server._ref_audio_path_allowed(str(real))


# --- /healthz/deep 深探测 single-flight ------------------------------------------------

class _CountingEngine:
    """计数 + 可延迟的引擎替身：_probe_engine 只调 post，返回类响应对象即可。"""

    def __init__(self, delay=0.0):
        self.requests = 0
        self._delay = delay

    async def post(self, url, **kwargs):
        self.requests += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        return SimpleNamespace(status_code=200, content=make_wav(b"\x01\x00" * 1600))


def test_healthz_deep_concurrent_probes_single_flight():
    """缓存过期瞬间的并发深探测：至多一次真实合成（single-flight 回归）。"""
    async def run():
        engine = _CountingEngine(delay=0.05)  # 延迟放大「等锁期间缓存被刷新」窗口
        old_client = server._client
        server._client = engine
        try:
            await asyncio.gather(server.healthz_deep(),
                                 server.healthz_deep(),
                                 server.healthz_deep())
        finally:
            server._client = old_client
        return engine.requests

    assert asyncio.run(run()) == 1
    assert server._deep_probe["status"] == "ok"


def test_healthz_deep_probe_in_flight_returns_stale_cache():
    """探测在途（锁被持）时进来的请求直接用缓存结果，不触发第二次合成。"""
    async def run():
        server._deep_probe_lock = asyncio.Lock()
        await server._deep_probe_lock.acquire()  # 模拟探测在途
        server._deep_probe.update({"at": 0.0, "status": "degraded", "engine": "stale"})
        engine = _CountingEngine()
        old_client = server._client
        server._client = engine
        try:
            resp = await server.healthz_deep()
        finally:
            server._client = old_client
            server._deep_probe_lock.release()
        return engine.requests, resp

    requests, resp = asyncio.run(run())
    assert requests == 0
    assert resp.status_code == 503  # 过期缓存原样回（可能是初值/上次 degraded）


# --- _read_stream_head（WAV 头跨块累积） --------------------------------------------

def test_read_stream_head_waits_for_complete_data_chunk():
    # 块边界切在 data 标记与长度字段之间: 必须等到 8 字节 data 块头完整,
    # 否则余下长度字段会被调用方当 PCM 拼进音频
    header = make_wav(b"")
    pcm = b"\x11\x00" * 8

    async def rest():
        yield header[40:] + pcm

    async def run():
        head = await server._read_stream_head(header[:40], rest())
        return head

    head = asyncio.run(run())
    assert head[:44] == header
    assert server._strip_wav_header(head) == pcm


# --- _gain_pcm（逐句 RMS 响度归一，纯函数） ------------------------------------------------

def test_gain_pcm_silent_unchanged():
    import array
    pcm = array.array("h", [0] * 1000).tobytes()
    assert server._gain_pcm(pcm) == pcm


def test_gain_pcm_quiet_signal_amplified_below_cap():
    import array
    pcm = array.array("h", [500, -500] * 5000).tobytes()  # RMS=peak=500
    out = server._gain_pcm(pcm)
    o = array.array("h")
    o.frombytes(out)
    assert len(out) == len(pcm)
    assert max(map(abs, o)) == 4000  # 增益封顶 max_gain=8.0
    assert max(map(abs, o)) <= 31000  # 峰值不超过 peak_cap


def test_gain_pcm_loud_signal_unchanged():
    import array
    pcm = array.array("h", [30000, -30000] * 5000).tobytes()  # g=min(...,0.17,1.03)<=1 不动
    assert server._gain_pcm(pcm) == pcm


# --- _gain_pcm 快路径/回退路径一致性（audioop 饱和削波/取整边界） ---------------------

@pytest.mark.parametrize("samples,kwargs", [
    ([0] * 1000, {}),                                   # 静音原样返回
    ([500, -500] * 5000, {}),                           # 弱信号：max_gain 整倍增益
    ([30000, -30000] * 5000, {}),                       # 响信号：g<=1 不动
    ([8000, -8000] * 1000, {"peak_cap": 40000, "target_rms": 10 ** 9}),  # 真饱和削波点
    ([333, -333, 1, -1] * 1000, {}),                    # 取整边界（floor vs round-half-even）
    ([12345, -23456, 30000, -30000, 7, -7, 0, 1111] * 400, {}),  # 混合幅度
])
def test_gain_pcm_audioop_fast_path_matches_fallback(samples, kwargs, monkeypatch):
    # audioop 为 C 快路径（≤3.12 内建；3.13 移除则本用例 skip）：
    # sys.modules["audioop"]=None 让 import 抛 ImportError，强制纯 Python 回退对照
    pytest.importorskip("audioop")
    import array
    pcm = array.array("h", samples).tobytes()
    fast = server._gain_pcm(pcm, **kwargs)
    monkeypatch.setitem(sys.modules, "audioop", None)
    pure = server._gain_pcm(pcm, **kwargs)

    assert len(fast) == len(pcm) == len(pure)
    fa = array.array("h", fast)
    pa = array.array("h", pure)
    # mul 饱和削波 + floor 取整 vs round+clamp：逐样本差异 ≤1 LSB，削波点必须同值
    assert all(abs(f - p) <= 1 for f, p in zip(fa, pa))


# --- 参考文本缺失: 启动 WARN (不拒绝启动), /healthz/deep 带 ref_ready ------------

def test_ref_text_missing_warns_at_startup_but_imports(tmp_path):
    # 参考文本不可读: 启动打 WARN (stderr), 但进程正常启动 (只降质不变砖)
    env = dict(os.environ, CHII_TTS_REF_TEXT_FILE=str(tmp_path / "no-such-ref.txt"))
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    proc = subprocess.run([sys.executable, "-c", "import server"],
                          cwd=tools_dir, env=env, capture_output=True, timeout=120)
    assert proc.returncode == 0
    assert any("参考文本文件不可读".encode(enc) in proc.stderr for enc in ("utf-8", "gbk"))
    assert any("CHII_TTS_REF_TEXT_FILE".encode(enc) in proc.stderr for enc in ("utf-8", "gbk"))
