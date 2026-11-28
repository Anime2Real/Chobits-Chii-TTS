# 测试

门面的纯逻辑（鉴权 / 限流 / 参数清洗 / 并发控制）与端点行为的 pytest 套件。
引擎依赖全部 mock（内存假 httpx 客户端），不需要启动 :9882 推理引擎。

## 运行

```bash
.venv/bin/pip install pytest   # 一次性
.venv/bin/python -m pytest tests/ -v
```

## 覆盖范围

- `test_unit.py`：`_getenv_int/_getenv_float` 容错、`_client_ip` XFF 末跳逻辑、
  `_extract_key`（只认 Bearer）、`_is_streaming` 各输入形态、
  `_sanitize_tts_params`（白名单 / 数值钳制 / 整型还原 / 缺省 batch_size /
  流式钉 1）、`_InflightHold` 幂等释放、`_acquire_inflight` 排队超时 429、
  `_read_body_capped`（Content-Length 预检不耗流 / 无长度按流累计兜底 / 非法长度）、
  `_ref_audio_path_allowed`（`..` 穿越各变体拒绝 / 归一化后放行 / 本地目录非文件拒绝 /
  符号链接逃逸拒绝——无权限建链的环境自动 skip）、参考文本缺失启动 WARN 子进程断言。
- `test_endpoints.py`：TestClient 端点级——`/healthz` 免鉴权（无 key / 错 key 均 200，
  不触引擎）、`/healthz/deep` 配置 key 时无 key 401 且响应体含 `ref_ready`（状态码不随其变化）、
  配置 key 时无 key / 错 key / query api_key 访问受保护端点均 401，未配置 key 时匿名放行；
  限流 429，`/tts` 与 `/v1/tts/speech` 转发给引擎的参数断言
  （流式 batch_size==1、非流式注入默认 5）、请求体超限 413（含 chunked 累计兜底,
  错误体含稳定 code `payload_too_large`, 超限不触引擎）、ref_audio `..` 穿越 400；
  wav 默认路径的真实 RIFF/data 长度与 PCM 帧数（Python wave；有系统 libsndfile 时
  用 ctypes 复核）、Content-Length、跨块 WAV 头（含 data 长度字段被切开）、多句合并/
  空句跳过/全空 502、上游失败 502 与取消/推流中断时上游关闭 + 在途信号量释放、
  `?stream=1` 占位头、Cosy 默认回填/`?stream=1` 归一占位头、AAC 字节透传、
  `/healthz/deep` 对零帧/占位头/截断/非法头的 503。
- `test_train_chii.py`：训练预处理步骤完整性标记——合成临时目录 + FakeRunner
  （不跑真实 GPT-SoVITS 脚本）：完整跑完幂等跳过、半成品（有产物无标记）重跑、
  标记损坏重跑、输入变更失效、产物被删重跑、`--force` 全量重跑并恢复幂等。
- `test_clean_dataset.py`：数据清洗纯函数——`text_dirty`（repeat/latin/short 及
  优先级）、`text_clean`（修复值四条件）、`normalize`、`parse_name`、`cps_exceeded`
  （含 15 字/秒边界与 dur<=0）、`index_transcripts`/`lookup_transcript`
  （最近命中、0.5s 边界落空、缺集数）、`decide`（keep/repaired/dropped 全路径，
  干净行不触发对照查找）；用例参数化自 `tests/fixtures/*.csv`。

注：`GET /healthz` 为免鉴权浅探活（与 ASR 门面对齐，无 key / 错 key 均 200，不暴露引擎指纹）；
深度检查 `/healthz/deep` 与其余端点同一鉴权语义：配置 key 时须带，未配置时匿名可调。
