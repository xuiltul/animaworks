<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/architecture/execution.md -->
<!-- i18n: source-sha256=f7e1d78cc83b5ccfdf03228d3fd17438da9ced2cf5808bcdfcbc918b1477ba3e generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 모델 실행

S, C, X, D, G, Y는 전용 엔진을 쓰고 A는 LiteLLM을 통해 API를 호출한다.

## 실행 모드

| 모드 | 주요 모델 이름 패턴 | 엔진 | 인증 | 도구 실행 |
|---|---|---|---|---|
| S | `claude-*` | Claude Agent SDK | Claude 구독, API key, Bedrock 또는 Vertex AI 인증 | SDK의 내장 기능과 MCP를 활용하고, AnimaWorks의 tool handler와 연결한다. |
| C | `codex/*`, `openai-codex/*` | Codex SDK / CLI | Codex CLI 로그인 정보 또는 설정된 provider credential | Codex 측 실행 기능을 사용하고, 공통 이벤트와 tool 기록으로 변환한다. |
| X | `grok/*` | Grok Build CLI | Grok CLI 인증 | CLI의 ACP stream을 통해 이벤트와 실행 결과를 공통화한다. |
| D | `cursor/*` | Cursor Agent CLI | Cursor CLI 로그인 정보 | CLI의 session과 tool 실행을 활용한다. |
| G | `gemini/*` | Gemini CLI | Google 측 CLI 인증 | CLI 실행 결과를 공통 이벤트로 처리한다. |
| Y | `agy/*` | Antigravity CLI | agy CLI | stream-json + MCP |
| A | `openai/*`, `azure/*`, `bedrock/*`, `google/*`, `vertex_ai/*` 등 | LiteLLM loop | provider의 API key 또는 cloud credential | LiteLLM의 function/tool call을 AnimaWorks의 handler로 실행한다. |

모델 이름에서의 해결 순서는 `status.json`의 명시적 per-anima 지정, `models.json`, `config.json`의 모델별 fallback, `core/config/model_mode.py`의 기본 패턴이다. 어느 것에도 일치하지 않는 모델은 A로 해결된다. 개별 설정 항목은 [설정 참조](../reference/config.md)를 참조한다.

## 공통 실행 계층과 장애 시 동작

각 엔진의 구현은 `core/execution/engines/`에 위치한다. 공통 계층의 `core/execution/events.py`, `core/execution/session/session_store.py`, `process_runner.py`, `watchdog.py`, `tool_evidence.py`, `cli_stream.py`은 이벤트, 세션 저장, 프로세스 제어, tool evidence를 공통화한다. 오류 분류, 프로세스 종료, 바이너리 탐색, `clear_session`, 응답·오류 판정도 중간 계층에서 처리한다. D와 G도 이 구성에 포함된다.

watchdog은 engine event가 1200초 동안 도착하지 않으면 idle로 판정한다. 전체 실행 시간을 재는 timeout이 아니다. rate limit이나 provider 과부하 정보는 `llm_rate_guard`에 provider family별로 공유되며, 다른 Anima가 같은 provider로 연속 요청하는 것을 억제한다. 이 guard는 읽기·쓰기에 실패해도 일반적인 실행을 멈추지 않는 설계이다.

주 모델에 더해 `fallback_model` 또는 `fallback_models`을 지정할 수 있다. 인증·rate limit 등의 분류 결과와 fallback 설정에 기반하여 다음 후보로 전환한다. heartbeat와 cron에는 `background_model`, `background_credential`, `background_thinking_effort`을 지정할 수 있다.

## 컨텍스트 관리

에피소드 요약을 다음 대화에 전달한다. 처리 중 이력이 예산을 초과하면 압축한다. 엔진의 세션 관리도 별도로 작동한다.

per-anima의 context threshold 기본값은 0.50, absolute ceiling은 0.75이다. 작업 실행용 compaction token threshold는 0이 기본이고, 상한 횟수 기본값은 6이다. 모델별 compaction threshold는 `models.json`에서도 지정할 수 있다.

## 설계 판단

- **에이전트 루프는 직접 만들지 않는다.** tool use의 반복은 엔진(Claude Agent SDK, Codex, 각 CLI, LiteLLM)에 맡기고, AnimaWorks는 그 전후의 공통 처리(prompt 조립, 권한, 세션, 오류 분류, 기록)만 담당한다.
