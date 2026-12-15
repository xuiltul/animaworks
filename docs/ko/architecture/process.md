<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/architecture/process.md -->
<!-- i18n: source-sha256=f217164d6a612d1fd86ff30c81dcb5685ae7d6709831dc28a5f23230be8db793 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 프로세스 구성과 통신

런타임은 phase3의 프로세스 구성을 전제로 한다. server는 API와 WebSocket을 제공하며, 같은 server 내의 Process Supervisor가 Anima root process를 관리한다. root는 scheduler와 제어용 IPC를 가지며, 대화나 백그라운드 처리를 분리된 task runner에 전달한다.

```mermaid
flowchart LR
    Server[server / Process Supervisor] -->|Start and monitor| Root[Anima root]
    Server <-->|Control IPC| Root
    Root -->|IPC v2 request| Runner[task runner]
    Runner -->|Progress and results| Root
    Runner -->|Memory URL over HTTP| Memory[Memory service]
```

## 시작 및 IPC

`server/supervisor/manager.py`이 root 프로세스를 시작하고, `core/runtime/runner.py`이 Anima의 런타임 객체와 각 서비스를 초기화한다. `core/runtime/task_runner_supervisor.py`는 요청별로 독립된 task runner를 시작하며, heartbeat, cron, inbox, 채팅, greet, background task 등을 분리하여 실행한다.

root와 server의 제어 통신은 `core/runtime/ipc.py`을 통해 이루어진다. `core/runtime/ipc_v2.py`는 root와 task runner의 요청·응답을 처리하고, `core/runtime/transport.py`가 연결 방식을 선택한다. 일반적으로 Unix domain socket을 사용하며, Windows에서는 loopback TCP를 사용한다. Unix socket의 경로가 OS의 길이 상한을 초과하는 경우에도 loopback TCP로 전환한다.

## 시작 준비와 readiness

서버는 모든 API를 열기 전에 Anima 프로세스를 시작한다. 준비 중에는 진행 화면을 표시한다. IPC 엔드포인트를 만든 후에도 초기화는 계속되며 supervisor가 각 Anima root의 ready 응답을 받고 의존 서비스가 준비되어야 한다.

## 비정상 종료 및 재시작

`server/supervisor/restart_state.py`의 상태 머신이 Anima별 연속 실패 횟수, 다음 재시작 시각, 최종 오류를 일원 관리한다. 규정 횟수의 실패 후에는 UI에 FAILED를 표시하지만, 자동 복구는 계속된다. 재시작 간격은 지수 백오프로 연장되며, 상한은 30분이다. 안정적인 운영이 지속되면 실패 횟수를 초기화한다.

엔진의 이벤트 idle timeout은 engine event가 1200초 동안 도착하지 않는 경우에 적용된다. 이는 대화 전체의 실행 시간 상한이 아니다. task runner의 종료·응답 모니터링은 root 측의 supervisor가 담당한다.
