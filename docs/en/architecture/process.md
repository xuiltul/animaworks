<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/architecture/process.md -->
<!-- i18n: source-sha256=f217164d6a612d1fd86ff30c81dcb5685ae7d6709831dc28a5f23230be8db793 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Process Structure and Communication

The runtime assumes the phase3 process structure. The server provides API and WebSocket, and the Process Supervisor within the same server manages the Anima root process. The root has a scheduler and control IPC, and passes conversations and background processing to a separate task runner.

```mermaid
flowchart LR
    Server[server / Process Supervisor] -->|Start and monitor| Root[Anima root]
    Server <-->|Control IPC| Root
    Root -->|IPC v2 request| Runner[task runner]
    Runner -->|Progress and results| Root
    Runner -->|Memory URL over HTTP| Memory[Memory service]
```

## Startup and IPC

`server/supervisor/manager.py` starts the root process, and `core/runtime/runner.py` initializes Anima's runtime objects and each service. `core/runtime/task_runner_supervisor.py` starts an independent task runner for each request, executing heartbeat, cron, inbox, chat, greet, background tasks, and others separately.

Control communication between root and server goes through `core/runtime/ipc.py`. `core/runtime/ipc_v2.py` handles requests and responses between root and task runners, and `core/runtime/transport.py` selects the connection method. Unix domain sockets are normally used, with loopback TCP on Windows. If the Unix socket path exceeds the OS length limit, it also switches to loopback TCP.

## Startup Preparation and Readiness

The server starts Anima processes before opening all APIs. The readiness gate shows startup progress until the supervisor receives a ready ping from each initialized Anima root and dependencies are ready. Creating an IPC endpoint alone does not indicate readiness.

## Abnormal Shutdown and Restart

The state machine in `server/supervisor/restart_state.py` centrally manages the consecutive failure count, next restart time, and last error for each Anima. After a specified number of failures, FAILED is displayed in the UI, but automatic recovery continues. The restart interval is extended with exponential backoff, capped at 30 minutes. The failure count is reset after a period of stable operation.

The engine's event idle timeout applies when no engine event arrives for 1200 seconds. This is not a limit on the total execution time of a conversation. The task runner's shutdown and response monitoring are handled by the supervisor on the root side.
