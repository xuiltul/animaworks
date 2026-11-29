# 定期执行的配置与运维

心跳（定期巡回）与 Cron（定时任务）的配置方法及运维指南。
如需更改定期执行的行为，或希望添加新的定时任务，请参照本文。

## 什么是心跳

心跳是 Digital Anima 定期自动启动、确认状况并进行计划的机制。
它将人类定期查看收件箱、审视进行中工作的行为自动化。

### 心跳的角色：应对变化，以及朝着目标迈出一步

心跳接收由 harness 收集的输入（发生的原因、与上次相比的变化、目标、自发案件、向人联络的剩余次数），并按以下顺序推进。

1. 处理变化中收件箱、cron、等待的自动恢复未拾取的部分。
2. 推进一个契机已齐备的自发案件，留下成果物。
3. 若也没有，则对目标差距最大的一项，在允许的范围内只着手一步，并登记为自发案件。
4. 为近期预定事项做前期准备。
5. 最后调用 `heartbeat_done`，记录成果、呈现方式、下次希望起床的时刻。

长时间作业（编码、大量工具调用）通过 `submit_tasks` 交给自己的 TaskExec，或若有部下则通过 `delegate_task` 委托给部下。

已投入的任务由 **TaskExec 路径**独立于定期 Heartbeat 执行。
TaskExec 从正本 TaskStore 获取可执行的持久任务。起床通知与恢复由主机管理，不监控旧的 LLM JSON 文件。

### 心跳与会话的并行运行

心跳与人类会话由 **不同锁** 管理，因此可同时运行。
即使心跳执行中，也能立即响应来自人类的消息。

### 通过 submit_tasks 投入任务

当心跳中发现应执行的任务时，使用 `submit_tasks` 工具投入任务：

```
submit_tasks(batch_id="hb-20260301-api-test", tasks=[
  {"task_id": "api-test", "title": "APIテスト実施",
   "description": "Slack API接続テストを実施し、全エンドポイントの結果をレポートにまとめる。完了後 aoi に報告する。"}
])
```

`submit_tasks` 在验证后，将任务和完整的执行输入一并保存到一个正本 TaskStore 中。
执行权的获取和尝试历史由主机管理。`in_progress` 用于查看，代理通过 `update_task` 声明 `done` / `pending` / `cancelled`。对于中断的 pending 任务，对同一 ID 指定 `resume: true` 来显式恢复，不要用其他任务替换。

**长时间 CLI 工具**（`animaworks-tool submit …`）作为 `task_type="command"` 注册到 TaskStore，由 PendingTaskExecutor 获取尝试并在后台执行。完成结果通过 `state/background_tasks/{task_id}.json` 和通知确认。详情请参阅 `common_knowledge/operations/background-tasks.md`。

**注意**：不要直接编辑保存目标。旧的 `state/task_queue.jsonl` 和 `state/pending/` 作为迁移/导出用的证据保存，不要作为运行中的投入目标。

即使是单个任务也使用 `submit_tasks`（tasks 数组 1 条）。
多个独立任务用 `parallel: true` 并行执行，存在依赖关系时指定 `depends_on`。
详情请参阅 task-management。

### 心跳的触发类型

心跳有两种触发方式：

| 触发器 | 说明 |
|---------|------|
| 定期心跳 | 按照 `config.json` 的 `heartbeat.interval_minutes`，由 APScheduler 定期启动 |
| 消息触发 | 当 Inbox 中有未读消息到达时立即启动（作为 Inbox 路径处理） |

消息触发通过 Inbox 的 JSON 文件变更通知启动。为防止遗漏通知，每 45 秒重新检查未读。
同时运行的 Inbox 处理只有 1 个，执行期间到达的消息会在下一次统一处理。Provider 错误时等待 `rate_guard` 的恢复时间，保留未读消息。
没有基于接收 intent 的启动过滤，也没有以消息为起点的 cooldown / cascade 抑制。回复方针在系统提示词的行为规则中。

## HEARTBEAT.md 的配置

`HEARTBEAT.md` 是各 Anima 的配置文件，定义活动时间与检查项。
心跳的执行间隔可在 `config.json` 的 `heartbeat.interval_minutes` 中配置（1〜1440 分钟，默认 30）。在 `HEARTBEAT.md` 中无法更改。
每个 Anima 会被赋予基于名称的 0〜9 分钟偏移，以分散同时启动。
文件路径：`~/.animaworks/animas/{name}/HEARTBEAT.md`

上司编辑部下 Anima 的 `HEARTBEAT.md` 时，不要直接操作文件，而应使用 `read_memory_file` / `write_memory_file`，并以 `../{anima_name}/HEARTBEAT.md` 这样的相对路径指定。

### 格式

```markdown
# Heartbeat: {name}

## 活動時間
9:00 - 22:00

## 目標
1. 顧客の未解決を Issue につなぐ
   - 目的: 約束台帳の全件が Issue につながっている
   - 測る物: Issue の無い件数
   - データの場所: 約束台帳
   - してよい範囲: Issue の起票と担当の割り当て
   - 出し方: 下書き（既定）／黙ってやる／知らせる／聞く

## 変化の材料
digest_command: scripts/open-promises.sh
```

### 配置字段

**执行间隔**：
- 通过 `config.json` 的 `heartbeat.interval_minutes`（1〜1440 分钟，默认 30），或 `status.json` 的 `heartbeat_interval_minutes` 设置
- 通过 `heartbeat_done` 的 `next_wake_minutes`，可将下次起床最早提前到 20 分钟（`heartbeat.min_next_wake_minutes`）。延后最多到当前间隔，不调用则保持当前间隔

**活动时间**：
- 以 `HH:MM - HH:MM` 格式记载（例：`9:00 - 22:00`）
- 此时间之外心跳不会启动
- 未设置时的默认值：24 小时（全时段）
- 时区可通过 `config.json` 的 `system.timezone` 设置。未设置时自动检测系统时区

**目标**：
- 1〜3 条。每条写明目的、衡量物、数据位置、允许范围、呈现方式
- 除去活动时间与变化材料后的 HEARTBEAT.md 内容，会原样作为“目标”进入提示词
- 读取收件箱、按时刻运行的工作、cron 的点检，分别由各自的路径（收件箱、cron、等待时刻的任务）负责

**变化材料**（可选）：
- `digest_command: <シェルコマンド>` 的 1 行。在心跳直前以与 cron 命令相同的机制执行，并将输出附加到“与上次相比的变化”
- 若输出与上次相同，则成为“未变化：…（确认时刻 T）”的 1 行

### 执行模型（成本优化）

Heartbeat / Inbox / Cron 在设置了 `background_model` 时，会使用该模型而非主模型执行。
Chat（与人类的对话）与 TaskExec（实际作业）维持主模型。

设置方法：`animaworks anima set-background-model {名前} claude-sonnet-5-5`
详情请参照 `reference/operations/model-guide.md` 的“后台模型”章节。

### 心跳的内部行为

- **崩溃恢复**：如果上次心跳失败，错误信息会保存到 `state/recovery_note.md`。下次启动时会注入到提示词中，恢复后文件会被删除。
- **与上次相比的变化**：从 activity_log、cron 日志、任务状态中，将每个发送者的消息、cron 的启动/跳过/失败、任务状态的变化、已解决的等待、人的回复、fallback 汇总后放入提示词（有大小上限）。
- **自发案件**：通过 `heartbeat_done` 注册/记录的自发案件保留在 `state/initiatives.jsonl` 中（open 最多 10 件）。每周一次评估（上司的 `review_initiative`、GitHub 的状态、7 天无反应）会标记 accepted／ignored／rejected，接受比例会出现在下一次心跳中。
- **会话时间限制**（`config.json` 的 `heartbeat`）：经过 `soft_timeout_seconds`（默认 300 秒）后注入用于收尾的提醒，设置 `hard_timeout_seconds` 后会在该秒数强制结束会话（默认 0＝无效）。
- **空闲时自动压缩**：`heartbeat.idle_compaction_minutes`（默认 10 分钟）— 流结束后经过该时间会触发空闲自动压缩（执行引擎侧的配置）。

### 定期心跳的调度方式

心跳通过 **每分钟轮询**（`_heartbeat_check`）触发。当从上次的 `heartbeat_start` 起经过有效间隔（应用 Activity Level 后、下限 5 分钟取整、基于名称的 0〜9 分钟偏移）时，或上次的 `heartbeat_done` 预约的时刻（`state/heartbeat_next.json`）到来时启动。预约可跨重启保留，文件不存在或损坏时按间隔运行。

full 配置的模型（models.json 的 `harness_profile` 不存在或为 `full`）以及因 fallback 切换到 full 模型的轮次，不使用预约而按间隔起床，并在 `heartbeat.full_profile_hard_timeout_seconds`（默认 900 秒）时截断。

### 后台工具（core/tasks/background.py）

`core/tasks/background.py` 不是心跳/Cron 的调度本身，而是负责**长时间工具调用的后台执行**（包括状态的 JSON 持久化）。运行详情和 CLI 路径也请参阅 `common_knowledge/operations/background-tasks.md`。

#### BackgroundTaskManager

- **保存位置**：`state/background_tasks/{task_id}.json`。`task_id` 为 UUID 的前 12 个字符（16 进制）。每个文件记录 `task_id`, `anima_name`, `tool_name`, `tool_args`, `status`, `created_at`, `completed_at`, `result`, `error`。
- **状态 (`TaskStatus`)**：`pending` / `running` / `completed` / `failed`。在 `submit` / `submit_async` 中，投入后立即以 `running` 写入 JSON，完成或异常时更新为 `completed` / `failed`。
- **执行 API**：`submit(tool_name, tool_args, execute_fn)` 将同步 callable 通过 `asyncio` 的 `run_in_executor` 在线程池中执行。`submit_async` 直接 await 异步 callable。提供 `get_task`（内存优先，若无则磁盘）、`list_tasks`（也合并磁盘上的 JSON，按创建时刻从新到旧）、`active_count`（内存上的 `running` 条数）。
- **完成回调**：传给 `on_complete` 的异步函数会在任务保存后被调用。即使回调内出现异常，任务结果也会保留，仅记录到日志（典型是与写入 `state/background_notifications/` 组合，在 **下次心跳** 中读取、删除并纳入会话上下文的路径）。
- **候选判定 `is_eligible(tool_name)`**：若映射中存在键则为后台对象。键接受以下两者。(1) **schema 名**（例：`generate_3d_model`）— Mode A 的外部工具分发等。(2) **`ツール名:サブコマンド`**（例：`image_gen:pipeline`）— 在各工具模块的 `EXECUTION_PROFILE` 中，`background_eligible: true` 的条目由 `get_eligible_tools_from_profiles()` 以此格式登记（Mode S 的 `submit` 路径等）。
- **候选工具映射的构建 `from_profiles()`**：将以下 3 层用 dict 的 `update` 合并，并以 **后者优先** 覆盖。(1) `_DEFAULT_ELIGIBLE_TOOLS`（代码默认）(2) 参数 `profiles`（`EXECUTION_PROFILE` 聚合）(3) 参数 `config_eligible`（通常是从 `config.json` 的 `background_task.eligible_tools` 展开 `threshold_s` 得到的 `名前 → 秒`）。值为用于配置联动的预期秒数（整数）。
- **代码默认 `_DEFAULT_ELIGIBLE_TOOLS`（秒）**：`generate_character_assets` 30、`generate_fullbody` / `generate_bustup` / `generate_icon` / `generate_chibi` 各 30、`generate_3d_model` / `generate_rigged_model` / `generate_animations` 各 30、`local_llm` 60、`run_command` 60。
- **清理 `cleanup_old_tasks(max_age_hours=24)`**：`status` 在 `completed` / `failed` 中删除 `completed_at` **比参数指定的时间（默认 24 小时）更旧** 的 JSON。此外，仍为 `running` 且从 `created_at` 起经过 **超过 48 小时** 的文件会作为崩溃孤儿删除。返回值为删除件数。
- **保留时间**：`cleanup_old_tasks` 的完成任务保留时间由参数 `max_age_hours`（默认 24 小时）指定。没有对应的 `config.json` 配置键。

- **其他服务器定时任务**：除按 Anima 的 `cron.md` 之外，生命周期会注册内存维护、RAG 等系统 Cron（例：每日整合 02:00、每日索引 04:00）。时刻以配置时区为基准。

### 心跳配置的热重载

在文件系统上更新 HEARTBEAT.md 后，下次心跳执行时 `_check_schedule_freshness()` 会检测到变更，SchedulerManager 会自动重载调度。
无需重启服务器（MAY skip restart）。APScheduler 的任务会被重新登记。

## Per-anima Heartbeat 间隔配置

### 在 status.json 中的配置

root 管理员可以在 root CLI/API 中配置 Anima 单独的 `heartbeat_interval_minutes`。值保存在 root 所有的 `status.json` 中，不会从 Anima 进程进行编辑。

```json
{
  "heartbeat_interval_minutes": 60
}
```

- 可配置范围：1〜1440 分钟（1 天）
- 未配置时：回退到 `config.json` 的 `heartbeat.interval_minutes`（默认 30 分钟）
- `status.json` 归 root 所有。管理员可以在服务器停止期间通过 `animaworks config set animas.<name>.heartbeat_interval_minutes <minutes>` 配置单独的覆盖值。服务器启动期间，CLI 会通过 root API 反映。Anima 进程不会编辑此文件。

### 推荐指南

| 状况 | 推荐间隔 | 理由 |
|------|----------|------|
| 活跃的开发项目进行中 | 15〜30 分钟 | 需要频繁掌握状况 |
| 常规业务 | 30〜60 分钟 | 默认。平衡的频率 |
| 低负载・待机状态 | 60〜120 分钟 | 节约成本。没有任务时设置更长 |
| 长期休眠・非活跃 | 120〜1440 分钟 | 以最小限度的巡回掌握状况 |

### 与 Activity Level 的关系

当设置了全局 Activity Level（10%〜400%）时，实际间隔按以下公式计算：

```
実効間隔 = ベース間隔 / (Activity Level / 100)
```

例：基础 30 分钟、Activity Level 50% → 实际 60 分钟
例：基础 30 分钟、Activity Level 200% → 实际 15 分钟

- 实际间隔的下限为 5 分钟（无论怎么提升也不会低于 5 分钟）

### Activity Schedule（按时间段自动切换 / 夜间模式）

根据时间段自动切换 Activity Level 的机制。
用于在夜间或休息日降低成本，或仅在业务时间段内活跃运行的情况。

#### 机制

- 在 `config.json` 的 `activity_schedule` 中设置时间段条目
- 每分钟检查当前时刻，自动将 Activity Level 更改为对应时间段的级别
- Activity Level 变化后，所有 Anima 的心跳会立即重新调度

#### 配置格式

每个条目包含 `start`（开始时刻）、`end`（结束时刻）、`level`（Activity Level %）三个字段：

```json
{
  "activity_schedule": [
    {"start": "09:00", "end": "22:00", "level": 100},
    {"start": "22:00", "end": "06:00", "level": 30}
  ]
}
```

- 时刻为 `HH:MM` 格式（24 小时制）
- **支持跨日期**：可以指定 `"22:00"` 〜 `"06:00"` 这样 start > end（覆盖深夜时段）
- `level` 的范围为 10〜400
- 最多 24 个条目
- 使用空数组 `[]` 可禁用调度模式（恢复为固定 Activity Level）

#### 配置方法

- **Settings UI**：夜间模式复选框 + 时间段・级别设置
- **API**：向 `PUT /api/settings/activity-schedule` 发送上述 JSON
- **root 配置 API**：使用 Settings UI，或向 `PUT /api/settings/activity-schedule` 发送上述 JSON。不要从 Anima 进程直接编辑 `config.json`

#### 注意事项

- 手动更改 Activity Level 时，当前时间段对应的调度条目也会联动更新
- 调度在服务器启动时也会立即应用（按启动时点的时刻设置为对应级别）
- 当不属于任何时间段时，维持最后设置的 Activity Level

## 什么是 Cron 任务

Cron 是“在既定时间自动执行的任务”。心跳是“定期巡回”，而 Cron 是“定时业务”。

例：
- 每天早上 9:00 制定业务计划
- 每周五 17:00 进行周度回顾
- 每天 2:00 执行备份脚本

## cron.md 的配置

Cron 任务以 Markdown + YAML 格式定义在 `cron.md` 中。
文件路径：`~/.animaworks/animas/{name}/cron.md`

上司编辑下属 Anima 的 `cron.md` 时，不要直接操作文件，而应使用 `read_memory_file` / `write_memory_file`，并以 `../{anima_name}/cron.md` 这样的相对路径指定。

### 基本格式

每个任务以 `## タスク名` 标题开始，在正文开头用 `schedule:` 指令记载标准 5 字段 cron 表达式。

```markdown
# Cron: {name}

## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
長期記憶から昨日の進捗を確認し、今日のタスクを計画する。
理念と目標に照らして優先順位を判断する。
結果は state/current_state.md に書き出す。

## 週次振り返り
schedule: 0 17 * * 5
type: llm
今週のepisodes/を読み返し、パターンを抽出してknowledge/に統合する。
```

旧格式（如 `## タスク名（毎日 9:00 JST）` 那样在括号内写调度的方式）会在服务器启动时或通过 `animaworks migrate` 自动转换为新格式。

### CronTask 的 schema

每个任务在内部被解析为以下 `CronTask` 模型：

| 字段 | 类型 | 默认值 | 说明 |
|-----------|------|-----------|------|
| `name` | str | （必填） | 任务名。从 `##` 标题中提取 |
| `schedule` | str | （必填） | 标准 5 字段 cron 表达式。从 `schedule:` 指令中提取 |
| `type` | str | `"llm"` | 任务类型：`"llm"` 或 `"command"` |
| `description` | str | `""` | LLM 型的指令文（在 type: llm 中使用） |
| `command` | str \| None | `None` | Command 型的 bash 命令 |
| `tool` | str \| None | `None` | Command 型的内部工具名 |
| `args` | dict \| None | `None` | tool 的参数（YAML 格式） |
| `skip_pattern` | str \| None | `None` | Command 型：若 stdout 匹配此正则表达式，则跳过 follow-up LLM |
| `trigger_heartbeat` | bool | `True` | Command 型：若为 `False`，则跳过命令输出后的 follow-up cron LLM |

## LLM 型 Cron 任务

`type: llm` 是智能体（LLM）伴随判断・思考执行的任务。
description 中写的指令会作为提示词传递给智能体。

### 特点

- 智能体使用工具、搜索记忆、做出判断
- 结果是不定形的（每个任务输出不同）
- 执行需要模型的 API 调用（产生成本）

### 记述示例

```markdown
## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
昨日の episodes/ を読み返し、今日のタスクを計画する。
優先順位は理念と目標に照らして判断する。
結果は state/current_state.md に書き出す。
正本タスク一覧（`list_tasks`） の未着手タスクも確認し、必要なら優先度を見直す。
```

description（`type:` 行之后的正文）应（SHOULD）包含以下内容：
- 确认什么（输入）
- 如何判断（基准）
- 输出什么（成果物）

## Command 型 Cron 任务

`type: command` 是不经过智能体判断、执行既定命令或工具的任务。
适合确定性的处理（备份、发送通知等）。

### bash 命令型

```markdown
## バックアップ実行
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh
```

在 `command:` 中以一行记载 bash 命令。
命令通过 shell 执行。

### 内部工具型

```markdown
## Slack朝の挨拶
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "おはようございます！本日もよろしくお願いします。"
```

在 `tool:` 中记载内部工具名，在 `args:` 中以 YAML 格式记载参数。
args 作为 YAML 的缩进块被解析（2 空格缩进）。

### Command 型的 follow-up 控制

Command 型任务在命令正常结束且存在 stdout 时，会将其输出传递给 LLM 进行 follow-up 分析（在相当于 heartbeat 的上下文中执行）。

- **`trigger_heartbeat: false`** — 跳过 follow-up LLM（当不需要分析输出时）
- **`skip_pattern: <正規表現>`** — 若 stdout 匹配此正则表达式，则跳过 follow-up

```markdown
## ログ取得（出力分析不要）
schedule: 0 8 * * *
type: command
trigger_heartbeat: false
command: /usr/local/bin/fetch-logs.sh

## 監視チェック（"OK" のときは分析不要）
schedule: */15 * * * *
type: command
skip_pattern: ^OK$
command: /usr/local/bin/health-check.sh
```

### LLM 型与 Command 型的使用区分

| 观点 | LLM 型 | Command 型 |
|------|--------|-----------|
| 是否需要判断 | 是 | 否 |
| API 成本 | 有 | 无 |
| 输出的可预测性 | 不定形 | 确定性 |
| 适合的任务 | 计划制定、回顾、文章撰写 | 备份、发送通知、数据获取 |
| 出错时的应对 | 智能体自主处理 | 仅记录到日志 |

犹豫时的指南：
- “只是每次做同样的事”→ Command 型（SHOULD）
- “根据状况判断会变化”→ LLM 型（SHOULD）
- “命令执行 + 结果解读”→ LLM 型，在 description 中指示执行命令

## 调度记法

cron.md 的 `schedule:` 指令中记载 **标准 5 字段 cron 表达式**。

### 标准 cron 表达式（必填）

```
分 時 日 月 曜日
```

例：
- `0 9 * * *` — 每天 9:00
- `0 9 * * 1-5` — 工作日 9:00
- `*/30 9-17 * * *` — 9:00〜17:00 每 30 分钟
- `0 2 1 * *` — 每月 1 日 2:00
- `0 17 * * 5` — 每周五 17:00

时区可在 `config.json` 的 `system.timezone` 中配置。未配置时自动检测系统时区。

### 从日语调度迁移

以旧格式（`## タスク名（毎日 9:00 JST）`）书写的 cron.md 会在服务器启动时或通过 `animaworks migrate` 自动转换为标准 cron 表达式。转换对应表：

| 日语记法 | cron 表达式示例 |
|-----------|----------|
| `毎日 HH:MM` | `0 9 * * *` |
| `平日 HH:MM` | `0 9 * * 1-5` |
| `毎週{曜日} HH:MM` | `0 17 * * 5`（周五） |
| `毎月N日 HH:MM` | `0 9 1 * *` |
| `X分毎` | `*/5 * * * *` |
| `X時間毎` | `0 */2 * * *` |

`隔週`、`毎月最終日`、`第N曜日` 无法自动转换。请手动记载 cron 表达式。

## cron_logs 的确认方法

Cron 任务的执行结果会记录到服务器日志中。
也会通过 WebSocket 作为 `anima.cron` 事件广播。

日志的确认方法：
- 服务器日志：`animaworks.lifecycle` logger 的 INFO 级别
- Web UI：显示在仪表盘的活动 feed 中
- episodes/: LLM 型任务的情况下，智能体自身会向 episodes/ 写日志（SHOULD）

LLM 型任务的结果作为 `CycleResult` 记录，包含以下信息：
- `trigger`：`"cron"`
- `action`：智能体的行动摘要
- `summary`：结果的摘要文本
- `duration_ms`：执行时间（毫秒）
- `context_usage_ratio`：上下文使用率

## 常见的 Cron 配置示例

### 基本集（推荐所有 Anima）

```markdown
# Cron: {name}

## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
episodes/ から昨日の行動を確認し、正本タスク一覧（`list_tasks`） の未着手タスクを見直す。
今日の優先タスクを決め、state/current_state.md を更新する。

## 週次振り返り
schedule: 0 17 * * 5
type: llm
今週の episodes/ を読み返し、パターンや教訓を抽出する。
重要な知見は knowledge/ に書き出す。
繰り返し行った作業があれば procedures/ に手順化を検討する。
```

### 外部集成任务

```markdown
## Slack日報送信
schedule: 0 18 * * 1-5
type: command
tool: slack_send
args:
  channel: "#daily-report"
  message: "本日の業務完了しました。詳細は明日の朝礼で共有します。"

## GitHub Issue 確認
schedule: 0 10 * * 1-5
type: llm
担当リポジトリの新しい Issue と PR を確認する。
重要なものがあれば supervisor に報告する。
```

### 记忆维护

```markdown
## 知識の棚卸し
schedule: 0 10 1 * *
type: llm
knowledge/ の全ファイルを確認し、古い情報や矛盾する記載を整理する。
重要度の低い知識はアーカイブを検討する。

## 手順書の更新確認
schedule: 0 10 * * 1
type: llm
procedures/ の手順書を確認し、実際の運用と乖離がないか見直す。
変更があれば手順書を更新する。
```

### 注释掉

不想执行的任务用 HTML 注释包围：

```markdown
<!--
## 一時停止中のタスク
schedule: 0 15 * * *
type: llm
このタスクは一時的に停止中。
-->
```

注释内的 `## ` 标题会被解析器忽略。

## Cron 配置的热重载

更新 cron.md 后，与 HEARTBEAT.md 一样，调度会自动重载。
Anima 自身改写 cron.md 时也会立即反映（self-modify 模式）。
上司可以通过 write memory 工具编辑下属的 `cron.md` / `HEARTBEAT.md`。来自被允许的上司的 `AGENTS.md` 变更请求也会被转发・授权到 root。`status.json` 的变更使用对应的面向上司的工具或 root CLI/API。不要通过 Read / Write / Edit / apply_patch / `Path.write_text` / shell 重定向等直接写入 root 所有的文件。

重载时的行为：
1. 删除该 Anima 的所有现有 cron 作业
2. 解析更新后的 cron.md，注册新的作业
3. 日志中输出 `Schedule reloaded for '{name}'`

自行更新 cron.md 时的注意事项：
- 在标题（`## タスク名`）之后紧接着放置 `schedule:` 指令（MUST）
- 调度以标准 5 字段 cron 表达式记载（MUST）
- type 行放在 schedule 之后（SHOULD）
