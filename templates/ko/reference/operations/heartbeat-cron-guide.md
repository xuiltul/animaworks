# 정기 실행 설정과 운영

하트비트(정기 순회)와 Cron(정시 작업)의 설정 방법·운영 가이드.
정기 실행의 동작을 변경하고 싶을 때나 새로운 정시 작업을 추가하고 싶을 때 참조할 것.

## 하트비트란

하트비트는 Digital Anima가 정기적으로 자동 시작되어 상황을 확인·계획하는 구조.
인간이 정기적으로 수신함을 확인하고 진행 중인 일을 재검토하는 것과 같은 행동을 자동화한 것.

### 하트비트의 역할: 변화에 대한 대응과 목표를 향한 한 걸음

하트비트는 하네스가 모은 입력(발생한 이유·이전부터의 변화·목표·자발 사건·사람에게 연락한 남은 횟수)을 받아 다음 순서로 진행한다.

1. 변화 중 수신함·cron·대기의 자동 재개가 잡지 못하는 것을 처리한다.
2. 계기가 갖춰진 자발 사건을 1개 진행하고 산출물을 남긴다.
3. 그것도 없으면 목표 격차가 가장 큰 것에 해도 되는 범위 안에서 1걸음만 손을 대고 자발 사건으로 등록한다.
4. 가까운 예정의 준비를 한다.
5. 마지막으로 `heartbeat_done`을 호출하고 성과·산출 방식·다음에 깨고 싶은 시각을 기록한다.

긴 작업(코딩·대량의 도구 호출)은 `submit_tasks`로 자신의 TaskExec에 넘기거나, 부하가 있으면 `delegate_task`로 맡긴다.

투입된 작업은 **TaskExec 경로**가 정기 Heartbeat와 독립적으로 실행한다.
TaskExec는 정본 TaskStore에서 실행 가능한 영속 작업을 가져온다. 기상 알림과 복구는 호스트가 관리하며, 구 LLM JSON 파일은 모니터링하지 않는다.

### 하트비트와 대화의 병행 동작

하트비트와 인간과의 대화는 **별도 잠금**으로 관리되므로 동시에 동작할 수 있다.
하트비트 실행 중에도 인간의 메시지에 즉시 응답 가능.

### submit_tasks를 통한 작업 투입

하트비트에서 실행해야 할 작업을 발견한 경우, `submit_tasks` 도구로 작업을 투입한다:

```
submit_tasks(batch_id="hb-20260301-api-test", tasks=[
  {"task_id": "api-test", "title": "APIテスト実施",
   "description": "Slack API接続テストを実施し、全エンドポイントの結果をレポートにまとめる。完了後 aoi に報告する。"}
])
```

`submit_tasks`는 검증 후 작업과 완전한 실행 입력을 하나의 정본 TaskStore에 일괄 저장한다.
실행권 획득과 시도 이력은 호스트가 관리한다. `in_progress`는 열람용이며, 에이전트는 `update_task`에서 `done` / `pending` / `cancelled`을 선언한다. 중단된 pending 작업은 같은 ID에 `resume: true`을 지정하여 명시적으로 재개하고, 다른 작업으로 대체하지 않는다.

**장시간 CLI 도구**(`animaworks-tool submit …`)는 `task_type="command"`으로서 TaskStore에 등록되며, PendingTaskExecutor가 시도를 획득하여 백그라운드 실행한다. 완료 결과는 `state/background_tasks/{task_id}.json`과 알림에서 확인한다. 자세한 내용은 `common_knowledge/operations/background-tasks.md`를 참조.

**주의**: 저장 위치를 직접 편집하지 않는다. 구 `state/task_queue.jsonl`과 `state/pending/`는 마이그레이션·내보내기용 증적으로 보존하고, 운용 중인 투입처로 사용하지 않는다.

단일 작업이라도 `submit_tasks`(tasks 배열 1건)를 사용한다.
여러 독립 작업은 `parallel: true`으로 병렬 실행하고, 의존 관계가 있는 경우 `depends_on`을 지정한다.
자세한 내용은 task-management를 참조.

### 하트비트의 트리거 종류

하트비트에는 두 종류의 트리거가 있다:

| 트리거 | 설명 |
|---------|------|
| 정기 하트비트 | `config.json`의 `heartbeat.interval_minutes`에 따라 APScheduler가 정기적으로 시작 |
| 메시지 트리거 | Inbox에 미수신 메시지가 도착했을 때 즉시 시작(Inbox 경로로 처리) |

메시지 트리거는 Inbox의 JSON 파일 변경 알림으로 시작한다. 알림을 놓친 경우에 대비해 45초마다 미수신을 재확인한다.
동시에 동작하는 Inbox 처리는 1개뿐이며, 실행 중에 도착한 메시지는 다음 1회에 모아서 처리한다. Provider 오류 시에는 `rate_guard`의 회복 시간을 기다리고, 미수신 메시지를 남긴다.
수신 intent에 의한 시작 필터나 메시지 기점의 cooldown / cascade 억제는 없다. 답장 방침은 시스템 프롬프트의 행동 규칙에 있다.

## HEARTBEAT.md의 설정

`HEARTBEAT.md`은 각 Anima의 설정 파일로, 활동 시간·체크 항목을 정의한다.
하트비트의 실행 간격은 `config.json`의 `heartbeat.interval_minutes`에서 설정 가능(1~1440분, 기본 30). `HEARTBEAT.md`에서는 변경할 수 없다.
각 Anima에는 이름 기반의 0~9분 오프셋이 부여되어 동시 시작을 분산한다.
파일 경로: `~/.animaworks/animas/{name}/HEARTBEAT.md`

상급자가 부하 Anima의 `HEARTBEAT.md`를 편집하는 경우, 직접 파일 조작이 아니라 `read_memory_file` / `write_memory_file`을 사용하고, `../{anima_name}/HEARTBEAT.md`과 같은 상대 경로로 지정한다.

### 포맷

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

### 설정 필드

**실행 간격**:
- `config.json`의 `heartbeat.interval_minutes`(1~1440분, 기본 30) 또는 `status.json`의 `heartbeat_interval_minutes`에서 설정한다
- `heartbeat_done`의 `next_wake_minutes`로 다음 기상을 최단 20분(`heartbeat.min_next_wake_minutes`)까지 앞당길 수 있다. 늦추는 것은 현재 간격까지이며, 호출하지 않으면 현재 간격 그대로

**활동 시간**:
- `HH:MM - HH:MM` 형식으로 기재한다(예: `9:00 - 22:00`)
- 이 시간 외에는 하트비트가 시작하지 않는다
- 미설정 시 기본: 24시간(전 시간대)
- 타임존은 `config.json`의 `system.timezone`에서 설정 가능. 미설정 시 시스템 타임존을 자동 검출

**목표**:
- 1~3건. 각 건에 목적·측정 대상·데이터 위치·해도 되는 범위·산출 방식을 쓴다
- 활동 시간과 변화의 재료를 제외한 HEARTBEAT.md의 내용이 그대로 "목표"로서 프롬프트에 들어간다
- 수신함을 읽는 일·시각으로 움직이는 일·cron 점검은 각각의 경로(수신함·cron·시각 대기 작업)가 담당한다

**변화의 재료**(임의):
- `digest_command: <シェルコマンド>`의 1행. 하트비트 직전에 cron의 명령과 같은 구조로 실행하고, 출력을 "이전부터의 변화"에 덧붙인다
- 출력이 이전과 같으면 "변하지 않음: …(확인한 시각 T)"의 1행이 된다

### 실행 모델(비용 최적화)

Heartbeat / Inbox / Cron은 `background_model`이 설정되어 있는 경우, 메인 모델 대신 그 모델로 실행된다.
Chat(인간과의 대화)과 TaskExec(실작업)은 메인 모델을 유지한다.

설정 방법: `animaworks anima set-background-model {名前} claude-sonnet-5-5`
자세한 내용은 `reference/operations/model-guide.md`의 "백그라운드 모델" 섹션을 참조.

### 하트비트의 내부 동작

- **크래시 복구**: 이전 하트비트가 실패한 경우, `state/recovery_note.md`에 오류 정보가 저장된다. 다음 시작 시 프롬프트에 주입되고, 복구 후 파일은 삭제된다.
- **이전으로부터의 변화**: activity_log·cron 로그·작업 상태에서 발신자별 메시지, cron의 시작·스킵·실패, 작업 상태의 변화, 해소된 대기, 사람의 답장, fallback을 모아서 프롬프트에 넣는다(크기에 상한 있음).
- **자발 안건**: `heartbeat_done`에서 등록·기록한 자발 안건은 `state/initiatives.jsonl`에 남는다(open은 10건까지). 주 1회 평가(상급자의 `review_initiative`, GitHub의 상태, 7일간의 무반응)로 accepted／ignored／rejected가 붙고, 수용 비율이 다음 하트비트에 나온다.
- **세션 시간 제한**(`config.json`의 `heartbeat`): `soft_timeout_seconds`(기본 300초) 경과 시 랩업용 리마인더를 주입하고, `hard_timeout_seconds`을 설정하면 해당 초 수로 세션을 강제 종료한다(기본 0＝무효).
- **아이들 시 자동 컴팩트**: `heartbeat.idle_compaction_minutes`(기본 10분) — 스트림 종료 후 이 시간이 경과하면 아이들 자동 컴팩션이 실행된다(실행 엔진 측 설정).

### 정기 하트비트의 스케줄 방식

하트비트는 **1분마다 폴링**(`_heartbeat_check`)으로 발화한다. 이전 `heartbeat_start`부터 실효 간격(Activity Level 적용 후·하한 5분 반올림·이름 기반 0~9분 오프셋)이 지났을 때, 또는 이전 `heartbeat_done`가 예약한 시각(`state/heartbeat_next.json`)이 왔을 때 시작한다. 예약은 재시작을 넘어 남고, 파일이 없거나 손상되었을 때는 간격대로 동작한다.

full 프로파일의 모델(models.json의 `harness_profile`가 없거나 `full`)과 fallback으로 full의 모델로 전환된 회는 예약을 사용하지 않고 간격대로 일어나며, `heartbeat.full_profile_hard_timeout_seconds`(기본 900초)에서 중단된다.

### 백그라운드 도구(core/tasks/background.py）

`core/tasks/background.py`은 하트비트/Cron의 스케줄 자체가 아니라, **장시간 도구 호출의 백그라운드 실행**(상태의 JSON 영속화 포함)을 담당한다. 운용의 상세·CLI 경로는 `common_knowledge/operations/background-tasks.md`도 참조.

#### BackgroundTaskManager

- **저장처**: `state/background_tasks/{task_id}.json`. `task_id`은 UUID의 앞 12자(16진). 각 파일에 `task_id`, `anima_name`, `tool_name`, `tool_args`, `status`, `created_at`, `completed_at`, `result`, `error`이 기록된다.
- **상태(`TaskStatus`)**: `pending` / `running` / `completed` / `failed`. `submit` / `submit_async`에서는 투입 직후부터 `running`로 JSON이 쓰이고, 완료 또는 예외로 `completed` / `failed`으로 업데이트된다.
- **실행 API**: `submit(tool_name, tool_args, execute_fn)`은 동기 callable을 `asyncio`의 `run_in_executor`에서 스레드풀 실행한다. `submit_async`는 비동기 callable을 그대로 await한다. `get_task`(메모리 우선, 없으면 디스크), `list_tasks`(디스크상의 JSON도 병합, 생성 시각의 새로운 순), `active_count`(메모리상의 `running` 건수)을 제공한다.
- **완료 콜백**: `on_complete`에 넘긴 비동기 함수는 작업 저장 후에 호출된다. 콜백 내에서 예외가 나도 작업 결과는 유지되고 로그에 기록될 뿐(전형적으로는 `state/background_notifications/`에의 쓰기와 조합, **다음 하트비트**에서 읽기·삭제되어 대화 컨텍스트로 반입되는 경로).
- **후보 판정 `is_eligible(tool_name)`**: 맵에 키가 존재하면 백그라운드 대상. 키는 다음 양쪽을 받는다. (1) **스키마 이름**(예: `generate_3d_model`) — Mode A의 외부 도구 디스패치 등. (2) **`ツール名:サブコマンド`**(예: `image_gen:pipeline`) — 각 도구 모듈의 `EXECUTION_PROFILE`에서 `background_eligible: true`의 엔트리가 `get_eligible_tools_from_profiles()`에 의해 이 형식으로 등록된다(Mode S의 `submit` 경로 등).
- **후보 도구 맵 구축 `from_profiles()`**: 다음 3층을 dict의 `update`로 병합하고, **뒤가 이김**으로 덮어쓴다. (1) `_DEFAULT_ELIGIBLE_TOOLS`(코드 기본) (2) 인수 `profiles`(`EXECUTION_PROFILE` 집약) (3) 인수 `config_eligible`(통상은 `config.json`의 `background_task.eligible_tools`에서 `threshold_s`을 전개한 `名前 → 秒`). 값은 프로파일 연계용 기대 초(정수).
- **코드 기본 `_DEFAULT_ELIGIBLE_TOOLS`(초)**: `generate_character_assets` 30, `generate_fullbody` / `generate_bustup` / `generate_icon` / `generate_chibi` 각 30, `generate_3d_model` / `generate_rigged_model` / `generate_animations` 각 30, `local_llm` 60, `run_command` 60.
- **정리 `cleanup_old_tasks(max_age_hours=24)`**: `status`이 `completed` / `failed`에서 `completed_at`가 **인수로 지정한 시간(기본 24시간)보다 오래된** JSON을 삭제한다. 추가로 `running`인 채로 `created_at`부터 **48시간 초과** 경과한 파일은 크래시 고아로 삭제한다. 반환값은 삭제 건수.
- **보유 시간**: `cleanup_old_tasks`의 완료 작업 보유 시간은 인수 `max_age_hours`(기본 24시간)로 지정한다. 대응하는 `config.json` 설정 키는 없다.

- **그 외의 서버 정시 작업**: Anima 단위의 `cron.md`과는 별도로, 라이프사이클이 메모리 보수·RAG 등의 시스템 Cron을 등록한다(예: 일일 컨솔리데이션 02:00, 일일 인덱스 04:00). 시각은 설정 타임존 기준.

### 하트비트 설정의 핫 리로드

HEARTBEAT.md을 파일 시스템상에서 업데이트하면, 다음 하트비트 실행 시 `_check_schedule_freshness()`이 변경을 검출하고 SchedulerManager가 스케줄을 자동 리로드한다.
서버 재시작은 불필요(MAY skip restart). APScheduler의 작업이 재등록된다.

## Per-anima Heartbeat 간격 설정

### status.json에서의 설정

root 관리자는 root CLI/API에서 Anima 개별 `heartbeat_interval_minutes`을 설정할 수 있습니다. 값은 root 소유 `status.json`에 저장되며, Anima 프로세스에서는 편집하지 않습니다.

```json
{
  "heartbeat_interval_minutes": 60
}
```

- 설정 가능 범위: 1〜1440분 (1일)
- 미설정 시: `config.json`의 `heartbeat.interval_minutes`(기본 30분)로 폴백
- `status.json`는 root 소유입니다. 관리자는 서버 종료 중에 `animaworks config set animas.<name>.heartbeat_interval_minutes <minutes>`에서 개별 오버라이드를 설정할 수 있습니다. 서버 시작 중에는 CLI가 root API를 통해 반영합니다. Anima 프로세스는 이 파일을 편집하지 않습니다.

### 권장 가이드라인

| 상황 | 권장 간격 | 이유 |
|------|----------|------|
| 활발한 개발 프로젝트 중 | 15〜30분 | 빈번한 상황 파악 필요 |
| 일반 업무 | 30〜60분 | 기본값. 균형 잡힌 빈도 |
| 저부하・대기 상태 | 60〜120분 | 비용 절약. 작업이 없으면 길게 |
| 장기 휴면・비활성 | 120〜1440분 | 최소한의 순회로 상황 파악 |

### Activity Level과의 관계

글로벌 Activity Level(10%〜400%)이 설정되어 있는 경우, 실효 간격은 다음 식으로 계산됩니다:

```
実効間隔 = ベース間隔 / (Activity Level / 100)
```

예: 베이스 30분, Activity Level 50% → 실효 60분
예: 베이스 30분, Activity Level 200% → 실효 15분

- 실효 간격의 하한은 5분 (아무리 부스트해도 5분 미만이 되지 않음)

### Activity Schedule (시간대별 자동 전환 / 나이트 모드)

Activity Level을 시간대에 따라 자동으로 전환하는 구조.
야간이나 휴일에 비용을 억제하고 싶은 경우나, 업무 시간대에만 활발히 동작시키고 싶은 경우에 사용합니다.

#### 구조

- `config.json`의 `activity_schedule`에 시간대 엔트리를 설정
- 1분마다 현재 시각을 체크하고, 해당하는 시간대의 레벨로 Activity Level을 자동 변경
- Activity Level이 변경되면, 모든 Anima의 하트비트가 즉시 리스케줄됨

#### 설정 포맷

각 엔트리는 `start`(시작 시각), `end`(종료 시각), `level`(Activity Level %)의 3개 필드:

```json
{
  "activity_schedule": [
    {"start": "09:00", "end": "22:00", "level": 100},
    {"start": "22:00", "end": "06:00", "level": 30}
  ]
}
```

- 시각은 `HH:MM` 형식 (24시간 표기)
- **날짜 넘김 지원**: `"22:00"` 〜 `"06:00"`처럼 start > end 지정 가능 (심야대 커버)
- `level`은 10〜400 범위
- 최대 24 엔트리까지
- 빈 배열 `[]`로 스케줄 모드 비활성화 (고정 Activity Level로 복귀)

#### 설정 방법

- **Settings UI**: 나이트 모드 체크박스 + 시간대・레벨 설정
- **API**: `PUT /api/settings/activity-schedule`에 위 JSON을 전송
- **root 설정 API**: Settings UI를 사용하거나, 위 JSON을 `PUT /api/settings/activity-schedule`에 전송. Anima 프로세스에서 `config.json`을 직접 편집하지 않음

#### 주의점

- Activity Level을 수동으로 변경하면, 현재 시간대에 해당하는 스케줄 엔트리도 연동하여 업데이트됨
- 스케줄은 서버 시작 시에도 즉시 적용됨 (시작 시점의 시각으로 해당 레벨에 설정)
- 어느 시간대에도 해당하지 않는 경우, 마지막으로 설정된 Activity Level이 유지됨

## Cron 작업이란

Cron은 "정해진 시간에 자동 실행되는 작업". 하트비트가 "정기 순회"인 반면, Cron은 "정시 업무".

예:
- 매일 아침 9:00에 업무 계획을 세운다
- 매주 금요일 17:00에 주간 회고를 한다
- 매일 2:00에 백업 스크립트를 실행한다

## cron.md 설정

Cron 작업은 `cron.md`에 Markdown + YAML 형식으로 정의합니다.
파일 경로: `~/.animaworks/animas/{name}/cron.md`

상급자가 부하 Anima의 `cron.md`을 편집하는 경우, 직접 파일 조작이 아니라 `read_memory_file` / `write_memory_file`를 사용하고, `../{anima_name}/cron.md`와 같은 상대 경로로 지정합니다.

### 기본 포맷

각 작업은 `## タスク名` 제목으로 시작하며, 본문 선두에 `schedule:` 디렉티브로 표준 5필드 cron 식을 기재합니다.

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

구형 형식(`## タスク名（毎日 9:00 JST）`처럼 괄호 안에 스케줄을 쓰는 형식)은 서버 시작 시 또는 `animaworks migrate`에서 신형 형식으로 자동 변환됩니다.

### CronTask 스키마

각 작업은 내부적으로 다음 `CronTask` 모델로 파싱됩니다:

| 필드 | 타입 | 기본값 | 설명 |
|-----------|------|-----------|------|
| `name` | str | (필수) | 작업 이름. `##` 제목에서 추출됨 |
| `schedule` | str | (필수) | 표준 5필드 cron 식. `schedule:` 디렉티브에서 추출 |
| `type` | str | `"llm"` | 작업 종류: `"llm"` 또는 `"command"` |
| `description` | str | `""` | LLM형 지침문 (type: llm에서 사용) |
| `command` | str \| None | `None` | Command형 bash 명령 |
| `tool` | str \| None | `None` | Command형 내부 도구 이름 |
| `args` | dict \| None | `None` | tool의 인수 (YAML 형식) |
| `skip_pattern` | str \| None | `None` | Command형: stdout이 이 정규식에 매치되면 follow-up LLM을 스킵 |
| `trigger_heartbeat` | bool | `True` | Command형: `False`이면 명령 출력 후의 follow-up cron LLM을 스킵 |

## LLM형 Cron 작업

`type: llm`은 에이전트(LLM)가 판단・사고를 수반하여 실행하는 작업.
description에 작성된 지침이 프롬프트로서 에이전트에 전달됩니다.

### 특징

- 에이전트가 도구를 사용하고, 기억을 검색하고, 판단을 내림
- 결과는 불정형 (작업마다 다른 출력)
- 실행에는 모델의 API 콜이 필요 (비용 발생)

### 기술 예

```markdown
## 毎朝の業務計画
schedule: 0 9 * * *
type: llm
昨日の episodes/ を読み返し、今日のタスクを計画する。
優先順位は理念と目標に照らして判断する。
結果は state/current_state.md に書き出す。
正本タスク一覧（`list_tasks`） の未着手タスクも確認し、必要なら優先度を見直す。
```

description(`type:` 행 이후의 본문)에는 다음을 포함해야 함(SHOULD):
- 무엇을 확인하는가 (입력)
- 어떻게 판단하는가 (기준)
- 무엇을 출력하는가 (산출물)

## Command형 Cron 작업

`type: command`은 에이전트의 판단을 거치지 않고, 정해진 명령이나 도구를 실행하는 작업.
확정적인 처리(백업, 알림 전송 등)에 적합합니다.

### bash 명령형

```markdown
## バックアップ実行
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh
```

`command:`에 bash 명령을 1행으로 기재합니다.
명령은 셸을 통해 실행됩니다.

### 내부 도구형

```markdown
## Slack朝の挨拶
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "おはようございます！本日もよろしくお願いします。"
```

`tool:`에 내부 도구 이름, `args:`에 YAML 형식으로 인수를 기재합니다.
args는 YAML의 인덴트 블록으로 파싱됩니다 (2스페이스 인덴트).

### Command형의 follow-up 제어

Command형 작업은 명령이 정상 종료되고 stdout이 있는 경우, 그 출력을 LLM에 전달하여 follow-up 분석을 수행합니다 (heartbeat 상당의 컨텍스트에서 실행).

- **`trigger_heartbeat: false`** — follow-up LLM을 스킵 (출력 분석이 불필요한 경우)
- **`skip_pattern: <正規表現>`** — stdout이 이 정규식에 매치되면 follow-up을 스킵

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

### LLM형과 Command형의 구분 사용

| 관점 | LLM형 | Command형 |
|------|--------|-----------|
| 판단이 필요한가 | 예 | 아니오 |
| API 비용 | 있음 | 없음 |
| 출력의 예측 가능성 | 불정형 | 확정적 |
| 적합한 작업 | 계획 수립, 회고, 문서 작성 | 백업, 알림 전송, 데이터 취득 |
| 오류 시 대응 | 에이전트가 자율 대처 | 로그에 기록만 |

헷갈릴 경우의 가이드라인:
- "매번 같은 것만 하는" → Command형 (SHOULD)
- "상황에 따라 판단이 바뀌는" → LLM형 (SHOULD)
- "명령 실행 + 결과 해석" → LLM형으로 description에 명령 실행을 지시

## 스케줄 표기

cron.md의 `schedule:` 디렉티브에는 **표준 5필드 cron 식**을 기재합니다.

### 표준 cron 식 (필수)

```
分 時 日 月 曜日
```

예:
- `0 9 * * *` — 매일 9:00
- `0 9 * * 1-5` — 평일 9:00
- `*/30 9-17 * * *` — 9:00〜17:00의 30분마다
- `0 2 1 * *` — 매월 1일 2:00
- `0 17 * * 5` — 매주 금요일 17:00

타임존은 `config.json`의 `system.timezone`에서 설정 가능. 미설정 시 시스템 타임존을 자동 검출.

### 일본어 스케줄에서의 이행

구형 형식(`## タスク名（毎日 9:00 JST）`)으로 작성된 cron.md은 서버 시작 시 또는 `animaworks migrate`에서 표준 cron 식으로 자동 변환됩니다. 변환 대응표:

| 일본어 표기 | cron 식 예 |
|-----------|----------|
| `毎日 HH:MM` | `0 9 * * *` |
| `平日 HH:MM` | `0 9 * * 1-5` |
| `毎週{曜日} HH:MM` | `0 17 * * 5`(금요일) |
| `毎月N日 HH:MM` | `0 9 1 * *` |
| `X分毎` | `*/5 * * * *` |
| `X時間毎` | `0 */2 * * *` |

`隔週`, `毎月最終日`, `第N曜日`은 자동 변환 불가. 수동으로 cron 식을 기재합니다.

## cron_logs 확인 방법

Cron 작업의 실행 결과는 서버 로그에 기록됩니다.
WebSocket을 통해 `anima.cron` 이벤트로서 브로드캐스트도 됩니다.

로그 확인 방법:
- 서버 로그: `animaworks.lifecycle` 로거의 INFO 레벨
- Web UI: 대시보드의 액티비티 피드에 표시
- episodes/: LLM형 작업의 경우, 에이전트 자신이 episodes/에 로그를 작성 (SHOULD)

LLM형 작업의 결과는 `CycleResult`로서 기록되며, 다음 정보를 포함합니다:
- `trigger`: `"cron"`
- `action`: 에이전트의 행동 요약
- `summary`: 결과의 요약 텍스트
- `duration_ms`: 실행 시간 (밀리초)
- `context_usage_ratio`: 컨텍스트 사용률

## 자주 있는 Cron 설정 예

### 기본 세트 (전 Anima 권장)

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

### 외부 연동 작업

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

### 기억 메인터넌스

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

### 주석 처리

실행하고 싶지 않은 작업은 HTML 주석으로 감쌉니다:

```markdown
<!--
## 一時停止中のタスク
schedule: 0 15 * * *
type: llm
このタスクは一時的に停止中。
-->
```

주석 내의 `## ` 제목은 파서에 무시됩니다.

## Cron 설정의 핫 리로드

cron.md을 업데이트하면, HEARTBEAT.md과 마찬가지로 스케줄이 자동 리로드됩니다.
Anima 자신이 cron.md을 재작성한 경우에도 즉시 반영됩니다 (self-modify 패턴).
상급자는 부하의 `cron.md` / `HEARTBEAT.md`을 write memory 도구로 편집할 수 있습니다. 허가된 상급자로부터의 `AGENTS.md` 변경 요청도 root로 전송・인가됩니다. `status.json`의 변경에는 대응하는 상급자용 도구 또는 root CLI/API을 사용합니다. root 소유 파일을 Read / Write / Edit / apply_patch / `Path.write_text` / 셸 리다이렉트 등으로 직접 쓰지 않습니다.

리로드 시의 동작:
1. 해당 Anima의 기존 cron 작업을 모두 삭제
2. 업데이트 후의 cron.md을 파싱하고, 새로운 작업을 등록
3. 로그에 `Schedule reloaded for '{name}'`가 출력됨

스스로 cron.md을 업데이트하는 경우의 주의점:
- 제목(`## タスク名`) 직후에 `schedule:` 디렉티브를 둔다 (MUST)
- 스케줄은 표준 5필드 cron 식으로 기재한다 (MUST)
- type 행은 schedule 직후에 둔다 (SHOULD)
