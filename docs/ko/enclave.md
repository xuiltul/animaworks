<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/enclave.md -->
<!-- i18n: source-sha256=b35f7e9a19033be63a62e573f02dbffdf43a79783bbb78de0d439d2a1d379856 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# Enclave 구축 및 운영

Enclave는 SaaS의 개인 정보 등을 다루는 Anima를 본체의 실행 환경에서 분리하는 메커니즘이다. 데이터 참조는 격리 측의 JSONL 파일로 제한하고, 본체와의 통신은 Unix 도메인 소켓으로 제한한다. 외부로 반환하는 답변은 egress 파이프라인에서 검사하며, 결과 집계와 감사 기록을 확인할 수 있다.

## 개요

```mermaid
flowchart LR
    H[Host Anima] -->|enclave_ask| S[Unix socket]
    S --> G[Isolated gateway]
    G --> A[entry anima]
    A -->|enclave_records_search / get| D[(Configured JSONL)]
    A -->|Results| R[(Isolated raw directory)]
    A -->|Answer| E[Egress pipeline]
    E -->|Checked facts| G
    G -->|Audit ID and facts| H
    E --> Q[(Audit log)]
```

격리 측의 `enclave_records_search` 및 `enclave_records_get`는 설정된 데이터셋만 읽고, 검색한 레코드와 각종 도구의 전체 내용을 `raw_dir`에 저장한 뒤 `raw_path`를 반환한다. 검색 결과는 `records`에, 단건 조회 결과는 `record`에 저장된다. 저장 위치는 기본적으로 `ANIMAWORKS_DATA_DIR/raw/YYYYMMDD`이며, 디렉터리 mode는 `0700`, 파일 mode는 `0600`이다. 데이터셋 경로는 `ANIMAWORKS_DATA_DIR` 내부로 제한된다. 호스트 측에는 JSONL 본문을 반환하지 않으며, Web UI에는 연결 상태와 당일 성공·차단 건수만 표시한다.

## OS 사용자 및 그룹

다음은 Linux에서의 예시다. 사용자·그룹 및 systemd 작업은 관리자 권한으로 수행한다.

```bash
groupadd --system animaworks-enclave
useradd --system --create-home --home-dir /home/aw-enclave \
  --gid animaworks-enclave --shell /usr/sbin/nologin aw-enclave
```

본체 측 서비스가 소켓에 연결하는 OS 사용자를 그룹에 추가한다. `<host-user>`는 본체 측 서비스의 실제 사용자 이름으로 바꾼다.

```bash
HOST_USER=host-service-user  # 本体側サービスの実ユーザー名に置き換える
usermod --append --groups animaworks-enclave "$HOST_USER"
id -u "$HOST_USER"
```

표시된 UID를 격리 측의 `allowed_peer_uids`로 지정한다. 그룹을 추가한 뒤에는 본체 측 서비스를 다시 시작해 새 보조 그룹을 반영한다. 격리 측 데이터 디렉터리와 anima 디렉터리는 실행 사용자가 소유하게 하고, 다른 사용자가 읽을 수 없도록 권한을 설정한다. 시작 시 가드를 위반하면 `doctor`에 이유가 표시된다.

## 격리 측 설정

격리 사용자의 `~/.animaworks/config.json`에 `enclave`을 설정한다. `datasets.<name>.path`는 data directory로부터의 상대 경로이며, `.jsonl` 파일을 지정한다. `searchable_fields`에 없는 항목은 검색 대상이 되지 않는다.

```json
{
  "enclave": {
    "enabled": true,
    "raw_dir": "raw",
    "name": "saas-data",
    "socket_path": "/run/animaworks-enclave/aw-enclave.sock",
    "socket_group": "animaworks-enclave",
    "entry_anima": "entry-anima",
    "allowed_peer_uids": [1001],
    "allowed_llm_credentials": ["anthropic"],
    "max_concurrency": 2,
    "request_timeout_s": 900,
    "datasets": {
      "customers": {
        "path": "data/customers.jsonl",
        "id_field": "customer_id",
        "searchable_fields": ["customer_id", "name", "kana", "email"]
      },
      "tickets": {
        "path": "data/tickets.jsonl",
        "id_field": "ticket_id",
        "searchable_fields": ["ticket_id", "customer_id", "category", "body"]
      }
    },
    "egress": {
      "stages": [{"type": "masker", "profile": "default"}]
    }
  }
}
```

`allowed_llm_credentials`에는 격리 측의 각 anima가 실제로 사용하는 인증 정보 이름만 열거한다. `external_tasks.enabled`은 초기값이 `true`이므로, 격리 측에서는 `false`으로 한다. 새로 만든 anima의 `permissions.json`은 `file_roots`가 `["/"]`이 되어 있으므로, anima 자체의 디렉터리 등 필요한 범위로 다시 작성한다(그대로 두면 시작 시 가드가 시작을 거부한다). 격리 모드에서는 Slack・Discord・Zoom・GitHub Webhook의 게이트웨이를 시작하지 않는다. `human_notification`(call_human의 발송 대상)는 활성화할 수 있다. 외부 발송 대상으로 나가는 제목과 본문은 게이트웨이의 응답과 같은 egress 스테이지를 거쳐 감사 기록에 남고, 스테이지가 막은 것은 외부로 나가지 않는다(격리 측의 Web UI에는 원래 문면으로 도달한다). 발송 대상과 통신하려면 pf의 외향 제한에서 해당 목적지를 허용해 두어야 한다. 다른 시작 시 가드도 충족해야 하므로, 이벤트 내보내기나 외부 메시지 연동을 활성화하지 않고, 각 anima의 `permissions.json`에서 파일 액세스를 필요한 범위로 제한한다. entry anima의 외부 도구를 제한하는 경우 `enclave_records`을 허용한다.

서로 다른 thread의 ask를 gateway의 `max_concurrency`까지 병렬 실행하려면, entry anima의 `status.json`에 `chat_max_concurrency`(1〜10)을 설정하고, gateway의 `max_concurrency` 이상으로 한다. SQL 소스의 SSM 터널은 소스마다 1개를 모든 프로세스에서 공유한다(동시에 실행되는 쿼리는 1개의 터널 안에서 다중화된다). 고정 포트(`tunnel.local_port`)로 사용하는 경우, 터널을 다시 연결할 때는 `local_port`부터 시작하는 연속 포트 중 비어 있는 것을 1개 예약한다. 이전 터널이 포트를 놓기 전에 다시 연결하는 경우가 있으므로, `tunnel.local_port_count`은 2 이상으로 한다. egress firewall의 `--loopback-ports`에는 그 범위를 `33061-33070`처럼 전달한다.

masker의 `profile`은 `default`과 `personal_dates` 중에서 선택한다. `default`는 날짜를 모두 `[MASK-DATE]`으로 한다. `personal_dates`은 생년월일 등 제목이 붙은 날짜・「태어남」이 이어지는 날짜・일본력 날짜・2015년 이전의 날짜만 마스킹하고, 장애 발생 일시 같은 날짜는 남긴다. 버그 조사 결과를 반환하는 용도에서는 `personal_dates`를 사용한다.

인증에는 `auth.json`의 password 모드를 사용하고, localhost를 신뢰하지 않는 설정으로 한다. 비밀번호 평문은 저장하지 않고, `password_hash`에는 앱이 생성한 Argon2id 해시를 설정한다.

```json
{
  "auth_mode": "password",
  "trust_localhost": false,
  "owner": {
    "username": "operator",
    "password_hash": "$argon2id$v=19$m=65536,t=3,p=4$<salt-and-hash>",
    "role": "owner"
  },
  "users": [],
  "sessions": {},
  "token_version": 1,
  "secret_key": ""
}
```

`password_hash`의 값은 형식을 나타내는 플레이스홀더이며, 그대로 사용하지 않는다. 인증 사용자를 Web UI의 사용자 설정에서 생성한 경우에는 생성된 해시를 보관한다.

## systemd로 시작하기

`templates/_shared/systemd/animaworks-enclave@.service`은 `%i`를 실행 사용자 이름으로 사용하는 템플릿이다. `ExecStart`의 가상 환경 경로와 포트를 배포 위치에 맞게 바꾼 뒤, 관리자 권한으로 systemd unit 디렉터리에 배치한다.

```bash
install -m 0644 templates/_shared/systemd/animaworks-enclave@.service \
  /etc/systemd/system/animaworks-enclave@.service
systemctl daemon-reload
systemctl enable --now animaworks-enclave@aw-enclave.service
```

템플릿은 `User=%i`, 전용 `RuntimeDirectory`, `UMask=0077`, `NoNewPrivileges=yes`, `PrivateTmp=yes`, `ProtectSystem=strict`를 설정한다. 쓰기 대상은 `/home/%i/.animaworks`만 허용하고, `ProtectHome=tmpfs` 및 `BindPaths=/home/%i`를 통해 해당 사용자의 home만 공개한다. 예시의 HTTP 포트는 본체 측과 충돌하지 않는 값으로 설정한다. gateway는 Unix 소켓으로 통신하므로 HTTP bind address는 loopback으로 제한한다.

## macOS에서의 시작

macOS에서는 systemd 대신 launchd를 사용한다. 격리용 OS 사용자와 그룹을 만들고, 본체 측 사용자를 그룹에 추가한다(이하는 예시. uid는 500 미만의 빈 번호를 사용한다).

```bash
dseditgroup -o create -i 299 animaworks-enclave
sysadminctl -addUser _awenclave -UID 299 -GID 299 -shell /usr/bin/false -home /Users/_awenclave
dseditgroup -o edit -a "$HOST_USER" -t user animaworks-enclave
```

소켓은 재시작으로 사라지지 않는 곳에 두고, 디렉터리를 격리 사용자와 그룹의 `0750`로 한다(예: `/usr/local/var/animaworks-enclave`). macOS의 gateway는 접속 원본 uid를 `LOCAL_PEERCRED`으로 확인한다. `allowed_peer_uids`의 지정 방법은 Linux와 같다.

macOS 업데이트로 소켓 디렉터리가 사라질 수 있다. 상위 디렉터리에 격리 사용자가 쓸 수 없는 배치에서는, 격리 인스턴스가 디렉터리를 다시 만들 수 없어 시작에 계속 실패한다. `com.animaworks.enclave-rundir.plist`를 읽어 두면, 시작 시 root가 디렉터리를 다시 만든다.

`templates/_shared/launchd/com.animaworks.enclave.plist`은 격리 인스턴스의 LaunchDaemon(`UserName`・`Umask=0077`・`ProcessType=Interactive`), `com.animaworks.enclave-egress.plist`은 외향 통신 제한을 시작 시와 매시 적용하는 root의 LaunchDaemon, `com.animaworks.enclave-rundir.plist`은 소켓 디렉터리를 시작 시 다시 만드는 root의 LaunchDaemon이다. 사용자 이름・경로・포트를 치환하여 `/Library/LaunchDaemons/`에 두고, `launchctl bootstrap system <plist>`으로 읽어 들인다. `ProcessType`를 쓰지 않으면 launchd가 CPU와 I/O를 제한한다. 호스트가 혼잡하면 서버 시작에 몇 분이 걸리고, anima의 프로세스가 소켓을 만드는 마감일(15초)에間に合わず, 격리 인스턴스로의 요청이 모두 `Anima not found`로 실패한다. `ProcessType`을 추가하거나 변경했을 때는, `kickstart`이 아니라 `bootout`한 후 `bootstrap`한다(`kickstart`은 plist를 다시 읽지 않는다). 비밀은 `enclave.secrets_dir`에 격리 사용자 소유의 `0600` 파일로 두고, 디렉터리를 `0700`으로 한다.

외향 통신 제한은 `scripts/enclave/egress_firewall.py --backend pf`로 한다. 규칙은 pf의 앵커 `com.apple/250.AnimaworksEnclave`에 읽혀지고, 표준 `/etc/pf.conf`에서 평가되므로 `pf.conf`은 다시 쓰지 않는다. macOS에서는 pf가 `lo0`을 평가 대상 외(skip)로 하고 있는 경우가 있어, 그대로라면 격리 측에서 본체의 API 등 loopback 상의 서비스에 도달한다. `--apply`는 적용할 때마다 `lo0`의 skip을 해제한다. pf의 `user` 지정은 TCP와 UDP에만 효력이 있다. pf는 새 연결의 첫 SYN이나 UDP에서 소켓의 소유자를 찾을 수 없는 경우가 있어(macOS의 실측으로 부하 시 수천 회에 1회), 그 패킷은 어떤 `user` 규칙에도 해당하지 않고 기본으로 통과한다. 따라서 pf의 규칙은, 이 호스트의 주소에서 나가는 소유자 불명의 SYN을 막는다. 이는 호스트의 모든 사용자에게 효력이 있다(SYN은 재전송으로 통과한다. 전송 통신에는 적용하지 않는다). 소유자 불명의 UDP에는 Tailscale의 STUN이나 NAT-PMP가 항상 있으므로 막지 않고, 격리 측의 UDP는 같은 비율로 누출될 수 있다. 스크립트는 본체 측과 격리 측 어느 사용자도 다시 쓸 수 없는 root 소유의 장소로 복사하여 사용한다.

launchd에는 unit 간 의존이 없으므로, 격리 측 config의 `enclave.egress_probe`에 차단되어야 할 목적지(`HOST:PORT`의 리스트)를 지정한다. 시작 시 가드는 각 목적지로 TCP 연결을 시도하고, 연결되면 시작을 거부한다. 외부 목적지에 더해, 본체 측의 API 등 loopback 상의 목적지도 넣어 두면, loopback의 제한이 해제되어 있는 것도 검출할 수 있다. 제한이 읽혀지기 전에 시작해도, 제한 없이는 동작하지 않는다. Linux에서도 같은 설정을 사용할 수 있다.

## 한 대에 여러 개의 격리 인스턴스를 두기

신뢰 경계마다 격리 인스턴스를 하나씩 둔다. 다루는 데이터나 대화 상대가 다른 격리 인스턴스를 같은 macOS에 추가할 때는 OS 사용자·그룹·데이터 디렉터리·소켓 디렉터리·포트·LaunchDaemon·pf 앵커를 인스턴스마다 분리한다. 같은 OS 사용자로 동작하는 anima끼리는 서로의 파일을 셸에서 읽을 수 있기 때문이다.

`scripts/enclave/render_instance.py`는 JSON 사양 파일 하나에서 이것들을 한꺼번에 출력한다. 사양 예시는 `templates/_shared/enclave/instance.example.json`에 있다. 필수 항목은 `name`·`user`·`uid`·`group`·`gid`·`host_user`·`port`이며, 레이블·경로·로그 위치는 `name`에서 정해진다.

```bash
python3 scripts/enclave/render_instance.py --spec example.json --out build/example
```

출력 대상에는 다음 파일이 생성된다.

| 파일 | 내용 |
|---|---|
| `com.animaworks.enclave.<name>.plist` | 격리 인스턴스의 LaunchDaemon |
| `com.animaworks.enclave.<name>-egress.plist` | 외부 통신 제한을 시작 시와 매시 적용하는 root의 LaunchDaemon(`--name <name>` 포함) |
| `com.animaworks.enclave.<name>-boot-prep.plist`·`boot-prep.sh` | 시작 시 소켓 디렉터리를 다시 만들고, 이전 시작에서 남은 `server.pid`을 삭제하는 root의 LaunchDaemon과 스크립트 |
| `install.sh` | root로 단계별로 실행하는 설치 절차 |
| `enclave-config.json` | 격리 측 `config.json`에 넣는 `enclave` 설정 |
| `host-config.json` | 본체 측 `config.json`에 넣는 `enclaves` 설정 |

`install.sh`는 다음 순서로 root에서 실행한다. 어느 단계든 다시 해도 된다.

1. `sh install.sh prepare`: 그룹·사용자·디렉터리를 만들고, 본체 측 사용자를 그룹에 넣는다. uid와 gid는 macOS의 시스템 데몬도 200〜400 번호를 많이 사용하므로, 다른 이름으로 사용 중인 번호라면 중단된다. `sysadminctl`로 만든 사용자는 로그인 화면에 나타나고 비밀번호를 가지므로, macOS가 `staff` 그룹의 일원으로 취급한다. `staff`는 본체 측 사용자의 홈(`drwxr-x---`)을 읽을 수 있으므로, 격리 사용자를 숨김 사용자로 만들어 비밀번호를 무효화하고, `staff`에 들어 있지 않은 것을 확인한다.
2. `sh install.sh code <bundle> [uv.lock]`: git bundle에서 격리 사용자의 권한으로 코드를 꺼내고, 가상 환경을 만들고, 임베딩 모델을 가져온다. `uv.lock`은 git으로 관리하지 않으므로, 본체와 같은 버전의 의존성으로 맞추려면 본체의 `uv.lock`를 넘긴다. 인터넷이 필요하므로, 외부 통신 제한을 읽어 들이기 전에 수행한다.
3. 격리 사용자의 권한으로 `animaworks init`를 실행하고, `enclave-config.json`의 내용을 `config.json`에 넣는다. `auth.json`을 password 모드·`trust_localhost: false`로 하고, anima를 만들고, 비밀을 `secrets_dir`에 둔다.
4. `sh install.sh daemons`: 시작 전 처리와 외부 통신 제한을 읽어 들인다.
5. `sh install.sh start`: 격리 인스턴스를 시작한다.
6. 본체 측 `config.json`에 `host-config.json`의 내용을 넣고, 본체를 재시작한다. 본체의 프로세스는 재시작할 때까지 새 그룹에 들어가지 않는다.

외부 통신 제한은 `--name`를 붙이면 인스턴스별 앵커 `com.apple/250.AnimaworksEnclave-<name>`(nftables에서는 표 `aw_enclave_egress_<name>`)에 읽어 들여진다. `--name`를 붙이지 않은 기존 인스턴스는 지금까지의 앵커 그대로 동작한다. 두 번째 인스턴스를 `--name` 없이 적용하면 첫 번째 규칙을 대체해 버린다. `--region`을 생략하면 AWS의 목적지를 열 수 없다.

`--check`은 출력하는 대신, 설치된 LaunchDaemon과 시작 전 처리 스크립트를 사양과 비교한다. 사양 파일에 `label`·`base_dir`·`socket_name`·`boot_prep_script`를 쓰고, `egress_anchor_name`을 비우면, 이 스크립트보다 앞서 수동으로 넣은 인스턴스도 표로 나타낼 수 있다.

```bash
python3 scripts/enclave/render_instance.py --spec existing.json --check
```

### Claude 구독 사용하기

격리 사용자에게는 로그인용 키체인이 없으므로 Claude Code의 로그인은 그대로는 사용할 수 없다. `claude setup-token`로 만든 장기 토큰을 `secrets_dir`에 `0600` 파일로 두고, 인증 정보의 `keys.oauth_token_secret`에 그 파일 이름을 적는다. Mode S와 단발 LLM 호출은 Max 플랜일 때 그 토큰을 `CLAUDE_CODE_OAUTH_TOKEN`로 Claude Code에 전달한다. 단발 호출은 `anthropic`이라는 이름의 인증 정보를 읽으므로 이 이름으로 한다.

```json
{
  "credentials": {
    "anthropic": {
      "type": "claude_code_login",
      "keys": {"oauth_token_secret": "claude-oauth-token"}
    }
  }
}
```

외부 통신 제한에서는 `--allow-hosts api.anthropic.com:443`을 허용한다. `animaworks enclave doctor`은 인증 정보가 이름으로 가리키는 비밀(`oauth_token_secret`·`aws_secret`)이 배치되어 있는지 확인한다.

## 본체 측 연결 설정

본체 측 `config.json`에 연결 대상을 등록한다. `allowed_animas`은 `enclave_ask`를 호출할 수 있는 본체 측 anima의 허용 목록이다. 목록이 비어 있으면 아무도 허용하지 않는다.

`allowed_animas`은 애플리케이션 계층의 제한이다. OS 경계는 소켓의 그룹 권한(0660)과 gateway가 `SO_PEERCRED`(macOS에서는 `LOCAL_PEERCRED`)로 확인하는 연결 시작 uid(`allowed_peer_uids`)로 구성된다. 같은 uid의 프로세스라면 어느 것이든 소켓에 연결할 수 있다. 본체 측에서 소켓 그룹에 포함하는 사용자는 최소한으로 제한한다.

```json
{
  "enclaves": {
    "saas-data": {
      "socket_path": "/run/animaworks-enclave/aw-enclave.sock",
      "allowed_animas": ["host-assistant"],
      "timeout_s": 900
    }
  }
}
```

본체 측 anima의 `permissions.json`에서 외부 도구를 제한하는 경우, `external_tools.allow`에 모듈 이름 `enclave`을 추가한다.

```json
{
  "external_tools": {
    "allow_all": false,
    "allow": ["enclave"],
    "deny": []
  }
}
```

## 점검 및 감사

격리 측에서 다음을 실행한다. `doctor`은 시작 시 가드, 소켓의 종류·mode·그룹, gateway의 `/v1/health`, egress 파이프라인 설정, `fugashi` 및 `ipadic`의 import를 확인한다. 본체 측에서 `enclaves`를 설정한 경우에는 각 소켓의 연결과 health 응답도 확인한다. 문제가 있으면 exit code 1이 되고, `--json`에서는 기계 판독 가능한 결과를 반환한다.

```bash
animaworks enclave doctor
animaworks enclave doctor --json
animaworks enclave status
```

`status`은 당일 성공·차단 건수만 출력하며, 질문이나 답변의 본문은 표시하지 않는다. egress 감사 로그는 `~/.animaworks/enclave/audit/egress/YYYYMMDD.jsonl`에, 검색 결과 전체 내용은 `~/.animaworks/raw/YYYYMMDD/`에 저장된다. 감사 로그와 raw 파일에는 처리 대상인 facts나 원시 데이터가 포함되므로 액세스 권한을 유지하고 격리 환경 밖으로 복사하지 않는다.

## 실제 데이터 소스 연결

격리 측에서 운영 MySQL 호환 DB를 읽기 전용으로 참조할 수 있습니다. 연결은 다루는 데이터를 실제 예시로 작성할 수 없습니다(공개 리포지토리이므로 고객명·업종·실제 호스트명·IP·계정 ID는 작성하지 마세요). 아래는 모두 `example`을 사용한 플레이스홀더입니다.

### 비밀 정보 배치 방법

DB 비밀번호, AWS 액세스 키, Laravel APP_KEY는 `enclave.secrets_dir` 또는 systemd의 `LoadCredential=`를 통해 격리 프로세스에만 전달한다. 비밀 파일은 root 소유로 하고 mode를 `0600`으로 설정한다. 비밀 값을 설정 파일에 평문으로 작성해서는 안 된다. Laravel APP_KEY 파일은 한 줄에 하나의 키를 넣고, 현재 키를 첫 줄에, 이전 키를 그 다음 줄부터 배치한다.

- systemd를 사용하는 경우: `animaworks-enclave@.service`의 `LoadCredential=`에서 `/etc/credstore/animaworks-enclave/<name>/db-password` 등을 불러오고, `$CREDENTIALS_DIRECTORY`에서 읽을 수 있도록 한다.
- 다른 디렉터리를 `enclave.secrets_dir`로 지정한 경우에도 같은 형식으로, 이름을 파일명으로 사용해 값을 배치한다.

```bash
install -m 0600 -o root -g root db-password /etc/credstore/animaworks-enclave/aw-enclave/db-password
install -m 0600 -o root -g root aws-creds  /etc/credstore/animaworks-enclave/aw-enclave/aws-creds
```

### sql_sources 설정 예

`enclave.sql_sources`에 읽기 전용 데이터 소스를 정의합니다. `password_secret`는 비밀의 이름입니다. `tunnel`을 설정하면, SSM Session Manager의 포트 포워딩(배스천 경유)으로 RDS에 접속합니다. `aws_secret`의 내용은 `{"aws_access_key_id": "...", "aws_secret_access_key": "..."}`의 JSON입니다.

```json
{
  "enclave": {
    "enabled": true,
    "secrets_dir": null,
    "sql_sources": {
      "main-db": {
        "driver": "mysql",
        "host": "example.rds.example.amazonaws.com",
        "port": 3306,
        "database": "example_db",
        "user": "enclave_reader",
        "password_secret": "db-password",
        "ssl": true,
        "max_rows": 200,
        "timeout_s": 30,
        "cell_max_chars": 2000,
        "app_key_secret": "laravel-app-keys",
        "decrypt_columns": ["^request$", "^body$", "^title$"],
        "tunnel": {
          "type": "ssm_port_forward",
          "region": "example-region-1",
          "target_tag_name": "example-bastion-tag",
          "aws_secret": "aws-creds",
          "plugin_path": "/usr/local/bin/session-manager-plugin",
          "idle_shutdown_s": 600
        }
      }
    }
  }
}
```

터널(`session-manager-plugin`의 프로세스)은 연결한 프로세스가 종료되어도 남고, 다음 쿼리의 프로세스가 그대로 사용한다. `idle_shutdown_s` 동안 사용되지 않으면, 다음에 사용하는 프로세스나, 연결한 프로세스가 아직 동작 중이면 그 정기 점검이 닫는다. 둘 다 없을 때는 Session Manager의 유휴 타임아웃으로 끊긴다. 터널의 기록은 `<data_dir>/run/ssm-tunnels/<ソース名>.json`(`0600`)에 둔다. `aws_secret`의 키는 플러그인의 환경 변수로 전달한다(명령줄에는 올리지 않는다). 플러그인은 이 키로 `OpenDataChannel`에 SigV4로 서명한다. AWS는 2027-05-28부터, 이 서명과 IAM의 `ssmmessages:OpenDataChannel` 허가를 필수로 한다. 플러그인은 1.2.764.0 이상을 사용하고, IAM 사용자에게는 자신의 세션(`arn:aws:ssm:*:*:session/${aws:username}-*`)에 대한 `ssmmessages:OpenDataChannel`을 허용한다.

`app_key_secret`는 Laravel의 APP_KEY를 1줄 1키로 저장한 비밀 파일명입니다. `base64:` 형식과 UTF-8의 키를 다루며, 첫 줄을 현재 키, 이후 줄을 이전 키로 시도합니다. `decrypt_columns`은 결과 열명(alias 적용 후)에 `re.search`로 대조하는 정규식입니다. 대응하는 열의 문자열 셀은 Laravel AES-256-CBC 형식의 복호를 시도하고, 복호할 수 없는 값은 그대로 반환합니다. SQL의 취득 행은 복호 후・셀 잘림 전에 raw 파일에 저장되고, 도구 결과의 `raw_path`에서 전문을 Read할 수 있습니다. SSL은 기본으로 필수입니다. RDS의 CA를 사용하는 경우에는 `ssl_ca`에 CA의 경로, 호스트명 검증의 무효화가 필요하면 `ssl_verify_identity: false`(기본) 그대로 터널 경유이므로 호스트명이 일치하지 않는 점을 고려해 주세요.

### doctor 보는 방법

`sql_sources`을 설정하면 `animaworks enclave doctor`에 각 소스의 검사가 추가됩니다. 시작 시 가드는 비밀값이 미배치되어도 시작을 막지 않고, doctor에서 `fail`를 표시합니다(비밀값은 나중에 배치할 수 있는 운영 방식).

- `<name>.secrets`: `password_secret`와 `tunnel.aws_secret`의 비밀 파일을 읽을 수 있는지.
- `<name>.plugin`: `session-manager-plugin`이 실행 가능한지.
- `<name>.deps`: `pymysql`와 `boto3`을 import 할 수 있는지.

실제 DB·AWS에는 연결하지 않습니다.

## AWS 읽기 전용 소스

`enclave.aws_sources`에는 CloudWatch Logs, RDS Performance Insights, RDS 로그 파일, S3의 읽기 대상을 등록한다. 인증 정보는 `aws_secret`에서 지정한 비밀 파일에서 읽으며, 설정 파일이나 도구 출력에 AWS 키를 포함하지 않는다. 아래 이름과 값은 모두 설명용 플레이스홀더다.

```json
{
  "enclave": {
    "enabled": true,
    "secrets_dir": null,
    "aws_sources": {
      "observability": {
        "region": "example-region-1",
        "aws_secret": "aws-readonly",
        "log_groups": ["/example/application/*"],
        "pi_resource_id": "db-example-resource",
        "rds_instance_id": "db-example-instance",
        "s3_buckets": ["example-placeholder-bucket"],
        "max_bytes": 200000
      }
    }
  }
}
```

비밀 정보 `aws-readonly`의 파일 내용은 다음 JSON 형식으로 작성한다. 값은 예시용 플레이스홀더이므로 그대로 사용하지 않는다.

```json
{"aws_access_key_id":"<access-key>","aws_secret_access_key":"<secret-key>"}
```

`log_groups`은 완전 일치 또는 끝의 `*`을 사용한 접두사 일치로 허용한다. PI·RDS 도구는 각각 설정된 리소스 ID만 사용하고, S3는 `s3_buckets`에 나열된 버킷에만 액세스한다. 시간은 ISO8601 또는 `-1h` / `-24h` 형식의 상대 지정이다. Logs Insights 쿼리는 최대 60초 동안 폴링하며, 각 도구의 반환 텍스트는 `max_bytes`으로 제한된다. AWS 도구는 자르기 전의 전체 내용·레코드를 `raw_dir`에 저장하며, 결과의 `raw_path`에서 읽을 수 있다. 텍스트가 아니거나 상한을 초과하는 S3 객체는 본문을 도구 응답에 포함하지 않고 기존 `enclave/downloads/<bucket>/<key-sha256>`에도 mode `0600`로 저장한다.

AWS 소스의 `doctor` 검사는 `aws_sources.<name>.secret` 및 `.deps`(`boto3`)을 확인한다. 실제 AWS에 연결하지 않고 비밀 정보의 존재와 SDK를 import할 수 있는지만 검사한다.

## 모의 데이터로 동작 확인

모의 데이터 생성 스크립트는 고정 시드를 사용해 동일한 고객 데이터 100건과 문의 티켓 300건을 다시 생성한다. 이름이나 전화번호가 본문에 포함된 티켓도 있다. 실제 데이터는 사용하지 않고, 출력 대상은 격리된 쪽의 데이터 디렉터리 안으로 한다.

```bash
DATA_DIR="$HOME/.animaworks"
uv run python scripts/enclave/make_mock_dataset.py --out "$DATA_DIR/data"
```

격리된 쪽 config의 `datasets`이 위의 `data/customers.jsonl`와 `data/tickets.jsonl`을 가리키는지 확인하고, entry anima가 `enclave_records_search`와 `enclave_records_get`를 이용할 수 있도록 한다. 이어서 다음을 수행한다.

1. 격리된 쪽에서 `animaworks enclave doctor`을 실행하고 가드와 게이트웨이의 상태를 확인한다.
2. 본체 쪽의 `config.json`에 접속 대상을 등록하고, 본체 쪽 anima에 `enclave`을 허용한다.
3. 본체 쪽에서 `animaworks-tool enclave ask --enclave saas-data --question "問い合わせをカテゴリ別に要約して"`를 실행한다. 즉시 반환되는 `job_id`을 사용해 `animaworks-tool enclave status --enclave saas-data --job-id <job_id>`에서 상태를 확인한다. 완료 결과는 호출자의 inbox에 도착한다. 필요하다면 `animaworks-tool enclave cancel --enclave saas-data --job-id <job_id>`로 취소한다.
4. 격리된 쪽에서 `animaworks enclave status`을 실행하고 성공 건수가 늘어난 것을 확인한다. 웹 UI 홈 화면에는 연결 상태와 집계 건수만 표시된다.
