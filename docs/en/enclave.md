<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/enclave.md -->
<!-- i18n: source-sha256=b35f7e9a19033be63a62e573f02dbffdf43a79783bbb78de0d439d2a1d379856 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Building and Operating an Enclave

An enclave is a mechanism that isolates Anima, which handles personal information from SaaS, from the main execution environment. Data references are limited to JSONL files on the isolated side, and communication with the main body is limited to Unix domain sockets. Responses returned to the outside are inspected by the egress pipeline, and you can review the aggregated results and audit records.

## Overview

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

On the isolated side, `enclave_records_search` and `enclave_records_get` read only configured datasets, save retrieved records and the full text of various tools to `raw_dir`, and return `raw_path`. Search results are stored in `records`, and single-record retrieval results in `record`. The default save location is `ANIMAWORKS_DATA_DIR/raw/YYYYMMDD`, with directory mode `0700` and file mode `0600`. Dataset paths are restricted to `ANIMAWORKS_DATA_DIR`. The host receives no JSONL contents, and the Web UI displays only the connection status and the number of successful and blocked operations for the current day.

## OS Users and Groups

The following is an example for Linux. User, group, and systemd operations are performed with administrator privileges.

```bash
groupadd --system animaworks-enclave
useradd --system --create-home --home-dir /home/aw-enclave \
  --gid animaworks-enclave --shell /usr/sbin/nologin aw-enclave
```

Add the OS user that the main-side service uses to connect to the socket to the group. Replace `<host-user>` with the actual user name of the main-side service.

```bash
HOST_USER=host-service-user  # 本体側サービスの実ユーザー名に置き換える
usermod --append --groups animaworks-enclave "$HOST_USER"
id -u "$HOST_USER"
```

Specify the displayed UID in `allowed_peer_uids` on the isolated side. After adding the group, restart the main-side service to reflect the new supplementary group. The data directory and anima directory on the isolated side must be owned by the execution user and have permissions that prevent other users from reading them. If there is a violation of the startup guard, `doctor` will display the reason.

## Configuration on the isolated side

Set `enclave` in `~/.animaworks/config.json` of the isolated user. `datasets.<name>.path` is a relative path from the data directory and specifies the `.jsonl` file. Items not in `searchable_fields` are not searched.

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

In `allowed_llm_credentials`, list only the credential names that each anima on the isolated side actually uses. Since the initial value of `external_tasks.enabled` is `true`, set it to `false` on the isolated side. For a newly created anima, `file_roots` in `permissions.json` is `["/"]`, so rewrite it to the necessary scope such as the anima's own directory (if left as is, the startup guard will refuse to start). In isolated mode, do not start the Slack, Discord, Zoom, or GitHub Webhook gateways. `human_notification` (the destination of call_human) can be enabled. The subject and body sent to external destinations pass through the same egress stage as the gateway's answers and are recorded in the audit log, and those stopped by the stage do not go out (they reach the isolated side's Web UI with the original text). To communicate with the destination, allow that destination in pf's outbound restrictions. Other startup guards must also be satisfied, so do not enable event export or external message integration, and restrict file access to the necessary scope in each anima's `permissions.json`. When restricting the entry anima's external tools, allow `enclave_records`.

To run asks from different threads in parallel up to the gateway's `max_concurrency`, set `chat_max_concurrency` (1–10) in the entry anima's `status.json` and make it greater than or equal to the gateway's `max_concurrency`. For SQL source SSM tunnels, one tunnel per source is shared by all processes (concurrent queries are multiplexed within a single tunnel). When using a fixed port (`tunnel.local_port`), when re-establishing the tunnel, reserve one free port from the consecutive ports starting at `local_port`. Since the tunnel may be re-established before the previous tunnel releases the port, set `tunnel.local_port_count` to 2 or more. Pass that range to the egress firewall's `--loopback-ports` as in `33061-33070`.

Choose the masker's `profile` from `default` and `personal_dates`. `default` masks all dates as `[MASK-DATE]`. `personal_dates` masks only dates with headings such as birth date, dates followed by "born", dates in Japanese era format, and dates before 2015, while leaving dates such as incident occurrence timestamps. For use in returning bug investigation results, use `personal_dates`.

For authentication, use `auth.json`'s password mode and configure it not to trust localhost. Do not store plaintext passwords; set the Argon2id hash generated by the application in `password_hash`.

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

The values of `password_hash` are placeholders indicating the format and should not be used as is. If you created an authentication user via the Web UI user settings, retain the generated hash.

## Starting with systemd

`templates/_shared/systemd/animaworks-enclave@.service` is a template that uses `%i` as the execution user name. Replace the virtual environment path and port in `ExecStart` according to the deployment location, and place it in the systemd unit directory with administrator privileges.

```bash
install -m 0644 templates/_shared/systemd/animaworks-enclave@.service \
  /etc/systemd/system/animaworks-enclave@.service
systemctl daemon-reload
systemctl enable --now animaworks-enclave@aw-enclave.service
```

The template sets `User=%i`, a dedicated `RuntimeDirectory`, `UMask=0077`, `NoNewPrivileges=yes`, `PrivateTmp=yes`, and `ProtectSystem=strict`. The write destination is limited to `/home/%i/.animaworks`, and `ProtectHome=tmpfs` and `BindPaths=/home/%i` expose only that user's home directory. The example HTTP port should be a value that does not conflict with the main side. Since the gateway communicates via a Unix socket, the HTTP bind address is limited to loopback.

## Startup on macOS

On macOS, use launchd instead of systemd. Create an OS user and group for isolation, and add the main side's user to the group (the following is an example; use a free uid below 500).

```bash
dseditgroup -o create -i 299 animaworks-enclave
sysadminctl -addUser _awenclave -UID 299 -GID 299 -shell /usr/bin/false -home /Users/_awenclave
dseditgroup -o edit -a "$HOST_USER" -t user animaworks-enclave
```

Place the socket in a location that survives restarts, and set the directory's `0750` to the isolated user and group (e.g., `/usr/local/var/animaworks-enclave`). The macOS gateway verifies the connecting user's uid with `LOCAL_PEERCRED`. The specification method for `allowed_peer_uids` is the same as on Linux.

macOS updates can delete the socket directory. In a layout where the isolated user cannot write to the parent directory, the isolated instance cannot recreate the directory and will keep failing to start. Loading `com.animaworks.enclave-rundir.plist` causes root to recreate the directory at startup.

`templates/_shared/launchd/com.animaworks.enclave.plist` is the isolated instance's LaunchDaemon (`UserName`, `Umask=0077`, `ProcessType=Interactive`), `com.animaworks.enclave-egress.plist` is the root LaunchDaemon that applies outbound communication restrictions at startup and hourly, and `com.animaworks.enclave-rundir.plist` is the root LaunchDaemon that recreates the socket directory at startup. Replace the username, path, and port and place them in `/Library/LaunchDaemons/`, then load with `launchctl bootstrap system <plist>`. If you do not write `ProcessType`, launchd throttles CPU and I/O. When the host is busy, server startup takes several minutes, and the anima process cannot meet the deadline (15 seconds) to create the socket, causing all requests to the isolated instance to fail with `Anima not found`. When adding or changing `ProcessType`, do `bootout` rather than `kickstart`, then `bootstrap` again (`kickstart` does not reload the plist). Place secrets in `enclave.secrets_dir` as a `0600` file owned by the isolated user, and set the directory to `0700`.

Outbound communication restrictions are done with `scripts/enclave/egress_firewall.py --backend pf`. The rules are loaded into the pf anchor `com.apple/250.AnimaworksEnclave` and evaluated from the standard `/etc/pf.conf`, so do not rewrite `pf.conf`. On macOS, pf may skip `lo0` from evaluation, and as is, the isolated side can reach loopback services such as the main side's API. `--apply` removes the skip of `lo0` on each application. pf's `user` specification only applies to TCP and UDP. pf may fail to look up the socket owner on the first SYN of a new connection or on UDP (measured on macOS, about once in several thousand under load), and such packets match no `user` rule and pass by default. Therefore, pf's rules stop owner-unknown SYNs originating from this host's addresses. This affects all users of the host (SYNs pass on retransmission; do not apply to forwarded traffic). Do not stop owner-unknown UDP because Tailscale's STUN and NAT-PMP are always present, and the isolated side's UDP can leak at the same rate. Copy the script to a root-owned location that neither the main side nor the isolated side user can modify.

Since launchd has no dependencies between units, specify in the isolated side config's `enclave.egress_probe` the destinations that should be blocked (the list in `HOST:PORT`). The startup guard attempts a TCP connection to each destination and refuses to start if connected. In addition to external destinations, including loopback destinations such as the main side's API allows detecting when the loopback restriction is lifted. Even if started before the restrictions are loaded, it will not work without the restrictions. The same configuration can be used on Linux.

## Placing multiple isolated instances on one machine

Place one isolated instance per trust boundary. When adding isolated instances that handle different data or different conversation partners to the same macOS, separate the OS user, group, data directory, socket directory, port, LaunchDaemon, and pf anchor per instance. This is because anima instances running under the same OS user can read each other's files from a shell.

`scripts/enclave/render_instance.py` writes all of these out from a single JSON specification file. An example specification is in `templates/_shared/enclave/instance.example.json`. The required items are `name`, `user`, `uid`, `group`, `gid`, `host_user`, and `port`, and the label, paths, and log location are determined from `name`.

```bash
python3 scripts/enclave/render_instance.py --spec example.json --out build/example
```

The following files are created in the output destination.

| File | Contents |
|---|---|
| `com.animaworks.enclave.<name>.plist` | LaunchDaemon for the isolated instance |
| `com.animaworks.enclave.<name>-egress.plist` | Root LaunchDaemon that applies outbound communication restrictions at startup and every hour (with `--name <name>`) |
| `com.animaworks.enclave.<name>-boot-prep.plist`, `boot-prep.sh` | Root LaunchDaemon and script that recreate the socket directory at startup and delete `server.pid` left over from the previous startup |
| `install.sh` | Installation procedure to run as root, stage by stage |
| `enclave-config.json` | Configuration for `enclave` placed in the isolated-side `config.json` |
| `host-config.json` | Configuration for `enclaves` placed in the main-side `config.json` |

`install.sh` is run as root in the following order. Any stage may be redone.

1. `sh install.sh prepare`: Create the group, user, and directories, and add the main-side user to the group. Because macOS system daemons also frequently use numbers from 200 to 400 for uid and gid, it stops if the number is already used under another name. The user created by `sysadminctl` appears on the login screen and has a password, so macOS treats it as a member of the `staff` group. Since `staff` can read the main-side user's home (`drwxr-x---`), make the isolated user a hidden user, disable the password, and verify that it is not in `staff`.
2. `sh install.sh code <bundle> [uv.lock]`: Extract the code from the git bundle under the isolated user's permissions, create a virtual environment, and fetch the embedding model. Since `uv.lock` is not managed by git, pass the main instance's `uv.lock` to use the same version of dependencies as the main instance. This requires internet access, so do it before loading the outbound communication restrictions.
3. Run `animaworks init` under the isolated user's permissions and put the contents of `enclave-config.json` into `config.json`. Set `auth.json` to password mode and `trust_localhost: false`, create the anima, and place the secret in `secrets_dir`.
4. `sh install.sh daemons`: Load the pre-startup processing and the outbound communication restrictions.
5. `sh install.sh start`: Start the isolated instance.
6. Put the contents of `host-config.json` into the main-side `config.json` and restart the main instance. The main instance's processes do not join the new group until it is restarted.

When `--name` is added, the outbound communication restrictions are loaded into the per-instance anchor `com.apple/250.AnimaworksEnclave-<name>` (table `aw_enclave_egress_<name>` in nftables). Existing instances without `--name` continue to run with the previous anchor. Applying a second instance without `--name` replaces the first instance's rules. Omitting `--region` prevents opening the AWS destination.

Instead of writing files out, `--check` compares the installed LaunchDaemons and pre-startup scripts with the specification. By writing `label`, `base_dir`, `socket_name`, and `boot_prep_script` in the specification file and leaving `egress_anchor_name` empty, instances installed manually before this script can also be represented.

```bash
python3 scripts/enclave/render_instance.py --spec existing.json --check
```

### Using a Claude subscription

Because the isolated user has no login keychain, Claude Code's login cannot be used as is. Place the long-term token created with `claude setup-token` in `secrets_dir` using the file in `0600`, and write that file name in the credential's `keys.oauth_token_secret`. Mode S and single-shot LLM calls, when on the Max plan, pass that token to Claude Code as `CLAUDE_CODE_OAUTH_TOKEN`. Single-shot calls read the credential named `anthropic`, so use this name.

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

In the outbound communication restrictions, allow `--allow-hosts api.anthropic.com:443`. `animaworks enclave doctor` checks whether the secret referenced by name in the credential (`oauth_token_secret`, `aws_secret`) is present.

## Host-Side Connection Configuration

Register the connection destination in the host-side `config.json`. `allowed_animas` is the allow-list of host-side anima instances allowed to call `enclave_ask`. An empty list allows no one.

`allowed_animas` is an application-layer restriction. The OS boundary is enforced by the socket’s group permissions (0660) and the connecting uid, which the gateway checks using `SO_PEERCRED` (`LOCAL_PEERCRED` on macOS) (`allowed_peer_uids`). Any process running under the same uid can connect to the socket. Keep the number of host-side users added to the socket’s group to a minimum.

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

If external tools are restricted in the host-side anima’s `permissions.json`, add the module name `enclave` to `external_tools.allow`.

```json
{
  "external_tools": {
    "allow_all": false,
    "allow": ["enclave"],
    "deny": []
  }
}
```

## Inspection and Audit

Run the following on the isolated side. `doctor` checks the startup guards, socket types, modes, and groups, gateway `/v1/health`, egress pipeline configuration, and imports of `fugashi` and `ipadic`. If `enclaves` is configured on the main side, it also checks each socket's connection and health response. On problems, it exits with code 1; with `--json`, it returns machine-readable results.

```bash
animaworks enclave doctor
animaworks enclave doctor --json
animaworks enclave status
```

`status` outputs only the number of successful and blocked operations for the current day and does not display the contents of questions or answers. The egress audit log is saved to `~/.animaworks/enclave/audit/egress/YYYYMMDD.jsonl`, and the full text of retrieved results to `~/.animaworks/raw/YYYYMMDD/`. Because the audit log and raw files contain the facts and raw data being processed, maintain access permissions and do not copy them outside the isolated environment.

## Connecting to Real Data Sources

From the isolated side, you can reference a production MySQL-compatible DB in read-only mode. The connection cannot be written with real examples of the data handled (since this is a public repository, do not write customer names, industries, real host names, IPs, or account IDs). Everything below is a placeholder using `example`.

### Where to Store Secrets

Pass the DB password, AWS access key, and Laravel APP_KEY only to the isolated process through `enclave.secrets_dir` or systemd's `LoadCredential=`. Secret files should be root-owned and have mode `0600`. Do not write secret values in plaintext in configuration files. Put one key per line in the Laravel APP_KEY file, with the current key first and old keys on subsequent lines.

- When using systemd: use `LoadCredential=` in `animaworks-enclave@.service` to load `/etc/credstore/animaworks-enclave/<name>/db-password` and other secrets, making them readable from `$CREDENTIALS_DIRECTORY`.
- If you specify a different directory for `enclave.secrets_dir`, use the same format and place each value in a file named after the secret.

```bash
install -m 0600 -o root -g root db-password /etc/credstore/animaworks-enclave/aw-enclave/db-password
install -m 0600 -o root -g root aws-creds  /etc/credstore/animaworks-enclave/aw-enclave/aws-creds
```

### sql_sources configuration example

Define a read-only data source in `enclave.sql_sources`. `password_secret` is the secret name. Setting `tunnel` connects to RDS via SSM Session Manager port forwarding (through a bastion). The contents of `aws_secret` are the JSON of `{"aws_access_key_id": "...", "aws_secret_access_key": "..."}`.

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

The tunnel (the process of `session-manager-plugin`) remains even after the process that established it ends, and the next query's process uses it as is. If unused for `idle_shutdown_s`, the next process to use it, or if the establishing process is still running, its watchdog closes it. When neither exists, it is closed by Session Manager's idle timeout. The tunnel record is placed in `<data_dir>/run/ssm-tunnels/<ソース名>.json` (`0600`). The key of `aws_secret` is passed via the plugin's environment variable (not on the command line). The plugin signs `OpenDataChannel` with SigV4 using this key. From 2027-05-28, AWS requires this signature and the IAM `ssmmessages:OpenDataChannel` permission. Use plugin version 1.2.764.0 or later, and grant the IAM user `ssmmessages:OpenDataChannel` to its own session (`arn:aws:ssm:*:*:session/${aws:username}-*`).

`app_key_secret` is the secret file name storing Laravel's APP_KEY, one key per line. It handles `base64:` format and UTF-8 keys, trying the first line as the current key and subsequent lines as old keys. `decrypt_columns` is a regular expression matched with `re.search` against result column names (after alias application). String cells in matching columns are attempted to be decrypted in Laravel AES-256-CBC format, and values that cannot be decrypted are returned as is. Rows fetched by SQL are saved to the raw file after decryption and before cell truncation, and the full text can be Read from the tool result's `raw_path`. SSL is required by default. When using RDS's CA, set the CA path in `ssl_ca`; if hostname verification needs to be disabled, keep `ssl_verify_identity: false` (default) and consider that the hostname will not match because it goes through the tunnel.

### Reading the doctor

Setting `sql_sources` adds an inspection of each source to `animaworks enclave doctor`. The startup guard does not stop startup even if secrets are not yet placed; the doctor displays `fail` (for operations where secrets can be placed later).

- `<name>.secrets`: Whether the secret files of `password_secret` and `tunnel.aws_secret` can be read.
- `<name>.plugin`: Whether `session-manager-plugin` is executable.
- `<name>.deps`: Whether `pymysql` and `boto3` can be imported.

It does not connect to the actual DB or AWS.

## AWS Read-Only Sources

Register CloudWatch Logs, RDS Performance Insights, RDS log files, and S3 read targets in `enclave.aws_sources`. Credentials are loaded from the secret file specified in `aws_secret`; AWS keys are not included in configuration files or tool output. All names and values below are explanatory placeholders.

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

Set the contents of the secret `aws-readonly` file to the following JSON format. The values are illustrative placeholders; do not use them as-is.

```json
{"aws_access_key_id":"<access-key>","aws_secret_access_key":"<secret-key>"}
```

`log_groups` permits exact matches or prefix matches using a trailing `*`. The PI and RDS tools each use only their configured resource IDs, and S3 accesses only the buckets listed in `s3_buckets`. Times can be specified in ISO8601 or relative `-1h` / `-24h` format. Logs Insights queries are polled for up to 60 seconds, and the text returned by each tool is limited by `max_bytes`. AWS tools save the full text and records before truncation to `raw_dir`, which can be read from `raw_path` in the result. For non-text S3 objects or objects exceeding the limit, the contents are not included in the tool response; they are also saved to the existing `enclave/downloads/<bucket>/<key-sha256>` with mode `0600`.

The AWS source `doctor` check verifies `aws_sources.<name>.secret` and `.deps` (`boto3`). It does not connect to AWS; it only checks that the secret exists and that the SDK can be imported.

## Verifying Operation with Mock Data

The mock data generation script uses a fixed seed to regenerate the same 100 customer records and 300 inquiry tickets. Some tickets include names and phone numbers in their text. Do not use real data, and place the output in the isolated side’s data directory.

```bash
DATA_DIR="$HOME/.animaworks"
uv run python scripts/enclave/make_mock_dataset.py --out "$DATA_DIR/data"
```

Confirm that `datasets` in the isolated side’s config points to the `data/customers.jsonl` and `data/tickets.jsonl` above, and allow the entry anima to use `enclave_records_search` and `enclave_records_get`. Then do the following:

1. On the isolated side, run `animaworks enclave doctor` and check the status of the guard and gateway.
2. Register the destination in `config.json` on the main side, and allow the main-side anima to use `enclave`.
3. Run `animaworks-tool enclave ask --enclave saas-data --question "問い合わせをカテゴリ別に要約して"` from the main side. Use the `job_id` returned immediately to check the status with `animaworks-tool enclave status --enclave saas-data --job-id <job_id>`. The completion result will arrive in the caller’s inbox. If needed, cancel it with `animaworks-tool enclave cancel --enclave saas-data --job-id <job_id>`.
4. On the isolated side, run `animaworks enclave status` and confirm that the number of successes has increased. The Web UI home screen displays only the connection status and aggregate counts.
