> 確認したコミット: d6bad2fc4

# Enclave の構築と運用

Enclave は、SaaS の個人情報などを扱う Anima を本体の実行環境から分離する仕組みである。データ参照は隔離側の JSONL ファイルに限定し、本体との通信は Unix ドメインソケットに限定する。外部へ返す回答は egress パイプラインで検査され、結果の集計と監査記録を確認できる。

## 概要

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

隔離側の `enclave_records_search` と `enclave_records_get` は設定済みデータセットだけを読み、取得レコードと各種ツールの全文を `raw_dir` に保存して `raw_path` を返す。検索結果は `records`、単件取得結果は `record` に格納される。保存先は既定で `ANIMAWORKS_DATA_DIR/raw/YYYYMMDD`、ディレクトリ mode `0700`・ファイル mode `0600` である。データセットのパスは `ANIMAWORKS_DATA_DIR` 内に制限される。ホスト側には JSONL の本文を返さず、Web UI には接続状態と当日の成功・遮断件数だけを表示する。

## OS ユーザーとグループ

以下は Linux での例である。ユーザー・グループおよび systemd の操作は管理者権限で行う。

```bash
groupadd --system animaworks-enclave
useradd --system --create-home --home-dir /home/aw-enclave \
  --gid animaworks-enclave --shell /usr/sbin/nologin aw-enclave
```

本体側サービスがソケットへ接続する OS ユーザーをグループに追加する。`<host-user>` は本体側サービスの実ユーザー名に置き換える。

```bash
HOST_USER=host-service-user  # 本体側サービスの実ユーザー名に置き換える
usermod --append --groups animaworks-enclave "$HOST_USER"
id -u "$HOST_USER"
```

表示された UID を隔離側の `allowed_peer_uids` に指定する。グループ追加後は、本体側サービスを再起動して新しい補助グループを反映する。隔離側のデータディレクトリと anima ディレクトリは、実行ユーザーが所有し、他ユーザーから読めない権限にする。起動時ガードに違反があれば `doctor` が理由を表示する。

## 隔離側の設定

隔離ユーザーの `~/.animaworks/config.json` に `enclave` を設定する。`datasets.<name>.path` は data directory からの相対パスであり、`.jsonl` ファイルを指定する。`searchable_fields` にない項目は検索対象にならない。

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

`allowed_llm_credentials` には、隔離側の各 anima が実際に使う認証情報名だけを列挙する。`external_tasks.enabled` は初期値が `true` なので、隔離側では `false` にする。新しく作った anima の `permissions.json` は `file_roots` が `["/"]` になっているため、anima 自身のディレクトリなど必要な範囲に書き換える（そのままだと起動時ガードが起動を拒否する）。隔離モードでは Slack・Discord・Zoom・GitHub Webhook のゲートウェイを起動しない。`human_notification`（call_human の送り先）は有効にできる。外部の送り先へ出る件名と本文は、ゲートウェイの答えと同じ egress のステージを通って監査記録に残り、ステージが止めたものは外へ出ない（隔離側の Web UI には元の文面で届く）。送り先へ通信するには、pf の外向き制限でその宛先を許可しておく。ほかの起動時ガードも満たす必要があるため、イベントエクスポートや外部メッセージ連携を有効にせず、各 anima の `permissions.json` でファイルアクセスを必要な範囲に制限する。entry anima の外部ツールを制限する場合は `enclave_records` を許可する。

異なる thread の ask を gateway の `max_concurrency` まで並列実行するには、entry anima の `status.json` に `chat_max_concurrency`（1〜10）を設定し、gateway の `max_concurrency` 以上にする。SQL ソースの SSM トンネルは、ソースごとに1本をすべてのプロセスで共有する（同時に走るクエリは1本のトンネルの中で多重化される）。固定ポート（`tunnel.local_port`）で使う場合、トンネルを張り直すときは `local_port` から始まる連続ポートのうち空いているものを1つ予約する。前のトンネルがポートを手放す前に張り直すことがあるので、`tunnel.local_port_count` は 2 以上にする。egress firewall の `--loopback-ports` にはその範囲を `33061-33070` のように渡す。

masker の `profile` は `default` と `personal_dates` から選ぶ。`default` は日付をすべて `[MASK-DATE]` にする。`personal_dates` は、生年月日などの見出しが付いた日付・「生まれ」が続く日付・和暦の日付・2015年より前の日付だけを伏字にし、障害の発生日時のような日付は残す。不具合の調査結果を返す用途では `personal_dates` を使う。

認証には `auth.json` の password モードを使い、localhost を信頼しない設定にする。パスワードの平文は保存せず、`password_hash` にはアプリが生成した Argon2id ハッシュを設定する。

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

`password_hash` の値は形式を示すプレースホルダーであり、そのまま使用しない。認証ユーザーを Web UI のユーザー設定で作成した場合は、生成されたハッシュを保持する。

## systemd での起動

`templates/_shared/systemd/animaworks-enclave@.service` は `%i` を実行ユーザー名として使うテンプレートである。`ExecStart` の仮想環境パスとポートを配置先に合わせて置き換え、管理者権限で systemd の unit ディレクトリへ配置する。

```bash
install -m 0644 templates/_shared/systemd/animaworks-enclave@.service \
  /etc/systemd/system/animaworks-enclave@.service
systemctl daemon-reload
systemctl enable --now animaworks-enclave@aw-enclave.service
```

テンプレートは `User=%i`、専用の `RuntimeDirectory`、`UMask=0077`、`NoNewPrivileges=yes`、`PrivateTmp=yes`、`ProtectSystem=strict` を設定する。書き込み先は `/home/%i/.animaworks` のみにし、`ProtectHome=tmpfs` と `BindPaths=/home/%i` で当該ユーザーの home だけを公開する。例の HTTP ポートは本体側と競合しない値にする。gateway は Unix ソケットで通信するため、HTTP の bind address は loopback に限定する。

## macOS での起動

macOS では systemd の代わりに launchd を使う。隔離用の OS ユーザーとグループを作り、本体側のユーザーをグループに追加する（以下は例。uid は 500 未満の空き番号を使う）。

```bash
dseditgroup -o create -i 299 animaworks-enclave
sysadminctl -addUser _awenclave -UID 299 -GID 299 -shell /usr/bin/false -home /Users/_awenclave
dseditgroup -o edit -a "$HOST_USER" -t user animaworks-enclave
```

ソケットは再起動で消えない場所に置き、ディレクトリを隔離ユーザーとグループの `0750` にする（例: `/usr/local/var/animaworks-enclave`）。macOS の gateway は接続元 uid を `LOCAL_PEERCRED` で確かめる。`allowed_peer_uids` の指定方法は Linux と同じである。

macOS の更新でソケットのディレクトリが消えることがある。親ディレクトリに隔離ユーザーが書き込めない配置では、隔離インスタンスはディレクトリを作り直せず、起動に失敗し続ける。`com.animaworks.enclave-rundir.plist` を読み込んでおくと、起動時に root がディレクトリを作り直す。

`templates/_shared/launchd/com.animaworks.enclave.plist` は隔離インスタンスの LaunchDaemon（`UserName`・`Umask=0077`・`ProcessType=Interactive`）、`com.animaworks.enclave-egress.plist` は外向き通信の制限を起動時と毎時に適用する root の LaunchDaemon、`com.animaworks.enclave-rundir.plist` はソケットのディレクトリを起動時に作り直す root の LaunchDaemon である。ユーザー名・パス・ポートを置き換えて `/Library/LaunchDaemons/` に置き、`launchctl bootstrap system <plist>` で読み込む。`ProcessType` を書かないと launchd が CPU と I/O を絞る。ホストが混んでいると、サーバーの起動に数分かかり、anima のプロセスがソケットを作る期限（15 秒）に間に合わず、隔離インスタンスへの依頼がすべて `Anima not found` で失敗する。`ProcessType` を足したり変えたりしたときは、`kickstart` ではなく `bootout` してから `bootstrap` し直す（`kickstart` は plist を読み直さない）。秘密は `enclave.secrets_dir` に隔離ユーザー所有の `0600` ファイルで置き、ディレクトリを `0700` にする。

外向き通信の制限は `scripts/enclave/egress_firewall.py --backend pf` で行う。規則は pf のアンカー `com.apple/250.AnimaworksEnclave` に読み込まれ、標準の `/etc/pf.conf` から評価されるため `pf.conf` は書き換えない。macOS では pf が `lo0` を評価対象外（skip）にしていることがあり、そのままでは隔離側から本体の API など loopback 上のサービスに届く。`--apply` は適用のたびに `lo0` の skip を外す。pf の `user` 指定は TCP と UDP にだけ効く。pf は新しい接続の最初の SYN や UDP でソケットの持ち主を引けないことがあり（macOS の実測で負荷時に数千回に 1 回）、そのパケットはどの `user` 規則にも当たらず既定で通る。そのため pf の規則は、このホストのアドレスから出る持ち主不明の SYN を止める。これはホストの全ユーザーに効く（SYN は再送で通る。転送の通信には当てない）。持ち主不明の UDP には Tailscale の STUN や NAT-PMP が常にあるので止めず、隔離側の UDP は同じ割合で漏れうる。スクリプトは本体側と隔離側のどちらのユーザーも書き換えられない root 所有の場所へコピーして使う。

launchd には unit 間の依存がないため、隔離側 config の `enclave.egress_probe` に遮断されるべき宛先（`HOST:PORT` のリスト）を指定する。起動時ガードは各宛先へ TCP 接続を試し、つながった場合は起動を拒否する。外部の宛先に加えて、本体側の API など loopback 上の宛先も入れておくと、loopback の制限が外れていることも検出できる。制限が読み込まれる前に起動しても、制限なしでは動かない。Linux でも同じ設定を使える。

## 1台に複数の隔離インスタンスを置く

信頼の境界ごとに隔離インスタンスを1つ置く。扱うデータや話し相手が違う隔離インスタンスを同じ macOS に足すときは、OS ユーザー・グループ・データディレクトリ・ソケットのディレクトリ・ポート・LaunchDaemon・pf のアンカーをインスタンスごとに分ける。同じ OS ユーザーで動く anima どうしは、互いのファイルをシェルから読めるためである。

`scripts/enclave/render_instance.py` は、JSON の仕様ファイル1つからこれらをまとめて書き出す。仕様の例は `templates/_shared/enclave/instance.example.json` にある。必須の項目は `name`・`user`・`uid`・`group`・`gid`・`host_user`・`port` で、ラベル・パス・ログの場所は `name` から決まる。

```bash
python3 scripts/enclave/render_instance.py --spec example.json --out build/example
```

出力先には次のファイルができる。

| ファイル | 内容 |
|---|---|
| `com.animaworks.enclave.<name>.plist` | 隔離インスタンスの LaunchDaemon |
| `com.animaworks.enclave.<name>-egress.plist` | 外向き通信の制限を起動時と毎時に適用する root の LaunchDaemon（`--name <name>` 付き） |
| `com.animaworks.enclave.<name>-boot-prep.plist`・`boot-prep.sh` | 起動時にソケットのディレクトリを作り直し、前回の起動から残った `server.pid` を消す root の LaunchDaemon とスクリプト |
| `install.sh` | root で段階ごとに実行するインストール手順 |
| `enclave-config.json` | 隔離側 `config.json` に入れる `enclave` の設定 |
| `host-config.json` | 本体側 `config.json` に入れる `enclaves` の設定 |

`install.sh` は次の順に root で実行する。どの段階も、やり直してよい。

1. `sh install.sh prepare`：グループ・ユーザー・ディレクトリを作り、本体側のユーザーをグループに入れる。uid と gid は、macOS のシステムデーモンも 200〜400 の番号を多く使うため、別の名前で使われている番号なら止まる。`sysadminctl` で作ったユーザーは、ログイン画面に出てパスワードを持つため、macOS が `staff` グループの一員として扱う。`staff` は本体側ユーザーのホーム（`drwxr-x---`）を読めるので、隔離ユーザーを隠しユーザーにしてパスワードを無効にし、`staff` に入っていないことを確かめる。
2. `sh install.sh code <bundle> [uv.lock]`：git bundle から隔離ユーザーの権限でコードを取り出し、仮想環境を作り、埋め込みモデルを取得する。`uv.lock` は git で管理していないので、本体と同じ版の依存にするには本体の `uv.lock` を渡す。インターネットが要るので、外向き通信の制限を読み込む前に行う。
3. 隔離ユーザーの権限で `animaworks init` を実行し、`enclave-config.json` の内容を `config.json` に入れる。`auth.json` を password モード・`trust_localhost: false` にし、anima を作り、秘密を `secrets_dir` に置く。
4. `sh install.sh daemons`：起動前処理と外向き通信の制限を読み込む。
5. `sh install.sh start`：隔離インスタンスを起動する。
6. 本体側の `config.json` に `host-config.json` の内容を入れ、本体を再起動する。本体のプロセスは再起動するまで新しいグループに入らない。

外向き通信の制限は、`--name` を付けるとインスタンスごとのアンカー `com.apple/250.AnimaworksEnclave-<name>`（nftables では表 `aw_enclave_egress_<name>`）に読み込まれる。`--name` を付けない既存のインスタンスは、これまでのアンカーのまま動く。2つ目のインスタンスを `--name` なしで適用すると、1つ目の規則を置き換えてしまう。`--region` を省くと AWS の宛先を開けない。

`--check` は書き出す代わりに、インストール済みの LaunchDaemon と起動前処理のスクリプトを仕様と比べる。仕様ファイルに `label`・`base_dir`・`socket_name`・`boot_prep_script` を書き、`egress_anchor_name` を空にすると、このスクリプトより前に手で入れたインスタンスも表せる。

```bash
python3 scripts/enclave/render_instance.py --spec existing.json --check
```

### Claude のサブスクリプションを使う

隔離ユーザーにはログイン用のキーチェーンがないため、Claude Code のログインはそのままでは使えない。`claude setup-token` で作った長期トークンを `secrets_dir` に `0600` のファイルで置き、認証情報の `keys.oauth_token_secret` にそのファイル名を書く。Mode S と単発の LLM 呼び出しは、Max プランのときにそのトークンを `CLAUDE_CODE_OAUTH_TOKEN` として Claude Code に渡す。単発の呼び出しは `anthropic` という名前の認証情報を読むため、この名前にする。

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

外向き通信の制限では `--allow-hosts api.anthropic.com:443` を許可する。`animaworks enclave doctor` は、認証情報が名前で指す秘密（`oauth_token_secret`・`aws_secret`）が置かれているかを確認する。

## 本体側の接続設定

本体側の `config.json` に接続先を登録する。`allowed_animas` は `enclave_ask` を呼べる本体側 anima の allow-list である。空のリストは誰も許可しない。

`allowed_animas` はアプリ層の制限である。OS の境界はソケットのグループ権限（0660）と、gateway が `SO_PEERCRED`（macOS では `LOCAL_PEERCRED`）で確かめる接続元 uid（`allowed_peer_uids`）で、同じ uid のプロセスはどれもソケットに接続できる。本体側でソケットのグループに入れるユーザーは最小限にする。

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

本体側 anima の `permissions.json` で外部ツールを制限している場合、`external_tools.allow` にモジュール名 `enclave` を追加する。

```json
{
  "external_tools": {
    "allow_all": false,
    "allow": ["enclave"],
    "deny": []
  }
}
```

## 点検と監査

隔離側では以下を実行する。`doctor` は起動時ガード、ソケットの種類・mode・グループ、gateway の `/v1/health`、egress パイプライン設定、`fugashi` と `ipadic` の import を確認する。本体側で `enclaves` を設定している場合は、各ソケットの接続と health 応答も確認する。問題があると exit code 1 になり、`--json` では機械可読な結果を返す。

```bash
animaworks enclave doctor
animaworks enclave doctor --json
animaworks enclave status
```

`status` は当日の成功・遮断件数だけを出力し、質問や回答の本文を表示しない。egress 監査ログは `~/.animaworks/enclave/audit/egress/YYYYMMDD.jsonl`、取得結果の全文は `~/.animaworks/raw/YYYYMMDD/` に保存される。監査ログと raw ファイルには処理対象の facts や生データが含まれるため、アクセス権を維持し、隔離環境外へコピーしない。

## 実データ源の接続

隔離側から本番 MySQL 互換 DB を読み取り専用で参照できます。接続は扱うデータを実在の例で書けません（公開リポジトリのため、顧客名・業種・実在のホスト名・IP・アカウント ID は書かないでください）。以下はすべて `example` を使ったプレースホルダーです。

### 秘密の置き方

DB パスワード、AWS アクセスキー、Laravel APP_KEY は、`enclave.secrets_dir` か systemd の `LoadCredential=` で隔離プロセスにだけ渡します。秘密ファイルは root 所有・`0600` にしてください。秘密の値を設定ファイルに平文で書いてはいけません。Laravel APP_KEY のファイルは 1 行 1 鍵にし、現行鍵を先頭、旧鍵を後続行に置きます。

- systemd を使う場合: `animaworks-enclave@.service` の `LoadCredential=` で `/etc/credstore/animaworks-enclave/<name>/db-password` などを読み込み、`$CREDENTIALS_DIRECTORY` から読めるようにします。
- 別のディレクトリを `enclave.secrets_dir` に指定した場合も同じ形式で、名前をファイル名にした値を配置します。

```bash
install -m 0600 -o root -g root db-password /etc/credstore/animaworks-enclave/aw-enclave/db-password
install -m 0600 -o root -g root aws-creds  /etc/credstore/animaworks-enclave/aw-enclave/aws-creds
```

### sql_sources 設定例

`enclave.sql_sources` に読み取り専用のデータソースを定義します。`password_secret` は秘密の名前です。`tunnel` を設定すると、SSM Session Manager のポート転送（踏み台経由）で RDS へ接続します。`aws_secret` の中身は `{"aws_access_key_id": "...", "aws_secret_access_key": "..."}` の JSON です。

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

トンネル（`session-manager-plugin` のプロセス）は、張ったプロセスが終わっても残り、次のクエリのプロセスがそのまま使う。`idle_shutdown_s` のあいだ使われなければ、次に使うプロセスか、張ったプロセスがまだ動いていればその見回りが閉じる。どちらも無いときは Session Manager のアイドルタイムアウトで切れる。トンネルの記録は `<data_dir>/run/ssm-tunnels/<ソース名>.json`（`0600`）に置く。`aws_secret` の鍵は、プラグインの環境変数で渡す（コマンドラインには載せない）。プラグインはこの鍵で `OpenDataChannel` に SigV4 で署名する。AWS は 2027-05-28 から、この署名と IAM の `ssmmessages:OpenDataChannel` の許可を必須にする。プラグインは 1.2.764.0 以上を使い、IAM ユーザーには自分のセッション（`arn:aws:ssm:*:*:session/${aws:username}-*`）への `ssmmessages:OpenDataChannel` を許可する。

`app_key_secret` は Laravel の APP_KEY を 1 行 1 鍵で保存した秘密ファイル名です。`base64:` 形式と UTF-8 の鍵を扱い、先頭行を現行鍵、後続行を旧鍵として試します。`decrypt_columns` は結果列名（alias 適用後）に `re.search` で照合する正規表現です。対応する列の文字列セルは Laravel AES-256-CBC 形式の復号を試し、復号できない値はそのまま返します。SQL の取得行は復号後・セル切り詰め前に raw ファイルへ保存され、ツール結果の `raw_path` から全文を Read できます。SSL は既定で必須です。RDS の CA を使う場合は `ssl_ca` に CA のパス、ホスト名検証の無効化が必要なら `ssl_verify_identity: false`（既定）のままトンネル越しのためホスト名一致しない点を考慮してください。

### doctor の見方

`sql_sources` を設定すると、`animaworks enclave doctor` に各ソースの検査が追加されます。起動時ガードは秘密が未配置でも起動を止めず、doctor で `fail` を表示します（秘密は後から置ける運用のため）。

- `<name>.secrets`: `password_secret` と `tunnel.aws_secret` の秘密ファイルが読めるか。
- `<name>.plugin`: `session-manager-plugin` が実行可能か。
- `<name>.deps`: `pymysql` と `boto3` が import できるか。

実際の DB・AWS には接続しません。

## AWS の読み取りソース

`enclave.aws_sources` には CloudWatch Logs、RDS Performance Insights、RDS ログファイル、S3 の読み取り対象を登録します。認証情報は `aws_secret` で指定した秘密ファイルから読み込み、設定ファイルやツール出力には AWS キーを含めません。下記の名前と値はすべて説明用のプレースホルダーです。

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

秘密 `aws-readonly` のファイル内容は次の JSON 形式にします。値は例示用のプレースホルダーであり、そのまま使わないでください。

```json
{"aws_access_key_id":"<access-key>","aws_secret_access_key":"<secret-key>"}
```

`log_groups` は完全一致か、末尾の `*` による前方一致で許可します。PI・RDS の各ツールはそれぞれ設定されたリソース ID だけを使い、S3 は `s3_buckets` に列挙したバケットだけにアクセスします。時刻は ISO8601 または `-1h` / `-24h` の相対指定です。Logs Insights クエリは最大 60 秒ポーリングし、各ツールの返却テキストは `max_bytes` で制限されます。AWS ツールは切り詰め前の全文・レコードを `raw_dir` に保存し、結果の `raw_path` から読めます。テキスト以外、または上限を超える S3 オブジェクトは本文をツール応答に含めず、既存の `enclave/downloads/<bucket>/<key-sha256>` にも mode `0600` で保存します。

AWS ソースの `doctor` 検査は `aws_sources.<name>.secret` と `.deps`（`boto3`）を確認します。実 AWS へ接続せず、秘密の存在と SDK の import 可否だけを調べます。

## モックデータでの動作確認

モックデータ生成スクリプトは固定シードを使い、同じ 100 件の顧客データと 300 件の問い合わせチケットを再生成する。氏名や電話番号を本文に含むチケットもある。実データは使用せず、出力先は隔離側の data directory 内にする。

```bash
DATA_DIR="$HOME/.animaworks"
uv run python scripts/enclave/make_mock_dataset.py --out "$DATA_DIR/data"
```

隔離側 config の `datasets` が上記の `data/customers.jsonl` と `data/tickets.jsonl` を指すことを確認し、entry anima が `enclave_records_search` と `enclave_records_get` を利用できるようにする。続いて次を行う。

1. 隔離側で `animaworks enclave doctor` を実行し、ガードと gateway の状態を確認する。
2. 本体側の `config.json` に接続先を登録し、本体側 anima に `enclave` を許可する。
3. 本体側から `animaworks-tool enclave ask --enclave saas-data --question "問い合わせをカテゴリ別に要約して"` を実行する。すぐに返る `job_id` を使って `animaworks-tool enclave status --enclave saas-data --job-id <job_id>` で状態を確認する。完了結果は呼び手の inbox に届く。必要なら `animaworks-tool enclave cancel --enclave saas-data --job-id <job_id>` で取り消す。
4. 隔離側で `animaworks enclave status` を実行し、成功件数が増えたことを確認する。Web UI のホーム画面には接続状態と集計件数だけが表示される。
