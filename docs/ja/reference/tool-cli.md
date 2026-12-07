<!-- 自動生成ファイル・編集禁止。再生成: uv run python scripts/gen_reference.py tool-cli -->
<!-- generator: gen_reference/1  kind: tool-cli  source-sha256: acf7d0f81149df734e732d5a94206072ebca5f48282ef8d4e6bef3c2c4149f34 -->

# ツール CLI リファレンス: `animaworks-tool`

`animaworks-tool` は core の外部ツールスキーマから生成しています。common / personal tool は runtime 依存のため対象外です。

## `submit` によるバックグラウンド実行

`animaworks-tool submit <tool_name> [args...]` は長時間実行するツールを pending task として登録し、完了結果を inbox に届けます。実行には `ANIMAWORKS_ANIMA_DIR` が必要です。

## `discord_channel_post`

Post a message to a Discord text channel. The message appears with your Anima identity (name + avatar). Returns the message ID for future reference.

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `channel_id` | string | はい | Discord channel ID |
| `text` | string | はい | Message text (Markdown supported, max 2000 chars) |

## `discord_unreplied`

Find Discord messages that mention your name but have not been replied to. Useful during heartbeat to check for pending requests.

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `channel_id` | string | いいえ | Discord channel ID to search (optional — searches all cached channels if omitted) |
| `limit` | integer | いいえ | Maximum number of results (default: 10) |

## `enclave_ask`

隔離された enclave に質問を送り、job_id をすぐ受け取る。状態を確認でき、完了結果は inbox に届く

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `case_id` | string | いいえ | 省略可なケース識別子（省略時は anima 名と日付から生成） |
| `enclave` | string | はい | 接続する enclave の設定名 |
| `model` | string | いいえ | 省略可なモデル指定（enclave 側の model_profiles の名前。例: luna-max / opus-high。省略時は enclave の既定） |
| `question` | string | はい | 隔離インスタンスに送る質問 |
| `wait_s` | integer | いいえ | 結果確認のために待つ最大秒数（既定値: 0。0 の場合はすぐ戻る） |

## `enclave_cancel`

実行中または待機中の enclave ジョブをキャンセルする

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `enclave` | string | はい | 接続する enclave の設定名 |
| `job_id` | string | はい | enclave ask が返したジョブID |

## `enclave_status`

enclave ジョブの状態・経過時間・途中経過・完了時の事実を確認する

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `enclave` | string | はい | 接続する enclave の設定名 |
| `job_id` | string | はい | enclave ask が返したジョブID |

## `google_sheets_append_values`

Append rows after the last data in a spreadsheet range/table (append_values). 上書きに注意。既存データ確認にはread_valuesを先に使う。

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `range` | string | はい | A1 range, optionally with sheet name (e.g. 'Sheet1!A1:C10') |
| `spreadsheet_id` | string | はい | Spreadsheet ID or full docs.google.com URL |
| `value_input_option` | string | いいえ | How input is interpreted: USER_ENTERED (default) or RAW |
| `values` | array | はい | 2D array of cell values (list of rows) |

## `google_sheets_read`

Read cell values from a spreadsheet range (read_values).

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `range` | string | いいえ | A1 range, optionally with sheet name (e.g. 'Sheet1!A1:C10') Default: A1:Z1000 |
| `spreadsheet_id` | string | はい | Spreadsheet ID or full docs.google.com URL |

## `google_sheets_tabs`

List sheet tabs and basic metadata of a spreadsheet (list_tabs).

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `spreadsheet_id` | string | はい | Spreadsheet ID or full docs.google.com URL |

## `google_sheets_write_values`

Overwrite cell values in a spreadsheet range (write_values). 上書きに注意。既存データ確認にはread_valuesを先に使う。

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `range` | string | はい | A1 range, optionally with sheet name (e.g. 'Sheet1!A1:C10') |
| `spreadsheet_id` | string | はい | Spreadsheet ID or full docs.google.com URL |
| `value_input_option` | string | いいえ | How input is interpreted: USER_ENTERED (default) or RAW |
| `values` | array | はい | 2D array of cell values (list of rows) |

## `meeting_board`

出席中の会議（会議ブリッジ）で、画面共有のボードに Markdown を映す。ボード全体が置き換わる。空の text で共有を終える

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `file` | string | いいえ | Markdown のファイル（相対パスは自分のフォルダから） |
| `text` | string | いいえ | ファイルの代わりに渡す Markdown（空で共有を終える） |

## `meeting_chat`

出席中の会議（会議ブリッジ）のチャットに書く

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | はい | 書く文 |

## `meeting_leave`

出席中の会議（会議ブリッジ）から、声が終わってから退出する

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| — | — | — | — |

## `slack_channel_post`

Post a message to an actual Slack channel via Bot Token API. Returns the message ts for future updates via slack_channel_update. Use this for external Slack channels (not internal Board).

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `channel_id` | string | はい | Slack channel ID (e.g. C0AJ4J5KK46) |
| `text` | string | はい | Message text (Markdown will be converted to Slack mrkdwn) |
| `thread_ts` | string | いいえ | Optional parent message ts to reply in-thread |

## `slack_channel_update`

Update an existing Slack message by ts. The message is silently replaced (no notification). Use this for live dashboards like task-board.

| 引数 | 型 | 必須 | 説明 |
|---|---|---|---|
| `channel_id` | string | はい | Slack channel ID |
| `text` | string | はい | New message text |
| `ts` | string | はい | Message timestamp to update (from slack_channel_post result) |
