# AnimaWorks v2

Rust製の実行基盤。macOSで開発・検証している。現行サーバーを止めずに試せる既定モードでは、既存データの読み取りと手動の依頼を受け付ける。既存のWeb UIを配信し、業務用ワーカーと読み取りAPIをPython版と共有できる。

## 起動と操作

このディレクトリで実行する。STATEには所有者だけがアクセスできる、DATAの外の専用ディレクトリを指定する。会話や生成ファイルを保存するので、機密情報を含む場合は組織の保管規則に従う。下の例は機密情報を含まない動作確認用。

```sh
cargo build --locked
B=target/debug/animaworks-v2
D=$(mktemp -d /tmp/aw-v2.XXXXXXXX)
"$B" "$HOME/.animaworks" "$D" 18502 &
pid=$!
while ! test -S "$D/api.sock"; do kill -0 "$pid" || break; sleep 0.1; done
"$B" client "$D" health
"$B" client "$D" animas
"$B" client "$D" scheduler
"$B" client "$D" tasks
# NAME を一覧にある有効な担当名に置き換える
printf '%s' 'この作業フォルダにhello.txtを作り、helloと書いてください' | "$B" client "$D" chat NAME probe request-1
"$B" client "$D" events
"$B" client "$D" event request-1
"$B" client "$D" history NAME probe
# running と queued がどちらも0になってから停止
kill -TERM "$pid"
wait "$pid"
```

TCPはループバック限定。未認証で公開する状態情報は `GET /api/system/health` のみ。CLIは所有者限定の `STATE/api.sock` を使う。ヘルスチェックの成功はモデル接続や業務の完了を保証しない。

- `client STATE chat|dm|task|heartbeat|cron NAME [THREAD [REQUEST_ID]]` は標準入力を読む。chat は最長約190秒待ち、ほかは受理後にIDを返す。dmは指定した担当へのローカル依頼。外部配信機能は持たない。
- 同じID・同じ内容の再送は保存済みのイベントを返す。同じIDで条件を変えるとHTTP 409。同じ担当でも別スレッドは並列に動作する。同じ担当の同一スレッドは順番に処理する。chat以外でスレッドを省略すると依頼ごとに分かれる。並列数は全体で既定12、`AW_V2_PARALLEL` で1〜128。
- `STATE/work/担当/スレッド` が作業ディレクトリ。`events.sqlite3` に依頼・応答を保存する。別のDATAにSTATEを使い回せない。強制停止した実行中の仕事は次回起動時に uncertain とし、同一スレッドを止める。外部作用の有無を確認せずに再実行しない。旧台帳の未完了attemptも自動解放しない。
- Codex CLI は workspace-write、個別セッション。Claude CLI はテキストのみで実機未検証。openai/ モデルは status.json の credential に対応する config.json のループバック base_url を使う。バックグラウンドは background_model と background_credential を優先。明示指定には `AW_V2_OPENAI_BASE` とオプションの `AW_V2_OPENAI_KEY` を使える。キーは資格情報管理ツールから実行時に注入する。OpenAI互換モデルのツールは作業フォルダ直下でのテキストファイル新規作成と読み取りに限定。
- `IDENTITY.md` と任意の `SOUL.md` を渡す。旧履歴は state/conversation.json、state/conversations、transcripts から直近20件まで表示する。旧履歴をchatのモデルにも渡すには `AW_V2_CONTEXT=legacy` を明示する。設定の再読込は再起動時。会話の完全移行や旧形式への書き戻しは行わない。

## 自動実行と移行上の注意

自動処理は既定で無効。まず新規のテスト用DATAで検証する。本番でv1と同時に有効にしない。v1のserver.pidとv2の排他ロックを検査するが、v1側はv2のロックを参照しない。外部スケジューラーやLaunchAgentによるv1の再起動にも注意する。

- `AW_V2_AUTO` に対象名をカンマ区切りで渡すとLLM cronとHeartbeatが動く。現地時間の5フィールドcron、活動時間、間隔、旧heartbeat_nextと前回起動時刻に対応。停止中の取りこぼしは再実行しない。
- command は別途 `STATE/commands.allow` に確認済みの定義のSHA-256を1行ずつ登録したものだけ実行する。値は scheduler で確認できる。定義が変わると許可が外れる。シェルはサーバーのOSユーザーで動く。スクリプト本体や依存コマンドも確認する。stdoutのskip_pattern、stderr、終了コード、trigger_heartbeatを見て後続処理を登録し、同一定義・同じ出力の再通知を6時間抑止する。
- さらに `AW_V2_LEGACY_WRITES=1` を設定した場合に限り、対象の内部messageを処理してprocessedに移し、既存SQLiteのreadyなllmタスクを引き受ける。実データの変更を伴う。依存先は同一担当の直接IDに対応。モデルが最後に TASK_DONE を返さなければ保留に戻す。これはモデルの自己申告で、成果物を自動検収するものではない。試行結果と必要な通知を旧台帳に記録する。受信箱への自動返信や外部通知は行わない。
- 単独起動では、組織の共有ツール、既存作業ツリー、外部チャネルの受信、音声、モデル切替、全種のタスク待機・再開には未対応。作業ディレクトリの分離はOSユーザー分離を保証しない。未信頼入力を含む本番の全面移行には権限と配信の検証が必要。

## 既存画面と権限

`animaworks-v2 client STATE web` で所有者のブラウザーを開く。リンクは発行から60秒以内に1回だけ使用可能。セッションは1時間で失効し、ログアウトまたはサーバー再起動で無効になる。既存のパスワードやブラウザーのCookieは移行しない。外部公開や複数ユーザー運用のための入口には使わない。

- 静的ファイルはビルド時のリポジトリにある server/static を使う。単独モードではRustが会話・履歴と実行状態を処理し、完了時にSSEで本文を送る。権限設定がある担当はCodexの直接シェルとアプリ連携を無効にする。独立した作業フォルダでファイルを作成できる。
- `AW_V2_COMPAT=1` は同じDATAで稼働中のPython版が127.0.0.1の18500番にある場合のみ使用する。所有者としての管理権限を持つ。Rustは認証後に許可した経路とHTTPメソッドだけを中継する。ブラウザーの認証ヘッダーやCookieを転送せず、リダイレクトを追わない。管理操作は既存データを変更する。認証情報の保管庫や内部用APIは対象外。
- 互換モードのWebチャット、添付、会話履歴、実行状態、音声、モデル変更、権限編集とプロセス管理には既存ワーカーを使う。SSE、バイナリ音声と割り込みイベントを中継する。音声認識・合成は既存プロバイダーの設定に依存する。ファイルは既存の添付先に保存される。単独モードの過去の会話は引き続きCLIのhistoryで確認できる。CLIのchatは独立した作業フォルダを使い続ける。
- 互換モードの所有者用Unixソケット `POST /api/policy/NAME` は `kind`（command、read、write、external）、`value`、外部操作の場合は `action` を受け取る。`permissions.py` が既存のコマンド、ファイル、外部ツールの判定を実行する。動的な返信許可や管理者特権を判定依頼から指定できない。登録済みの定刻コマンドも起動前に同じ判定を通す。判定不能時は実行しない。リポジトリ直下の .venv とコードを維持する。
- `client STATE public-probe SERVICE` は discord、google_calendar、google_tasks の公開メタデータと保護された一覧への匿名GETを確認する。公開データの識別子が一致し、保護された一覧が401のときだけ成功。認証済みの操作やユーザー別の権限は検査しない。
- `client STATE probe NAME SERVICE` は担当の許可を確認したうえで所有者のCLIから固定の参照操作だけを試す。担当への本人権限の委譲は行わない。対象は github、slack、gmail、chatwork、discord、google_calendar、google_tasks。本文やキーは応答に含めない。Chatworkの所有者用参照は AW_V2_CHATWORK_REF に1Passwordの参照先を指定し、実行時だけopsa runを使う。

## Python版と共同で動かす本番cron

このモードでは `AW_V2_AUTO` と `AW_V2_LEGACY_WRITES` を設定しない。Python版のAPSchedulerだけが定刻通知を出す。Rustがcron.mdと時刻を読み直し、SQLiteの担当・業務名・実行分の一意制約で重複を防ぐ。コマンドはRustが一度だけ既存環境で起動する。LLMと後続処理は現行のPythonワーカーを使用し、権限・通知・モデル設定を引き継ぐ。中断時の結果が不確かな仕事は手動確認とし、再投入しない。

- `bridge plan DATA` は登録内容、ダイジェスト、次回時刻、直近のRust実行記録をJSONで返す。`bridge audit DATA` は過去35日分の旧形式の活動記録も照合する。過去の活動記録はRust稼働の証拠には数えない。
- 実行ファイルは ~/.local/libexec/animaworks-v2。DATA/run/cron-v2/approved に確認済み定義のダイジェストを1行ずつ保存。enabled/担当名 ファイルのある担当だけが参加する。定義が変われば再確認が必要。承認漏れは実行せず、エラーからの自動再試行も行わない。変更後の定義や新規ジョブを登録するときは runner の cron_registration と plan の両方を確認する。
- `AW_V2_REPORT` に出力先を指定すると毎分HTMLを更新する。実行中・成功・失敗・未記録を区別する。監視開始は担当のenabledファイルの更新時刻。業務の実行記録は DATA/run/cron-v2/dispatch.sqlite3。スクリプトの終了とLLMの完了は、成果物の検収や外部受領の保証ではない。
- 切り戻し時は実行中の処理が落ち着いてから担当のenabledファイルを退避する。次の定刻からPython版が直接実行する。単独実行のスケジューラーと重複させない。常駐UIを停止しても定刻用バイナリは残す。

現在の監視期間のRust台帳を担当ごとの活動記録と突き合わせるには `../.venv/bin/python tests/reconcile.py "$HOME/.animaworks"` を実行する。担当・業務名・開始から終了までの時間帯で照合し、コマンドの後にLLMが続くケースを区別する。記録がローテーションで失われた場合も要確認になる。

## 検証

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --locked
../.venv/bin/python tests/compat.py
# macOSでKyokoとキャッシュ済みの音声認識モデルを使う任意の試験
TEST_LOCAL_AUDIO=1 ../.venv/bin/python tests/compat.py
# 互換モードで稼働中のインスタンスに対する読み取り専用の照合
../.venv/bin/python tests/parity.py "$HOME/.animaworks" "$HOME/.animaworks-v2"
../.venv/bin/python tests/dispatch.py "$HOME/.animaworks"
uv run --no-project --with playwright python tests/ui.py
bash tests/live.sh
bash tests/legacy.sh
```

最後の2本は認証済みCodex CLI、sqlite3、jq、curlを使用してモデルを実際に呼ぶ。利用枠を消費する。仮の担当と新規データを使い、生成ファイルの内容まで検査する。legacy.sh は現行Python版のスキーマ定義から空の台帳を作る。試験用ディレクトリは冒頭に表示する。
