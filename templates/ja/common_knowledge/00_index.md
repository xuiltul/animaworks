# Common Knowledge — 目次・クイックガイド

AnimaWorks の全 Anima が共有するリファレンスドキュメントの目次。
困ったとき・手順が不明なときは、このファイルで該当ドキュメントを特定し、
`read_memory_file(path="common_knowledge/...")` で詳細を参照すること。

> 💡 詳細な技術リファレンス（構成ファイル仕様・モデル設定・認証設定等）は `reference/` に移動しました。
> 目次: `reference/00_index.md`

---

## ⭐ まずここを読む

AnimaWorks を初めて使う場合、または全体像を整理したい場合は、以下の1ファイルを最初に読むこと。
Heartbeat / Cron / チーム設計 / 記憶 / コスト最適化の要点が1枚にまとまっている。

| ファイル | 内容 |
|---------|------|
| **`anatomy/essentials.md`** | **AnimaWorks エッセンシャルガイド** — 全体像・5つの実行パス・Heartbeat vs Cron・チーム設計・タスクの流し方・記憶システム・コスト最適化を1枚で俯瞰 |

読了後、各トピックの詳細は下記の目次から辿る。

---

## 困ったときのクイックガイド

### コミュニケーション

| 困りごと | 参照先 |
|---------|--------|
| メッセージの送り方がわからない | `reference/communication/messaging-guide.md` |
| Board（共有チャネル）の使い方がわからない | `communication/board-guide.md` |
| 社外 AI を Hub につなぐ方法がわからない | `communication/hub-guide.md` |
| 指示の出し方・報告の仕方がわからない | `reference/communication/instruction-patterns.md` / `reference/communication/reporting-guide.md` |
| 仕事を頼むときに書く項目を確認したい | `communication/message-quality-protocol.md` |
| Inbox 起動やメッセージ送信の挙動を確認したい | `communication/sending-limits.md` |
| 人間への通知方法がわからない | `communication/call-human-guide.md` |
| Slack ボットトークンの設定がわからない | `reference/communication/slack-bot-token-guide.md` ※技術リファレンス |

### 組織・階層

| 困りごと | 参照先 |
|---------|--------|
| 組織構造・誰に連絡すべきかわからない | `reference/organization/structure.md` ※技術リファレンス |
| 役割と責任範囲を確認したい | `reference/organization/roles.md` |
| 階層間の通信ルールがわからない | `organization/hierarchy-rules.md` |

### タスク・運用

| 困りごと | 参照先 |
|---------|--------|
| タスク管理の方法がわからない | `reference/operations/task-management.md` |
| タスクボード（人間向けダッシュボード）を使いたい | `operations/task-board-guide.md` |
| ハートビートやcronの設定がわからない | `reference/operations/heartbeat-cron-guide.md` |
| 長時間ツールの実行方法がわからない | `operations/background-tasks.md` |
| ワークスペースの登録・使い方がわからない | `operations/workspace-guide.md` |
| worktree・一時ファイル・キャッシュをどこに置くか | `operations/scratch-and-worktrees.md` |
| 新しいスキルの作り方・メタデータを確認したい | `common_skills/skill-creator/SKILL.md` |
| プロジェクト設定を変更したい | `reference/operations/project-setup.md` ※技術リファレンス |

### ツール・モデル・技術

| 困りごと | 参照先 |
|---------|--------|
| ツールの使い方・呼び出し方がわからない | `reference/operations/tool-usage-overview.md` |
| モデルの選び方・変更方法がわからない | `reference/operations/model-guide.md` ※技術リファレンス |
| Mode S の認証方式を変えたい | `reference/operations/mode-s-auth-guide.md` ※技術リファレンス |
| 音声チャットの設定・使い方がわからない | `reference/operations/voice-chat-guide.md` ※技術リファレンス |

### 自分自身の理解

| 困りごと | 参照先 |
|---------|--------|
| Animaとは何か知りたい | `anatomy/what-is-anima.md` |
| 自分の構成ファイルの役割を知りたい | `reference/anatomy/anima-anatomy.md` ※技術リファレンス |
| 記憶の仕組み・種類を知りたい | `reference/anatomy/memory-system.md` |

### トラブルシューティング

| 困りごと | 参照先 |
|---------|--------|
| ツールやコマンドが使えない / エラーが出る | `reference/troubleshooting/common-issues.md` |
| タスクがブロックされた / 判断に迷う | `reference/troubleshooting/escalation-flowchart.md` |
| Gmail ツールの認証設定がうまくいかない | `reference/troubleshooting/gmail-credential-setup.md` ※技術リファレンス |

### セキュリティ

| 困りごと | 参照先 |
|---------|--------|
| 外部データの信頼性が気になる | `security/prompt-injection-awareness.md` |

### 活用例

| 困りごと | 参照先 |
|---------|--------|
| AnimaWorksで何ができるか知りたい | `reference/usecases/usecase-overview.md` |

**上記に該当しない場合** → `search_memory(query="キーワード", scope="common_knowledge")` で検索する

---

## キーワード索引

| キーワード | 参照先 |
|-----------|--------|
| 基礎, 入門, 全体像, エッセンシャル, 始め方, 概要 | `anatomy/essentials.md` |
| メッセージ, send_message, 送信, 返信, スレッド, inbox | `reference/communication/messaging-guide.md` |
| Board, チャネル, `animaworks-tool board read`, `animaworks-tool board post` | `communication/board-guide.md` |
| DM履歴, `animaworks-tool board dm-history`, 過去の会話 | `communication/board-guide.md` |
| 指示, 委任, タスク依頼, デリゲーション | `reference/communication/instruction-patterns.md` |
| 報告, 日報, サマリー, 完了報告, エスカレーション | `reference/communication/reporting-guide.md` |
| 品質プロトコル, 委譲, 完了条件, 委譲チェック | `communication/message-quality-protocol.md` |
| Inbox wake, メッセージ集約, 重複送信防止, 会話ループ | `communication/sending-limits.md` |
| call_human, 人間通知, 人間に連絡, 通知チャネル | `communication/call-human-guide.md` |
| Slack, ボットトークン, SLACK_BOT_TOKEN, not_in_channel | `reference/communication/slack-bot-token-guide.md` |
| 組織, supervisor, 上司, 部下, 同僚 | `reference/organization/structure.md` |
| 役割, 責任, speciality, 専門 | `reference/organization/roles.md` |
| 階層, 通信経路, org_dashboard, ping_subordinate | `organization/hierarchy-rules.md` |
| delegate_task, タスク委譲, task_tracker | `organization/hierarchy-rules.md`, `reference/operations/task-management.md` |
| タスク, current_state, pending, 進捗, 優先順位 | `reference/operations/task-management.md` |
| タスクキュー, submit_tasks, update_task, TaskExec, animaworks-tool task list | `reference/operations/task-management.md` |
| タスクボード, ダッシュボード, 人間向け | `operations/task-board-guide.md` |
| 設定, config, status.json, SSoT, reload | `reference/operations/project-setup.md` |
| ハートビート, heartbeat, 定期チェック | `reference/operations/heartbeat-cron-guide.md` |
| cron, スケジュール, 定時タスク | `reference/operations/heartbeat-cron-guide.md` |
| ツール, animaworks-tool, MCP, skill | `reference/operations/tool-usage-overview.md` |
| 実行モード, S-mode, C-mode, D-mode, G-mode, A-mode, B-mode | `reference/operations/tool-usage-overview.md` |
| バックグラウンド, submit, 長時間ツール | `operations/background-tasks.md` |
| ワークスペース, workspace, 作業ディレクトリ, working_directory | `operations/workspace-guide.md` |
| scratch, worktree, 一時ファイル, キャッシュ, ANIMAWORKS_SCRATCH_DIR | `operations/scratch-and-worktrees.md` |
| モデル, models.json, credential, set-model, コンテキストウィンドウ | `reference/operations/model-guide.md` |
| background_model, バックグラウンドモデル, コスト最適化 | `reference/operations/model-guide.md` |
| Mode S, 認証, API直接, Bedrock, Vertex AI, Max plan | `reference/operations/mode-s-auth-guide.md` |
| 音声, voice, STT, TTS, VOICEVOX, ElevenLabs | `reference/operations/voice-chat-guide.md` |
| WebSocket, /ws/voice, barge-in, VAD, PTT | `reference/operations/voice-chat-guide.md` |
| Anima, 自分, 構成, 設計, ライフサイクル | `anatomy/what-is-anima.md` |
| IDENTITY.md, SOUL.md, AGENTS.md, 人格, プロフィール, 行動指針, 不変, 可変 | `reference/anatomy/anima-anatomy.md` |
| permissions.json, bootstrap, HEARTBEAT.md, cron.md | `reference/anatomy/anima-anatomy.md` |
| 記憶, memory, episodes, knowledge, procedures | `reference/anatomy/memory-system.md` |
| Priming, RAG, Consolidation, Forgetting, 忘却 | `reference/anatomy/memory-system.md` |
| consolidation, 2-phase, multipass, エラートレース | `reference/anatomy/memory-system.md` |
| search_memory, write_memory_file, 記憶検索 | `reference/anatomy/memory-system.md` |
| skills, スキル検索, common_skills, search_memory scope="skills" | `reference/anatomy/memory-system.md`, `reference/operations/tool-usage-overview.md` |
| activity_log, BM25, RRF, 直近のログ検索 | `reference/anatomy/memory-system.md`, `reference/troubleshooting/common-issues.md` |
| プロンプトインジェクション, trust, untrusted, 境界タグ | `security/prompt-injection-awareness.md` |
| エラー, 問題, 動かない, 権限, ブロックコマンド | `reference/troubleshooting/common-issues.md` |
| フローチャート, 判断, 迷い, 緊急, セキュリティ | `reference/troubleshooting/escalation-flowchart.md` |
| Gmail, token.json, OAuth, pickle | `reference/troubleshooting/gmail-credential-setup.md` |
| ティア, tiered, T1, T2, T3, T4 | `reference/troubleshooting/common-issues.md` |
| ユースケース, 活用例, 何ができる | `reference/usecases/usecase-overview.md` |

---

## 使い方

```
# キーワードで検索
search_memory(query="メッセージ 送信", scope="common_knowledge")

# パスを直接指定
read_memory_file(path="reference/communication/messaging-guide.md")

# 技術リファレンスを参照
read_memory_file(path="reference/anatomy/anima-anatomy.md")

# このファイル自体を参照
read_memory_file(path="common_knowledge/00_index.md")
```
