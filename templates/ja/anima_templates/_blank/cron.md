# Cron: {name}

<!-- 書式（schedule の cron 式・type・オプション）は common_skills/cron-management/SKILL.md -->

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
（記憶の統合 = 脳科学でいう睡眠中の記憶固定化）

<!--
## バックアップ実行
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh

## Slack通知
schedule: 0 9 * * 1-5
type: command
tool: slack_send
args:
  channel: "#general"
  message: "おはようございます！"
-->
