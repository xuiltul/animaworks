ハートビートです。起きた理由: {wake_reason}

## 前回からの変化（{since}）
{digest}

## 目標（HEARTBEAT.md）
{objectives}

## 自発案件（open の上位5件）
{initiatives}

## 残り
今日、人へ自分から送る連絡（call_human）: {human_quota}

{steps}

待ちは pending のまま `waiting_for` に記録する。実行入力のある task・time・job は自動再開。返事は ref に送信結果の thread:メッセージID、PR は pr に owner/repo#番号、ref に待つ条件を記録し、更新内容を確かめて進める。完了は done、不要なら cancelled。
権限内で進め、詰まったら担当者に send_message(intent="question") で相談する。人にしかできない判断・承認や緊急の報告に call_human を使う
