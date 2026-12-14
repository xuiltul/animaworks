> 確認したコミット: d6bad2fc4

# 会議に参加する

[Zoom RTMS](zoom.md) は文字起こしを受け取る。Anima が名前と映像を持って参加し、呼びかけに応じる場合は、Zoom クライアントを動かす専用の実行環境が必要になる。

```mermaid
flowchart LR
    Controller[anima-meeting] --> Body[Meeting host]
    Body --> Zoom[Zoom client]
    Zoom <-->|Audio| Bridge[Browser bridge]
    Bridge <--> Server[AnimaWorks voice]
    Server --> Board[Board window]
    Board -->|Share| Zoom
```

## 初回の確認

1. [環境別の手順](../../../deploy/meeting/README.md)に沿って、参加用端末、ブラウザ、仮想カメラ、音声の入出力を準備する。コントローラーで対象の端末と担当を確認する。
2. テスト会議で表示名と映像を確認する。相手の声と Anima の返事を別々に確かめ、音声が循環する場合は共有を始めず配線を見直す。
3. ボード共有は macOS と Ubuntu の参加用環境で試せる。Windows 版は未対応。会議側の共有許可を確認し、公開可能な短い資料で、参加者からの見え方と共有停止、退出を確認する。

## 情報の範囲

参加者に AI の参加と処理内容を伝え、必要な同意を確認する。ボードは投稿ごとに全体が置き換わる。資料を更新するときは、残したい内容を含めた全体を確認する。
