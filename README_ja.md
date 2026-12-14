# AnimaWorks

[English](README.md) · [日本語](README_ja.md) · [简体中文](README_zh.md) · [한국어](README_ko.md)

**AIチームに仕事を任せる。担当が替わっても、仕事は続く。**

AnimaWorks は、役割と記憶を持つ AI メンバーが一緒に働くためのオープンソースの実行基盤です。一人ひとりを **Anima** と呼びます。チャットで頼んだ仕事を分担し、結果を確かめ合い、判断が必要なときにあなたへ相談します。

[![Kaito が再送機能の検討を分担。Hina が本文の確認を提案し、Sora が二重送信のテストを引き受け、Kaito がプレビューを付けるか尋ねる](docs/images/team-ja.webp)](demo/README.ja.md)

*3人のデモチームの会話を描いたアニメーションです。実際の応答はモデルによって変わります。*

**[3人のデモを試す](demo/README.ja.md)** · [ガイド](https://xuiltul.github.io/animaworks/ja/)

## 3人のデモを試す

Git と [uv](https://docs.astral.sh/uv/) を用意し、Claude Code か Codex にログインします。環境変数 `ANTHROPIC_API_KEY` が設定済みなら、そちらが優先されます。モデルの利用には料金や利用枠が適用されます。

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[http://127.0.0.1:18501](http://127.0.0.1:18501) → **Kaito**

> 保存した文章をそのまま再送する機能を検討しています。Hina には利用者が気にする点を、Sora にはテストすべき点を聞いてください。二人の回答を待って、私が決めることを一つに絞ってください。今回は提案だけで、コードの変更や外部への送信はしないでください。

返事が来たら「再送前に本人が本文を確認できるようにしたい」と伝えてみましょう。最初の案から何が変わるでしょうか。デモには3日分の架空の履歴があり、再起動すると同じデータを使います。[実写風の3人や英語のチームに切り替える](demo/README.ja.md)

## コードレビューを通った変更を、実機検証で止めた日

人間と8人の Anima が働くチームの運用例です。利用者からの問い合わせを受け、サポート担当が製品責任者に相談しました。開発責任者が調べると、既存の操作では文章が作り直され、元の文章を保ったまま再送できないと分かりました。

実装担当が変更を作り、レビュー担当がコードを読んで仮承認しました。ところが、検証担当が**同じ版を実際に動かすと問題が見つかり、差し戻しました**。検証中に見つかった別の問題については、開発責任者が製品責任者に別件として扱うか相談しました。

修正版が合格した後にもコードが変わりました。実装担当が再検証を依頼し、翌朝、検証担当が最新版での合格を報告。開発責任者が次に進めると判断し、その日のうちに変更が取り込まれました。

**夜間の監視**　処理待ちの仕事がたまったと監視担当が報告。開発責任者は開始時刻を早める案を検討しましたが、2晩とも期限前に処理が終わったため、前倒しを見送りました。

**競合調査**　調査担当の提案で、製品や料金のページを直接確認する方法を試しました。責任者と決めたのは、週次の比較表に新情報が2週続けて載らなければ、元の方法に戻すことでした。

[8人の分担と、判断が変わった理由を読む](docs/ja/case-studies/team.md)

## 自分のチームを作る

デモを終了し、同じリポジトリで通常のサーバーを起動します。初回はブラウザでセットアップを進めます。上のデモとは別のデータ領域を使います。

```sh
uv run --no-sync animaworks start
```

[http://localhost:18500](http://localhost:18500) · [ガイド](docs/ja/README.md)

[最初のチームを作る](docs/ja/guides/first-team.md) · [仕事の引き継ぎと再検証](docs/ja/guides/handoffs.md) · [定期業務を設計する](docs/ja/guides/routine-work.md)

## [Organization-as-Code](docs/ja/vision.md)

- [役割を定義する](docs/ja/architecture/anima-files.md) 担当と判断の基準をメンバーごとのファイルに書きます。
- [仕事を渡す](docs/ja/architecture/tasks.md) 担当者、完了条件、結果を返す相手を決めます。
- [記憶を検索する](docs/ja/memory/retrieval.md) 前回の結論と根拠を原文で確かめます。
- [権限を決める](docs/ja/security.md) 許可する操作と人間の承認を求める場面を整理します。

[Heartbeat と Cron](docs/ja/architecture/lifecycle.md) で定期的な仕事を設定できます。[Slack](docs/ja/integrations/slack.md) での連絡や [Zoom 会議への参加](deploy/meeting/README.md) には別途設定が必要です。[全体構成](docs/ja/architecture/index.md) · [実行モデル](docs/ja/architecture/execution.md)

[CLI](docs/ja/reference/cli.md) · [API](docs/ja/reference/api.md) · [Changelog](CHANGELOG.md) · [開発に参加する](CONTRIBUTING.md) · [Apache 2.0 ライセンス](LICENSE)
