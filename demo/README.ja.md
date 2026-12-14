# AnimaWorks のデモを試す

[日本語 README](../README_ja.md) · [English guide](README.md)

デモの3人には、あらかじめ3日分の架空の活動記録が入っています。新しく依頼した仕事には実際のモデルを使います。返答内容や所要時間は変わり、契約に応じて利用枠や料金が発生します。

## 準備と初回起動

Git と [uv](https://docs.astral.sh/uv/) が使える環境で、Claude Code（`claude`）か Codex（`codex login`）にログインします。認証は `ANTHROPIC_API_KEY`、Claude Code、Codex の順に検出します。

リポジトリをまだ取得していなければ、次を実行します。

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
```

リポジトリ直下で、ムービーの3人を起動します。

```sh
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[デモを開く](http://127.0.0.1:18501) と、チームの活動履歴が表示されます。ポートが使用中なら、起動コマンドの末尾に `--port 18502` を追加し、ブラウザでも同じポートを指定します。

## Kaito に最初の仕事を頼む

| Kaito · プロダクトマネージャー | Hina · アシスタント | Sora · リードエンジニア |
|:---:|:---:|:---:|
| ![Kaito](presets/ja-anime/assets/kaito/avatar_chibi.png) | ![Hina](presets/ja-anime/assets/hina/avatar_chibi.png) | ![Sora](presets/ja-anime/assets/sora/avatar_chibi.png) |
| 仕事を分け、決めることを整理 | 利用者の視点で確認 | 技術的なリスクを検討 |

Kaito とのチャットに次の依頼を送ります。

> 保存した文章をそのまま再送する機能を検討しています。Hina には利用者が気にする点を、Sora にはテストすべき点を聞いてください。二人の回答を待って、私が決めることを一つに絞ってください。今回は提案だけで、コードの変更や外部への送信はしないでください。

1. **活動履歴**で、依頼後に誰が動いたかを見ます。以前のサンプルと区別するには時刻を確認します。
2. **タスクボード**で担当と状態を確認します。会話だけで回答した場合は「Hina と Sora に個別に委任して、各自の回答を示して」と頼めます。
3. **チャット**で「送信前に本文を確認できるようにしたい」と伝え、二人の意見がどう反映されたかを聞いてみます。

## 別のチームや画風を選ぶ

| `--preset` | 言語・画風 | メンバー |
|---|---|---|
| `ja-anime` | 日本語・アニメ | Kaito / Hina / Sora |
| `ja-business` | 日本語・実写風 | Kaito / Hina / Sora |
| `en-anime` | 英語・アニメ | Alex / Nova / Kai |
| `en-business`（既定） | 英語・実写風 | Alex / Nova / Kai |

ターミナルで Ctrl+C を押して終了します。実写風の3人を試すには、別の保存先で起動します。

```sh
uv run --no-sync animaworks demo --preset ja-business --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-business
```

画像と設定は初回起動時にコピーされます。再起動時は同じ保存先の履歴と画像を使います。以前のチームを残して新しい画像を試すには、未使用のディレクトリを指定してください。保存先を省くと `~/.animaworks-demo` です。**`--reset` は指定先の初期化済みデータをディレクトリごと削除します。**

## 次に試すこと

[自分のチームを作る](../README_ja.md) · [仕事の委任](../docs/ja/architecture/tasks.md) · [定期実行](../docs/ja/architecture/lifecycle.md) · [権限](../docs/ja/security.md)

[最初のチームを作る](../docs/ja/guides/first-team.md) · [仕事の引き継ぎと再検証](../docs/ja/guides/handoffs.md) · [定期業務を設計する](../docs/ja/guides/routine-work.md)
