> 確認したコミット: d6bad2fc4

# 最初のチームを作る

「保存した文章をそのまま再送できるか」を題材に、利用者の視点と技術的なリスクを別々に調べる。ゴールは、二人の意見を受け取ったリーダーが、あなたに一つの判断を求めるところまで。実際の送信は行わない。

## 1. 試す場所を選ぶ

**まず動きを見たい場合**は[デモ](../../../demo/README.ja.md)（[英語](../../../demo/README.md)）の `ja-anime` を起動し、手順3へ進む。3人とサンプル履歴が入っている。

**自分の環境で作る場合**は、リポジトリ直下で `uv sync --all-extras` を実行してから `uv run --no-sync animaworks start` で通常のサーバーを起動する。初回は表示された設定画面でモデルと認証を設定する。以降は同じデータディレクトリを使う。

## 2. 3人を登録する

次は同梱のキャラクターシートから新しいメンバーを作る例である。デモの画像や履歴はコピーされない。作成前に一覧で名前の空きを確かめる。既存の同名メンバーがいる場合は作成を止め、別の名前を `--name` で指定し、`--supervisor` と以降の例も合わせる。

```sh
uv run --no-sync animaworks anima list --local
```

```sh
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/kaito.md --role manager
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/hina.md --role general --supervisor kaito
uv run --no-sync animaworks anima create --from-md demo/presets/ja-anime/characters/sora.md --role engineer --supervisor kaito
uv run --no-sync animaworks anima info hina
uv run --no-sync animaworks anima info sora
uv run --no-sync animaworks anima permissions sora
```

二人とも `Supervisor` が `kaito`、`Enabled` が `True` であること、`Model` が使えるモデルであることを確認する。役割ごとの既定モデルは異なることがある。起動前に設定した場合はサーバーを起動し、初回の準備が終わるまで待つ。

## 3. 最初の依頼を送る

Kaito のチャットに次の依頼を送る。

> 保存した文章をそのまま再送する機能を検討しています。Hina には送信前に確認したい情報を、Sora には二重送信を防ぐためのテスト案を、各一件ずつ委任してください。二人の回答を区別し、私が決めることを一つ返してください。提案のみ。コード変更と外部送信は禁止です。

活動履歴で依頼後の時刻と発言者を照合する。たとえば Hina が「宛先と本文を表示」、Sora が「連打しても一度だけ送信」を提案し、Kaito が「確認画面を必須にするか」と聞けば、次の判断に進める。Kaito が単独で答えたときは、二人への委任状況を聞く。

## 4. 継続する仕事の境界を決める

毎回守る方針は各人の `AGENTS.md` に書く。たとえば「仕様の提案までを担当し、送信は人間の承認を待つ」。実際に使える操作は `permissions.json` と[全体の権限](../security.md)で確認する。文章での指示だけに頼らず、不要な外部連携は有効にしない。

[次へ進む。仕事を引き継ぎ、結果を確かめる](handoffs.md) · [ガイド一覧](../README.md)
