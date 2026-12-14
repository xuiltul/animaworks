# AnimaWorks のドキュメントサイト

日本語の正本は [docs/ja](../docs/ja/README.md)。英語と韓国語の翻訳は既存の翻訳パイプラインで管理する。公開用の原稿は [catalog.mjs](catalog.mjs) に列挙した記事だけを使う。三つの言語で同じ相対パスを用意する。

## 手元で確認する

Node.js 22 と npm を使う。次のコマンドはリポジトリ直下で実行する。macOS で標準の場所に Chrome がある場合、Chromium のインストールは省略できる。

```sh
cd website
npm ci
npx playwright install chromium
npm run build
npm run preview -- --host 127.0.0.1
```

表示された URL の末尾に `/ja/`、`/en/`、`/ko/` を付ける。静的ファイルは `website/dist/` に生成する。GitHub Pages 向けには `DOCS_PAGES=1 npm run build` を使う。配信パスは `/animaworks/` で、出力先は `website/pages-dist/` になる。公開するのはこのディレクトリの中身だけである。ビルドや CI は公開操作を行わない。

- `npm run dev` は原稿とテーマをステージングして起動する。原稿やテーマを編集したら再起動する。生成された `content/` は毎回作り直す。
- `npm run build` は Markdown のローカルリンク、Mermaid の描画、VitePress のビルド、ページと内部リンク、編集先、3言語の検索と操作、モバイル表示を検査する。外部 URL の応答は検査しない。
- ヒーローと会話はデモの3人を使う。検証の経過は匿名化した運用事例に基づく。ページの操作で実際の依頼や送信は発生しない。

## 原稿を更新する

1. 実装と照合し、担当章を一つ決める。新規記事は目次と公開リストに追加する。図のラベルは翻訳時にコードとして保護されるため、英語で簡潔に書く。
2. 実例は発端、担当、判断の根拠、確認できた結果を分けて書く。人名、案件番号、原文、社内 URL、個人情報を持ち込まない。公開リストに載せる記事の本文と画像は人が確認する。
3. 自動生成するリファレンスは生成元を直し、`python scripts/gen_reference.py all --write` で更新する。翻訳担当が `python scripts/translate.py docs` で差分を反映する。生成済みの翻訳を直接編集しない。
4. Python の開発環境で次を実行し、サイトも再ビルドする。

```sh
python scripts/gen_reference.py all --check
python scripts/translate.py all --check
python scripts/build_docs.py --check
python scripts/build_docs.py
```

## 毎週の見直し

[Documentation ワークフロー](../.github/workflows/docs.yml) は月曜朝8時（日本時間）と手動実行時に、直近7日の変更を実装領域別に集計する。手元では `python scripts/build_docs.py --diff` で同じ表を表示できる。変更数のある領域から順に担当章と照合する。表は変更の規模を示す目安で、振る舞いが変わったかどうかは差分を読む。新しい領域は同スクリプトの `TOPICS` に追加する。CI の出力はジョブの要約に留める。
