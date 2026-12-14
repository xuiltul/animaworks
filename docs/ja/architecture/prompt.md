> 確認したコミット: b304b7dc

# System prompt の構築

`core/prompt/builder.py` が記憶、実行モード、trigger、現在の依頼をもとに system prompt を構築し、`core/prompt/assembler.py` が section を XML boundary tag 付きで組み立てて budget に収める。固定部分を先頭にまとめ、turn ごとに変わる状態情報を後ろに置く。

## section の構成と順序

動作環境、権限、ツール、組織、応答設定を先に置き、実行ごとに変わる状態を最後に置きます。

1. **環境と行動規則** — runtime 情報、workspace、Anima の `IDENTITY.md` / `SOUL.md`、`AGENTS.md`、behavior rules。
2. **Anima 自身の情報** — bootstrap 状態、会社の vision、speciality、permissions。
3. **記憶と能力** — memory guide、trigger / mode に合わせた tool guide、利用可能な外部 tool、active skill context。
4. **組織とコミュニケーション** — 組織関係、内部メッセージ、人間への通知方法。
5. **メタ設定** — chat 時の emotion 指示や、特定 engine 向け応答ルール。
6. **現在の状況** — 現在時刻、`current_state.md`、最近の resolution、priming、該当する人間通知、短期記憶。

グループ3には turn で変わる情報がまとまる。先行するグループを安定した prefix として扱うことで、provider の prompt cache を再利用しやすくする。context window が小さい場合は prompt tier に応じて一部の環境情報や optional section を省く。

## スキルと tool guide

スキルと手順書は必要時に検索します。チャットで明示的に有効にしたスキルは、そのスレッドに適用します。業務実行時は担当、上司、直属の部下と現在の作業を短く示し、詳細な人格や会社理念はチャットに限ります。

tool guide は heartbeat、MCP を使う engine、それ以外の engine に応じて切り替わる。スキル本文や tool の実際の入出力は要求に応じて読み込み、system prompt には利用可能な入口と必要な規則を置く。

## budget と肥大化への対処

assembler は section の優先度をもとに予算を配分し、elastic section は Markdown の段落単位で削る。個別段落を途中で切断せず、hard ceiling を超える場合は優先度の低い rigid section も外す。既定の通常 target は 6,000 token、上限は context window の 35% であり、設定によって変更できる。

統合時には長すぎる `AGENTS.md` に警告を出します。

## template の解決

Markdown template は `templates/{locale}/` 以下に置く。`core/paths.py` の `resolve_template_path` は指定 locale、`en`、`ja`、`_shared` の順に探索する。配布形態に応じた runtime template path は、この探索後の互換 fallback として扱われる。
