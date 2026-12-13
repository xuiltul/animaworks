#!/bin/bash
# $1 = expression dir containing src.png
D="$1"
[ -f "$D/mouth_open.png" ] && [ -f "$D/eyes_closed.png" ] && [ -f "$D/mouth_half.png" ] && exit 0
P="\$imagegen を使い、組み込みの image_gen ツールで画像の「編集」を3回行ってください。CLI（scripts/image_gen.py）は使わないでください。
まず $D/src.png を view_image で読み込み、それを編集元にしてください（アニメ調のキャラクターのバストアップ）。

作る3枚（それぞれ src.png を編集元にする。src.png とまったく同じ構図・髪・服・色・画風・背景・表情で、指定の1か所だけを変える）:
1. $D/eyes_closed.png — 両目を自然に閉じる（まばたき）。口は元のまま。
2. $D/mouth_half.png — 口を少しだけ開ける（小声で話している途中）。目は元のまま。
3. $D/mouth_open.png — 口をはっきり開ける（「あ」と話している）。目は元のまま。

# 厳守
- 目・口以外（輪郭、髪、服、背景、体の位置、縦横比）は一切変えない
- PIL などで合成しない。image_gen の編集だけで作る
- 生成後、各画像を上のパスにコピーし、最後に3つのパスを出力する
- 作業は12分以内に終える"
cd "$D" && timeout 960 codex exec --skip-git-repo-check -s workspace-write --add-dir "$D" "$P" < /dev/null > "$D/codex.log" 2>&1
echo "$D exit=$? files=$(ls "$D"/eyes_closed.png "$D"/mouth_half.png "$D"/mouth_open.png 2>/dev/null | wc -l)"
