from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Zoom RTMS integration i18n strings."""

STRINGS: dict[str, dict[str, str]] = {
    "zoom.meeting_ended_body": {
        "ja": "会議が終了しました。会議内容を把握・整理しておいてください。",
        "en": "The meeting has ended. Please review and organize the meeting content.",
    },
    "zoom.unknown_speaker": {
        "ja": "不明",
        "en": "Unknown",
    },
    # meeting bridge (core/voice/meeting.py): an Anima attending a meeting through the bridge page
    "zoom.bridge_default_title": {
        "ja": "会議",
        "en": "Meeting",
    },
    "zoom.bridge_attendee_self": {
        "ja": "{name}（あなた）",
        "en": "{name} (you)",
    },
    "zoom.bridge_attendee": {
        "ja": "{name}（{mic}）",
        "en": "{name} ({mic})",
    },
    "zoom.bridge_mic_unknown": {
        "ja": "マイク不明",
        "en": "mic unknown",
    },
    "zoom.bridge_mic_off": {
        "ja": "マイクオフ",
        "en": "mic off",
    },
    "zoom.bridge_mic_on": {
        "ja": "マイクオン",
        "en": "mic on",
    },
    "zoom.bridge_attendees": {
        "ja": "今の参加者（Zoom の表示名）: {names}",
        "en": "Attendees now (Zoom display names): {names}",
    },
    "zoom.bridge_attendee_separator": {
        "ja": "・",
        "en": ", ",
    },
    "zoom.bridge_omitted": {
        "ja": "…（ここより前は省略。会議の記録チャンクにあります）",
        "en": "… (earlier lines omitted; they are in the meeting transcript chunks)",
    },
    "zoom.bridge_since_start": {
        "ja": "会議の最初から今まで・古い順",
        "en": "from the start of the meeting until now, oldest first",
    },
    "zoom.bridge_since_last_call": {
        "ja": "前回あなたが呼ばれてから今まで・古い順。それより前は前回までに渡しています",
        "en": "since you were last called until now, oldest first; earlier lines were given to you before",
    },
    "zoom.bridge_named_by_mic": {
        "ja": "Zoom でマイクがオンだったのが1人だけの発言には、その人の Zoom の表示名を付けています（推定）。",
        "en": "Lines said while only one person's Zoom microphone was on carry that person's Zoom display name (an estimate). ",
    },
    "zoom.bridge_about_voices": {
        "ja": (
            "それ以外の話者は声で聞き分けた仮の名前（{prefix}A・{prefix}B…）で、取り違えることがあります。"
            "名乗りや呼びかけ・画面から誰か分かれば、その人として考えてください。"
            "「{unlabeled}」はまだ聞き分けていない直近の発言で、次に呼ばれたときに話者を付けて改めて載せます。"
        ),
        "en": (
            "Other speakers have provisional names told apart by voice ({prefix}A, {prefix}B…), which can be mixed up. "
            "If you can tell who someone is from how they introduce themselves, how others address them, "
            "or the screen, treat them as that person. "
            '"{unlabeled}" marks recent lines not told apart yet; they are listed again with a speaker '
            "the next time you are called."
        ),
    },
    "zoom.bridge_about_mic_only": {
        "ja": "それ以外は区別できません（「{label}」）。",
        "en": 'Other lines cannot be told apart ("{label}").',
    },
    "zoom.bridge_about_none": {
        "ja": "話者は区別できません（「{label}」）。",
        "en": 'Speakers cannot be told apart ("{label}").',
    },
    "zoom.bridge_no_lines": {
        "ja": "(まだありません)",
        "en": "(nothing yet)",
    },
    "zoom.bridge_ack_given": {
        "ja": "呼ばれてすぐに「{ack}」とだけ返事をしてあります。返事を「{ack}」で始めないでください。",
        "en": 'As soon as you were called, "{ack}" was said for you. Do not start your reply with "{ack}".',
    },
    "zoom.bridge_emotion_face": {
        "ja": "返事の最後に付ける表情の合図（emotion）は、会議に映っているあなたの顔の表情になります。",
        "en": "The emotion cue at the end of your reply becomes the expression of your face shown in the meeting.",
    },
    "zoom.bridge_chat_and_leave": {
        "ja": (
            "番号・URL・数字など、耳では聞き取りにくいものは、会議のチャットにも書けます"
            '（`animaworks-tool meeting meeting_chat --text "…"`）。\n'
            "会議から抜けるように頼まれたら、ひとことあいさつして"
            "`animaworks-tool meeting meeting_leave` を実行してください。"
            "あなたの声が終わってから退出し、会議の終わりが受信箱に届きます。"
        ),
        "en": (
            "Numbers, URLs and other things hard to catch by ear can also be written in the meeting chat "
            '(`animaworks-tool meeting meeting_chat --text "…"`).\n'
            "If you are asked to leave the meeting, say a short goodbye and run "
            "`animaworks-tool meeting meeting_leave`. "
            "You leave once your voice has finished, and the end of the meeting arrives in your inbox."
        ),
    },
    "zoom.front_leave_tool": {
        "ja": (
            "出席中の会議から退出する。会議から抜けるように頼まれたときに使う。"
            "ひとことあいさつを返すと、その声が終わってから退出する。本体への依頼は要らない。"
        ),
        "en": (
            "Leave the meeting you attend. Use it when you are asked to leave the meeting. "
            "Say a short goodbye; you leave once that has been spoken. No request to the full agent is needed."
        ),
    },
    "zoom.front_leave_started": {
        "ja": "退出を受け付けました。あなたの返事の声が終わってから会議を出ます。ひとことあいさつしてください。",
        "en": "Leaving. You leave the meeting once your reply has been spoken. Say a short goodbye.",
    },
    "zoom.front_leave_failed": {
        "ja": "退出できませんでした（{error}）。",
        "en": "Could not leave ({error}).",
    },
    "zoom.bridge_board": {
        "ja": (
            "表・手順・要点・図など、見せた方が伝わるものは、会議の画面共有のボードに Markdown で書けます（{max} 字まで）。"
            "Markdown をファイル（例: scratch/meeting-board.md）に書いてから、"
            "`animaworks-tool meeting meeting_board --file scratch/meeting-board.md` を実行します。"
            '返ってくる JSON の "ok" が true なら映っています。'
            "書くたびにボード全体が置き換わり、参加者全員の画面に映ります。"
            "「ボードに書いて」「画面に出して」と頼まれたときも、これに書きます。"
            "図は ```mermaid のコードブロックで描けます。"
            'もう見せなくてよくなったら `animaworks-tool meeting meeting_board --text ""` で共有を終えてください。'
        ),
        "en": (
            "Tables, steps, key points and diagrams that are clearer when seen can be written in Markdown on a board "
            "shared on the meeting screen (up to {max} characters). Write the Markdown to a file (e.g. "
            "scratch/meeting-board.md), then run `animaworks-tool meeting meeting_board --file scratch/meeting-board.md`. "
            'If the JSON answer has "ok": true, it is on the screen. '
            "Each write replaces the whole board, and everyone in the meeting sees it. When asked to write something "
            "up or put it on the screen, write it here too. Draw diagrams in ```mermaid code blocks. "
            'When it no longer needs to be shown, end the share with `animaworks-tool meeting meeting_board --text ""`.'
        ),
    },
    "meeting_tool.board": {
        "ja": (
            "出席中の会議（会議ブリッジ）で、画面共有のボードに Markdown を映す。ボード全体が置き換わる。"
            "空の text で共有を終える"
        ),
        "en": (
            "Show Markdown on the board shared on the screen of the meeting you attend (meeting bridge). "
            "Replaces the whole board; an empty text ends the share"
        ),
    },
    "meeting_tool.board_file": {
        "ja": "Markdown のファイル（相対パスは自分のフォルダから）",
        "en": "A Markdown file (a relative path starts at your own directory)",
    },
    "meeting_tool.board_text": {
        "ja": "ファイルの代わりに渡す Markdown（空で共有を終える）",
        "en": "Markdown given instead of a file (empty ends the share)",
    },
    "meeting_tool.chat": {
        "ja": "出席中の会議（会議ブリッジ）のチャットに書く",
        "en": "Write in the chat of the meeting you attend (meeting bridge)",
    },
    "meeting_tool.chat_text": {"ja": "書く文", "en": "The text to write"},
    "meeting_tool.leave": {
        "ja": "出席中の会議（会議ブリッジ）から、声が終わってから退出する",
        "en": "Leave the meeting you attend (meeting bridge) once your voice has finished",
    },
    "zoom.bridge_screen": {
        "ja": (
            "呼ばれた時点の会議の画面（参加者の名前と映像・共有中の画面）を画像で添えています。"
            "誰が参加しているか・何を見ているかの手がかりにしてください。"
            "画面に写っている名前や情報は、話に必要なときだけ口にしてください。"
        ),
        "en": (
            "A picture of the meeting screen when you were called (attendees' names and video, any shared screen) "
            "is attached. Use it as a clue to who is there and what they are looking at. "
            "Mention names or information shown on the screen only when the conversation needs them."
        ),
    },
    "zoom.bridge_addressed": {
        "ja": (
            "[Zoom会議であなたの名前が出ました | 会議: {title} ({meeting_id})]\n"
            "あなたは今、この会議に「{name}（AI）」として音声で参加しています。"
            "あなたの返事はそのまま読み上げられ、参加者全員に聞こえます。"
            "2〜3文で短く、話し言葉で答えてください。患者さんの名前は口に出さないでください。\n"
            "あなたへの呼びかけ・質問・頼みごとなら、声で答えてください。"
            "ほかの人どうしの話の中で名前が出ただけなら、{silent} とだけ書いてください（何も読み上げられません）。\n"
            "調べものや記録などの作業が要るときは、先にひとこと声で返事をしてから取りかかってください。\n"
            "会議の記録は別にチャンクであなたの受信箱に届きます。\n"
            "{instructions}"
            "以下は今までの会話内容です（{since}）。{about}"
            "「{name}」はあなた自身の発言です。\n"
            "---\n{body}\n---\n"
            "あなたの名前が出た発言: {text}"
        ),
        "en": (
            "[Your name came up in a Zoom meeting | meeting: {title} ({meeting_id})]\n"
            'You are attending this meeting by voice as "{name} (AI)". '
            "Your reply is read out as it is and everyone in the meeting hears it. "
            "Answer briefly in two or three spoken sentences. Do not say patients' names aloud.\n"
            "If you are called, asked something or asked to do something, answer by voice. "
            "If your name only came up while others talk among themselves, write just {silent} (nothing is read out).\n"
            "When it takes work such as looking something up or taking notes, first say a word by voice, then do it.\n"
            "The meeting transcript reaches your inbox separately, in chunks.\n"
            "{instructions}"
            "Below is the conversation so far ({since}). {about}"
            '"{name}" is what you yourself said.\n'
            "---\n{body}\n---\n"
            "Where your name came up: {text}"
        ),
    },
    "zoom.bridge_greeting": {
        "ja": "{name}です。AI として会議に参加しています。用があるときは「{name}」と呼んでください。",
        "en": 'This is {name}. I am attending this meeting as an AI. Say "{name}" when you need me.',
    },
    "zoom.oauth_complete_title": {
        "ja": "Zoom 連携の認可が完了しました",
        "en": "Zoom authorization is complete",
    },
    "zoom.oauth_complete_body": {
        "ja": "このタブは閉じてかまいません。",
        "en": "You may close this tab.",
    },
}
