# Try the AnimaWorks demo

[AnimaWorks](../README.md) · [日本語ガイド](README.ja.md)

The demo starts with three days of fictional activity. New requests and scheduled work use a real model and count toward your subscription or API bill.

## First run

Install Git and [uv](https://docs.astral.sh/uv/). Sign in to Claude Code with `claude` or Codex with `codex login`. The demo checks for `ANTHROPIC_API_KEY` first, then Claude Code, then Codex.

If you haven't cloned the repository yet, run the following commands.

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
```

From the repository root, launch the Japanese team from the animation.

```sh
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[Open the demo](http://127.0.0.1:18501). If the port is busy, append `--port 18502` to the command and use the same port in your browser. For an English workspace, use the [English preset](#choose-a-team) below.

## Give Kaito a task

| Kaito · Product manager | Hina · Assistant | Sora · Lead engineer |
|:---:|:---:|:---:|
| ![Kaito](presets/ja-anime/assets/kaito/avatar_chibi.png) | ![Hina](presets/ja-anime/assets/hina/avatar_chibi.png) | ![Sora](presets/ja-anime/assets/sora/avatar_chibi.png) |
| Delegates and gathers decisions | Checks the user experience | Investigates technical risks |

Send this to Kaito. For the English team, address Alex and replace Hina and Sora with Nova and Kai.

> We want people to resend saved text without changing it. Ask Hina what users will want to check and Sora what we should test. Wait for both replies, then bring me one decision. Just a proposal, please. Don't edit code or contact anyone outside the team.

1. Look at the **activity feed**. Check timestamps to distinguish new work from sample history.
2. Check the **task board** for owners and progress. If the manager answers directly, ask for separate assignments and each person's findings.
3. Return to **chat**. Say “Let people preview the text before resending.” Ask how each teammate's feedback changed the plan.

## Choose a team

| Preset | Language and style | Team |
|---|---|---|
| `ja-anime` | Japanese, illustrated | Kaito / Hina / Sora |
| `ja-business` | Japanese, realistic | Kaito / Hina / Sora |
| `en-anime` | English, illustrated | Alex / Nova / Kai |
| `en-business` (default) | English, realistic | Alex / Nova / Kai |

Press Ctrl+C in the terminal to stop the demo. To try the English team without changing the first workspace, use a different directory.

```sh
uv run --no-sync animaworks demo --preset en-business --host 127.0.0.1 --data-dir ~/.animaworks-demo-en-business
```

The first launch copies the settings and artwork. Subsequent launches reuse the same data, including the portraits. Choose an unused directory to try new artwork without losing your history. The default directory is `~/.animaworks-demo`. **The `--reset` option deletes the entire initialized directory you select.**

[Start your own team](../README.md) · [Delegation](../docs/en/architecture/tasks.md) · [Schedules](../docs/en/architecture/lifecycle.md) · [Permissions](../docs/en/security.md)

[Build your first team](../docs/en/guides/first-team.md) · [Hand off and verify work](../docs/en/guides/handoffs.md) · [Schedule recurring work](../docs/en/guides/routine-work.md)
