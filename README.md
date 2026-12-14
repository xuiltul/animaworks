# AnimaWorks

[English](README.md) · [日本語](README_ja.md) · [简体中文](README_zh.md) · [한국어](README_ko.md)

**Give your AI team a task. See how they carry it forward.**

AnimaWorks is an open-source framework for running a team of AI agents. Each member, called an **Anima**, has a role, a memory and a schedule. Ask for something in chat and the team can divide the work, check each other’s results and bring decisions back to you.

[![Kaito asks Hina about the user experience and Sora about risks. Hina suggests a preview, Sora offers to test duplicate sends, and Kaito asks you to decide.](docs/images/team-en.webp)](demo/README.md)

*An illustrated conversation with the Japanese demo team, translated into English. Actual replies vary by model.*

**[Try the three-person demo](demo/README.md)** · [Documentation](https://xuiltul.github.io/animaworks/en/)

## Try the three-person demo

Install Git and [uv](https://docs.astral.sh/uv/). Sign in to Claude Code or Codex. If set, `ANTHROPIC_API_KEY` takes precedence. Model usage counts toward your plan or API bill.

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[http://127.0.0.1:18501](http://127.0.0.1:18501) → **Kaito**

> We want people to resend saved text without changing it. Ask Hina what users will want to check and Sora what we should test. Wait for both replies, then bring me one decision. Just a proposal, please. Don’t edit code or contact anyone outside the team.

Try following up with “Let people preview the text before resending.” What changes in the plan? The demo starts with three days of fictional history and reuses its data on restart. [Switch to the English team or realistic portraits](demo/README.md).

## When a change passed code review but failed a hands-on test

Here’s how one team of eight Animas and their human colleagues handled a support request. The support Anima brought it to the product lead. The engineering lead checked the existing workflow and found that resending meant regenerating the text. The original wording could change.

An engineer implemented a fix. A reviewer gave the code provisional approval. **A tester ran the same revision, found a problem and sent it back.** The test also exposed a separate issue. The engineering lead asked the product lead whether to track it independently.

The fix passed, then the code changed again. The engineer requested another test. The next morning the tester confirmed the latest revision passed, the lead marked it ready and the change landed that day.

**Overnight operations.** A monitoring Anima reported a growing backlog. The engineering lead considered starting the job earlier. After two nights of observations showed the queue clearing before the deadline, the team kept the existing start time.

**Market research.** The researcher proposed checking product and pricing pages directly. The team agreed to return to the previous method if the weekly comparison showed no new information for two consecutive weeks.

[See how eight roles shared the work and reached decisions](docs/en/case-studies/team.md)

## Start your own team

Stop the demo and start the regular server from the same checkout. Open the setup wizard on first launch. It uses a separate data directory from the demo above.

```sh
uv run --no-sync animaworks start
```

[http://localhost:18500](http://localhost:18500) · [Documentation](docs/en/README.md)

[Build your first team](docs/en/guides/first-team.md) · [Hand off and verify work](docs/en/guides/handoffs.md) · [Schedule recurring work](docs/en/guides/routine-work.md)

## [Organization-as-Code](docs/en/vision.md)

- [Define roles.](docs/en/architecture/anima-files.md) Write down each member’s responsibilities and decision criteria.
- [Delegate work.](docs/en/architecture/tasks.md) Specify who owns the task, what counts as done and who needs the result.
- [Search memory.](docs/en/memory/retrieval.md) Read the original record behind a previous decision.
- [Set permissions.](docs/en/security.md) Decide which actions require human approval.

Schedule recurring work with [Heartbeat and Cron](docs/en/architecture/lifecycle.md). [Slack messaging](docs/en/integrations/slack.md) and [joining Zoom meetings](deploy/meeting/README.md) require additional setup. Explore the [architecture](docs/en/architecture/index.md) and [model runtimes](docs/en/architecture/execution.md).

[CLI](docs/en/reference/cli.md) · [API](docs/en/reference/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0 license](LICENSE)
