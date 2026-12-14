# AnimaWorks

[English](README.md) · [日本語](README_ja.md) · [简体中文](README_zh.md) · [한국어](README_ko.md)

**把任务交给 AI 团队。换人接手，工作也能继续。**

AnimaWorks 是一个让多个 AI 成员协作的开源框架。每位成员称为 **Anima**，都有自己的职责、记忆和日程。你在聊天中提出需求，成员们可以分头处理、互相核对结果，再把需要你决定的问题带回来。

[![Kaito 请 Hina 考虑用户体验，请 Sora 评估风险。Hina 提议预览正文，Sora 负责测试重复发送，Kaito 请你做决定。](docs/images/team-zh.webp)](demo/README.md)

*动画演示了日语示例团队的一次对话，台词已译为中文。实际回复因模型而异。*

**[体验三人团队](demo/README.md)** · [英文文档](https://xuiltul.github.io/animaworks/en/)

## 体验三人团队

安装 Git 和 [uv](https://docs.astral.sh/uv/)，并登录 Claude Code 或 Codex。如果已设置 `ANTHROPIC_API_KEY`，程序会优先使用它。模型调用会消耗订阅额度或产生 API 费用。

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[http://127.0.0.1:18501](http://127.0.0.1:18501) → **Kaito**

> 我们想让用户原样重发已保存的文字。请问问 Hina，用户会想确认哪些内容，再问问 Sora，哪些情况需要测试。等两人答复后，整理出一个需要我决定的问题。这次只提方案，请勿修改代码或对外发送消息。

收到答复后，试着补充一句「让用户在重发前预览正文」，看看方案有何变化。示例自带三天的模拟记录，重启时会沿用已有数据。[切换到英语团队或写实风格](demo/README.md)

## 代码通过了审查，实际测试却要求返工

一个由人类和八位 Anima 组成的团队曾处理过这样的咨询。客服把用户的问题转给产品负责人。开发负责人核查后发现，现有操作会重新生成文字，无法保证原样重发。

工程师提交了修改，审查人员阅读代码后初步通过。**测试人员实际运行了同一版本，发现问题并要求返工。** 测试还发现了另一个问题，开发负责人向产品负责人询问是否单独立项。

修订版通过了测试，随后代码又有变动。工程师再次申请测试。第二天早上，测试人员确认最新版通过，开发负责人将其标记为就绪，修改当天合入主分支。

**夜间监控**　监控人员报告任务积压。开发负责人考虑提前启动任务，连续观察两晚后发现队列都能在截止时间前清空，于是保留原来的启动时间。

**竞品调研**　调研人员提议直接查看产品页和价格页。团队约定，如果每周对比表连续两周没有新增信息，就恢复原来的调研方法。

[查看八个角色的分工和决策过程（英文）](docs/en/case-studies/team.md)

## 组建自己的团队

停止演示，在同一个仓库目录中启动常规服务器。首次启动时在浏览器中完成设置。常规服务器和上面的演示使用不同的数据目录。

```sh
uv run --no-sync animaworks start
```

[http://localhost:18500](http://localhost:18500) · [英文文档](docs/en/README.md)

[创建团队（英文）](docs/en/guides/first-team.md) · [交接与复核（英文）](docs/en/guides/handoffs.md) · [定期任务（英文）](docs/en/guides/routine-work.md)

## [Organization-as-Code](docs/en/vision.md)

- [定义角色](docs/en/architecture/anima-files.md) 把各成员的职责和判断标准写入各自的文件。
- [委派任务](docs/en/architecture/tasks.md) 明确负责人、完成条件和结果接收人。
- [检索记忆](docs/en/memory/retrieval.md) 查看以往决策的原始依据。
- [设置权限](docs/en/security.md) 确定哪些操作需要人工批准。

使用 [Heartbeat 和 Cron](docs/en/architecture/lifecycle.md) 安排周期性工作。[Slack 消息](docs/en/integrations/slack.md) 和 [参加 Zoom 会议](deploy/meeting/README.md) 需要额外配置。[系统架构](docs/en/architecture/index.md) · [模型运行方式](docs/en/architecture/execution.md)

[CLI](docs/en/reference/cli.md) · [API](docs/en/reference/api.md) · [Changelog](CHANGELOG.md) · [参与开发](CONTRIBUTING.md) · [Apache 2.0 许可证](LICENSE)
