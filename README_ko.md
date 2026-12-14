# AnimaWorks

[English](README.md) · [日本語](README_ja.md) · [简体中文](README_zh.md) · [한국어](README_ko.md)

**AI 팀에 일을 맡겨 보세요. 담당자가 바뀌어도 일은 이어집니다.**

AnimaWorks는 여러 AI 구성원이 함께 일할 수 있는 오픈 소스 프레임워크입니다. 각 구성원을 **Anima**라고 부릅니다. 저마다 역할과 기억, 일정이 있습니다. 채팅으로 일을 부탁하면 팀이 업무를 나누고 서로의 결과를 검토한 뒤 필요한 결정을 요청합니다.

[![Kaito가 Hina에게 사용자 관점을, Sora에게 위험 요소를 묻습니다. Hina는 미리보기를 제안하고 Sora는 중복 전송 테스트를 맡습니다. Kaito가 결정을 요청합니다.](docs/images/team-ko.webp)](demo/README.md)

*일본어 데모 팀의 대화 예시를 한국어로 옮긴 애니메이션입니다. 실제 답변은 모델에 따라 달라집니다.*

**[세 명의 팀원과 데모 시작하기](demo/README.md)** · [문서](https://xuiltul.github.io/animaworks/ko/)

## 세 명의 팀원과 데모 시작하기

Git과 [uv](https://docs.astral.sh/uv/)를 설치하고 Claude Code 또는 Codex에 로그인하세요. 환경 변수 `ANTHROPIC_API_KEY`가 있으면 우선 사용합니다. 모델을 호출하면 구독 한도가 차감되거나 API 비용이 발생합니다.

```sh
git clone https://github.com/xuiltul/animaworks.git
cd animaworks
uv sync --all-extras
uv run --no-sync animaworks demo --preset ja-anime --host 127.0.0.1 --data-dir ~/.animaworks-demo-ja-anime
```

[http://127.0.0.1:18501](http://127.0.0.1:18501) → **Kaito**

> 저장한 글을 그대로 다시 보내는 기능을 검토하고 있어요. Hina에게는 사용자가 확인하고 싶을 내용을, Sora에게는 테스트할 항목을 물어보세요. 두 사람의 답변을 기다렸다가 제가 결정할 사항 하나를 정리해 주세요. 이번에는 제안만 해 주세요. 코드를 수정하거나 외부에 메시지를 보내지 마세요.

답변이 오면 “다시 보내기 전에 본문을 미리 볼 수 있게 해 주세요”라고 덧붙여 보세요. 제안이 어떻게 달라지나요? 데모에는 3일 분량의 가상 기록이 포함되어 있고 다시 시작해도 기존 데이터를 사용합니다. [영어 팀 또는 실사풍 이미지로 전환하기](demo/README.md)

## 코드 리뷰를 통과한 변경 사항이 실제 테스트에서 반려된 날

사람과 Anima 여덟 명이 함께 일하는 팀에서 있었던 일입니다. 고객 지원 담당자가 사용자 문의를 제품 책임자에게 전달했습니다. 개발 책임자가 확인해 보니 기존 방식으로는 글을 다시 생성해서 원문 그대로 전송하기 어려웠습니다.

개발자가 기능을 구현하고 리뷰 담당자가 코드를 읽은 뒤 잠정 승인했습니다. **테스트 담당자가 같은 버전을 직접 실행해 문제를 발견하고 수정을 요청했습니다.** 테스트 중에 다른 문제도 발견돼 개발 책임자가 제품 책임자에게 별도 과제로 다룰지 물었습니다.

수정본이 테스트를 통과한 뒤 코드가 다시 바뀌었습니다. 개발자는 재검증을 요청했습니다. 다음 날 아침 테스트 담당자가 최신 버전의 통과를 알렸고, 개발 책임자가 준비 완료로 표시한 뒤 그날 변경 사항이 병합됐습니다.

**야간 모니터링**　모니터링 담당자가 작업이 밀린다고 보고했습니다. 개발 책임자는 시작 시각을 앞당기는 방안을 검토했지만 이틀 밤 모두 마감 전에 처리가 끝나 기존 시각을 유지했습니다.

**경쟁사 조사**　조사 담당자가 제품과 요금 페이지를 직접 확인해 보자고 제안했습니다. 주간 비교표에 2주 연속 새 정보가 없으면 기존 방식으로 돌아가기로 했습니다.

[여덟 역할의 분담과 의사 결정 과정 보기](docs/ko/case-studies/team.md)

## 내 팀 만들기

데모를 종료한 뒤 같은 저장소에서 일반 서버를 시작하세요. 처음 실행할 때 브라우저에서 설정을 마칩니다. 위 데모와는 별도의 데이터 디렉터리를 사용합니다.

```sh
uv run --no-sync animaworks start
```

[http://localhost:18500](http://localhost:18500) · [문서](docs/ko/README.md)

[첫 팀 만들기](docs/ko/guides/first-team.md) · [업무 인계와 결과 검증](docs/ko/guides/handoffs.md) · [정기 업무 설계](docs/ko/guides/routine-work.md)

## [Organization-as-Code](docs/ko/vision.md)

- [역할 정의하기](docs/ko/architecture/anima-files.md) 각 구성원의 업무와 판단 기준을 파일에 기록합니다.
- [업무 위임하기](docs/ko/architecture/tasks.md) 담당자, 완료 조건, 결과를 받을 사람을 정합니다.
- [기억 검색하기](docs/ko/memory/retrieval.md) 과거 결정의 근거를 원문에서 확인합니다.
- [권한 설정하기](docs/ko/security.md) 사람의 승인이 필요한 작업을 정합니다.

[Heartbeat와 Cron](docs/ko/architecture/lifecycle.md)으로 정기 업무를 설정합니다. [Slack 메시지](docs/ko/integrations/slack.md)와 [Zoom 회의 참여](deploy/meeting/README.md)에는 추가 설정이 필요합니다. [시스템 구조](docs/ko/architecture/index.md) · [모델 실행 방식](docs/ko/architecture/execution.md)

[CLI](docs/ko/reference/cli.md) · [API](docs/ko/reference/api.md) · [Changelog](CHANGELOG.md) · [개발에 참여하기](CONTRIBUTING.md) · [Apache 2.0 라이선스](LICENSE)
