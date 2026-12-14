<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/guides/first-team.md -->
<!-- i18n: source-sha256=1083ff36585573c1fc74a1dbb2e405a8b6bccf9b5ec9d2c52d51d646e560b455 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 첫 팀 만들기

저장한 글을 그대로 다시 보내는 기능을 예로 든다. 한 명은 사용자 관점을, 다른 한 명은 기술적 위험을 살핀다. 리더가 두 의견을 모아 사용자에게 결정할 사항 하나를 제시하면 된다. 실제로 전송하지 않는다.

## 1. 작업 공간 선택

**먼저 체험하려면** [데모](../../../demo/README.ja.md)([영어](../../../demo/README.md))에서 `ja-anime`를 실행하고 3단계로 이동한다. 세 명의 구성원과 예시 기록이 들어 있다.

**직접 구성하려면** 저장소 루트에서 `uv sync --all-extras`를 실행한 뒤 `uv run --no-sync animaworks start`로 일반 서버를 시작한다. 처음 실행할 때 표시된 설정 페이지에서 모델과 인증을 설정한다. 이후 같은 데이터 디렉터리를 사용한다.

## 2. 세 명 등록

동봉된 캐릭터 시트로 구성원을 만든다. 데모 이미지와 기록은 복사되지 않는다. 먼저 목록에서 이름을 확인한다. 중복되면 생성 전에 `--name`으로 다른 이름을 지정하고 `--supervisor`와 이후 예시에도 반영한다.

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

두 명 모두 `Supervisor`가 `kaito`이고 `Enabled`가 `True`이며 `Model`을 사용할 수 있는지 확인한다. 역할마다 기본 모델이 다를 수 있다. 오프라인에서 생성했다면 서버를 시작하고 초기화가 끝날 때까지 기다린다.

## 3. 첫 요청 보내기

Kaito에게 채팅으로 다음과 같이 요청한다.

> 저장한 글을 그대로 다시 보내려고 합니다. Hina에게는 전송 전 확인할 정보 한 가지를, Sora에게는 중복 전송 방지 테스트 한 가지를 각각 위임해 주세요. 두 사람의 답을 구분하고 제가 결정할 사항 하나를 알려 주세요. 제안만 하고 코드 변경과 외부 전송은 하지 마세요.

활동 기록에서 요청 이후의 시각과 작성자를 확인한다. 예를 들어 Hina는 수신자와 본문 표시를, Sora는 연속 클릭 테스트를 제안하고 Kaito는 확인 화면을 필수로 할지 물을 수 있다. Kaito 혼자 답했다면 두 사람에게 위임했는지 확인한다.

## 4. 계속 적용할 업무 범위 정하기

반복해서 지킬 지침은 각 구성원의 `AGENTS.md`에 적는다. 예를 들면 “설계만 제안하고 전송은 사람의 승인을 기다린다.” 실제 권한은 `permissions.json`과 [공통 정책](../security.md)에서 확인한다. 불필요한 외부 연동은 켜지 않는다.

[다음 단계 — 업무 인계와 결과 검증](handoffs.md) · [가이드 목록](../README.md)
