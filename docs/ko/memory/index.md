<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/index.md -->
<!-- i18n: source-sha256=02bf486dc725f4d648b4120387802ed1719169decf927a37d32a00ae296057a4 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

> 확인한 커밋: d6bad2fc4

# 기억 시스템

AnimaWorks는 파일에 기억을 보관한다. Anima는 필요한 자료를 문맥에 넣고 기록, 통합, 정리 방법을 판단한다.

## 인간의 기억 모델과의 대응

| 인간의 기억 | AnimaWorks | 역할 |
|---|---|---|
| 작업 기억 | LLM의 컨텍스트 | 현재 판단에 필요한 정보를 일시적으로 유지한다. |
| 에피소드 기억 | `episodes/` | 언제 무슨 일이 있었는지를 시계열로 기록한다. |
| 의미 기억 | `knowledge/` | 경험에서 얻은 지식, 교훈, 방침을 유지한다. |
| 절차 기억 | `procedures/`, `skills/` | 작업 진행 방식이나 재사용 가능한 절차를 유지한다. |
| 구조화된 사실 | `facts/` | 기존 사실을 검색할 수 있다. 새 사실을 자동 추출하지 않는다. |

[실행 시 문맥](priming.md)과 [파일 검색](retrieval.md)에서 정보 접근 방법을 확인한다.

## 기억 디렉터리

Anima별 기억 영역은 `~/.animaworks/animas/{name}/` 아래에 있다.

| 디렉터리 | 역할 |
|---|---|
| `episodes/` | 매일의 사건이나 작업의 에피소드 기록. |
| `knowledge/` | 의미 기억. 지식, 교훈, 방침 등을 Markdown으로 유지한다. |
| `procedures/` | 절차를 Markdown으로 유지하고, 실행 결과를 사용해 신뢰도나 버전을 추적한다. |
| `facts/` | 날짜 단위의 JSONL에 atomic fact를 저장한다. |
| `skills/` | 절차서나 도구 활용의 재사용 가능한 스킬 문서를 유지한다. |
| `state/` | 현재 상태나, fact에서 재구성 가능한 entity registry 등의 상태 데이터를 유지한다. |
| `shortterm/` | 세션 중의 단기 데이터와 스트리밍 저널을 유지한다. |

대인 프로필은 공유 영역의 `shared/users/`에 두며, Anima 고유의 장기 기억과는 별도로 참조된다.

## Frontmatter

`knowledge/`과 `procedures/`의 Markdown에는 YAML frontmatter를 붙일 수 있다. `core/memory/frontmatter.py`는 공통의 읽기·쓰기, 복구, 기본값 보완을 담당한다. 키를 일률적으로 필수로 하는 닫힌 스키마가 아니라, 내용이나 용도에 따른 메타데이터이다.

`knowledge/`에서는 `created_at`, `updated_at`, `confidence`, `source_episodes`, `auto_consolidated`, `version`으로 기록을 관리한다. 보고로 `success_count`, `failure_count`, 신뢰도를 갱신한다. `valid_from`과 `valid_until`은 유효 기간이고 `description`은 요약이다. [실행 시 문맥](priming.md)을 참조한다.

`procedures/`에서는 `description`, `confidence`, `success_count`, `failure_count`, `version`, `created_at`, `updated_at`가 절차의 설명과 이용 결과 추적에 사용된다. `auto_distilled`는 자동 증류로 만들어진 절차를 나타내고, `protected`은 보호 지정이다. `core/memory/skill_metadata.py`은 절차의 메타데이터를 skill catalog와 공통 형식으로 다룬다. `description`이 없는 경우에는 문서의 `## 概要`에서 보완할 수 있다. 스킬 문서의 메타데이터 읽기는 `core/skills/loader.py`이 담당한다.

기본값은 [설정](../reference/config.md), 기록 정리와 절차 사용 추적은 [기억 검토](consolidation.md)를 참조한다.
