# common_knowledge 참조 경로

Anima가 common_knowledge에 접근하는 4가지 경로와 백그라운드의 RAG 인덱스 구축 메커니즘.

---

## 참조 경로의 전체 구조

| # | 경로 | 유형 | Anima의 인식 |
|---|------|--------|------------|
| 1 | 시스템 프롬프트 힌트 | 자동 | 힌트를 보고 능동적으로 접근 |
| 2 | `search_memory` 도구 | 능동 | scope 지정으로 명시적 검색 |
| 3 | `read_memory_file` / `write_memory_file` | 능동 | 경로 지정으로 직접 접근 |
| 4 | Claude Code 직접 파일 I/O (Mode S) | 능동 | Read/Write 등으로 직접 접근 |

---

## 경로 1: 시스템 프롬프트로의 힌트 주입

지식, 에피소드, 활동 기록, 기존 사실이 필요하면 `search_memory`로 검색하세요. 스킬은 `scope="skills"`, 절차는 `scope="procedures"`를 지정하고 `read_memory_file`로 원문을 확인하세요. 결과는 참고 자료로 취급하고 권한과 승인 조건을 지키세요.

## 경로 2: `search_memory` 도구

Anima가 `search_memory(query="...", scope="common_knowledge")`을 호출하면 키워드 검색과 벡터 검색의 하이브리드로 common_knowledge를 검색한다.

- **키워드 검색**: `~/.animaworks/common_knowledge/` 내의 .md 파일을 텍스트 스캔
- **벡터 검색**: `shared_common_knowledge` 컬렉션을 검색
- **scope 지정**: `knowledge` / `episodes` / `procedures` / `common_knowledge` / `skills` / `activity_log` / `all`. `"common_knowledge"`로 한정 검색, `"all"` (기본값)에도 포함됨
- **`scope="all"`**: 벡터 검색의 각종 컬렉션에 더해 **activity_log의 BM25 결과를 RRF (Reciprocal Rank Fusion)로 통합**한다. 광범위 검색 시 최근 행동 로그도 후보에 포함됨

### 사용 예
```
search_memory(query="メッセージ 送信", scope="common_knowledge")
search_memory(query="レート制限", scope="all")
```

## 경로 3: `read_memory_file` / `write_memory_file`

Anima가 `read_memory_file(path="common_knowledge/...")`을 호출하면 경로 접두사를 감지하여 `~/.animaworks/common_knowledge/`으로 해석한다.

- **읽기**: 모든 Anima가 접근 가능
- **쓰기**: 모든 Anima가 접근 가능 (공유 지식 축적용)
- **경로 트래버설 방어**: `is_relative_to` 체크로 common_knowledge 외부로의 접근을 방지

### 사용 예
```
read_memory_file(path="common_knowledge/00_index.md")
write_memory_file(path="common_knowledge/operations/new-guide.md", content="...")
```

## 경로 4: Claude Code 직접 파일 I/O (Mode S만)

Mode S에서는 Claude Code의 내장 도구 (Read, Write, Grep, Glob 등)로 `~/.animaworks/common_knowledge/`에 직접 접근할 수 있다.

- **권한**: `handler_perms.py`에서 공유 읽기 전용 디렉터리로 허용
- **대상 모드**: Mode S (Agent SDK)만

---

## 백그라운드: RAG 인덱스 구축

common_knowledge가 벡터 검색에서 발견되려면 ChromaDB에 인덱스되어 있어야 한다.

### 인덱스 시점

1. **Anima 시작 시**: `MemoryManager` 초기화 시 `_ensure_shared_knowledge_indexed()`이 호출되어 SHA-256 해시로 변경을 감지. 변경이 있으면 `shared_common_knowledge` 컬렉션에 재인덱스
2. **일일 04:00**: `_run_daily_indexing()`에서 모든 Anima의 벡터 DB를 증분 인덱스 업데이트. common_knowledge도 이 시점에 재인덱스됨

### 청킹 전략

`memory_type="common_knowledge"`의 경우 knowledge와 동일한 **Markdown 헤딩 구분**으로 청킹된다.

### 컬렉션 이름

`shared_common_knowledge` (모든 Anima 공유의 단일 컬렉션)

---

## reference/와의 차이

| 항목 | common_knowledge | reference |
|------|-----------------|-----------|
| RAG 인덱스 | 대상 (`shared_common_knowledge`) | **비대상** |
| `search_memory` | `knowledge` / `episodes` / `procedures` / `common_knowledge` / `skills` / `activity_log` / `all`로 검색 가능 (`reference/`는 대상 외) | 검색 불가 |
| `read_memory_file` | 읽기·쓰기 가능 | **읽기 전용** |
| 용도 | 일상의 실용 가이드·판단 기준 | 상세한 기술 참조 |
| 시스템 프롬프트 | 힌트 주입 있음 | 힌트 주입 있음 (별도 섹션) |
