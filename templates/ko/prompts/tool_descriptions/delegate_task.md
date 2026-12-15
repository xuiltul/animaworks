【중요】직속 부하인 Anima에게 작업을 위임한다(부하의 TaskExec가 실행한다. 당신 자신은 실행하지 않는다).
이미 아는 담당자, 대상, 상태로 중복을 확인하고 부족한 정보만 list_tasks로 조회한다. 미완료 요청에는 기존 task_id와 함께 send_message로 추가 지시한다.
summary 앞에 [PR #N], [Issue #N] 또는 대상 이름을 붙인다. 반복될 수 있는 요청에는 subject(예 github:owner/repo#123)와 선택적 version(예 head SHA)을 지정한다. 같은 담당자·subject·version의 미완료 요청은 기존 task_id와 deduplicated=true가 반환되고 DM은 전송되지 않는다. 변경이 없으면 반환된 task_id와 status를 재사용한다.
instruction은 자체 완결형으로 작성한다(TaskExec는 대화 기록을 갖고 있지 않다). PR 번호·URL·수정할 점·완료 기준만 작성하고, 절차 조건이나 대장의 상태 용어로 제약하지 않는다.
