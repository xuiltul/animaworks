하트비트입니다. 깨어난 이유: {wake_reason}

## 지난번부터의 변화 ({since})
{digest}

## 목표 (HEARTBEAT.md)
{objectives}

## 자발적 안건 (open 상위 5건)
{initiatives}

## 남은 것
오늘, 사람에게 스스로 보내는 연락 (call_human): {human_quota}

{steps}

대기는 pending으로 두고 `waiting_for`에 기록한다. 실행 입력이 있는 task·time·job은 자동 재개된다. 회신은 ref에 전송 결과의 thread:메시지ID, PR은 pr에 owner/repo#번호와 ref에 대기 조건을 기록하고 변경을 확인한 뒤 진행한다. 완료는 done, 불필요하면 cancelled.
권한 내에서 진행하고 막히면 담당자에게 send_message(intent="question")로 문의한다. 사람의 판단이나 승인, 긴급 보고에 call_human을 사용한다
