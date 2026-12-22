#!/bin/bash
# Real CLI against a new, synthetic v1 data directory. No production DB or credentials copied.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked -q
umask 077
base=$(mktemp -d /tmp/aw-legacy.XXXXXXXX)
echo "Test directory $base"
root=$base/data
state=$base/state
inbox=$root/shared/inbox/example
board=$root/shared/taskboard.sqlite3
mkdir -p "$root/animas/"{example,manager} "$inbox" "$state"
for n in example manager;do
 echo '{"model":"codex/gpt-6.3-astra","enabled":true}' > "$root/animas/$n/status.json"
 echo 'You are a test assistant.' > "$root/animas/$n/IDENTITY.md"
done
echo '{"id":"msg1","to_person":"example","from_person":"manager","source":"anima","type":"message","thread_id":"thread","content":"Reply exactly RECEIVED"}' > "$inbox/msg1.json"
awk '/^_SCHEMA = """/{on=1;next}/^"""/{on=0}on' ../core/tasks/board/tasks.py | sqlite3 "$board"
sqlite3 "$board" <<'SQL'
INSERT INTO tasks(anima,task_id,entry_json,input_json,ready) VALUES
('example','first','{"status":"pending","meta":{}}','{"task_type":"llm","description":"Create proof.txt with exactly the string FIRST using printf. Verify the content. End your reply with TASK_DONE.","reply_to":"manager"}',1),
('example','second','{"status":"pending","meta":{}}','{"task_type":"llm","description":"Write SECOND to proof.txt using printf. Verify the content. End your reply with TASK_DONE.","depends_on":["first"]}',1),
('example','hold','{"status":"pending","meta":{}}','{"task_type":"llm","description":"DO NOT RUN"}',0);
SQL
AW_V2_AUTO=example AW_V2_LEGACY_WRITES=1 target/debug/animaworks-v2 "$root" "$state" 0 &
pid=$!
trap 'kill -TERM "$pid"; wait "$pid"' EXIT
for i in {1..180}; do
 if [[ -f $inbox/processed/msg1.json && $(sqlite3 -cmd '.timeout 500' "$board" "select count(*) from tasks where json_extract(entry_json,'$.status')='done'") == 2 ]];then break;fi
 sleep .5
done
sqlite3 "$board" "select task_id,json_extract(entry_json,'$.status'),ready from tasks"
[[ -f $inbox/processed/msg1.json && ! -f $inbox/msg1.json ]]
[[ $(cat "$state/work/example/task-first/proof.txt") == FIRST ]]
[[ $(cat "$state/work/example/task-second/proof.txt") == SECOND ]]
[[ $(sqlite3 "$board" "select count(*) from task_attempts where ended_at is not null and stop_kind='completed'") == 2 ]]
[[ $(sqlite3 "$board" 'select count(*) from task_attempts') == 2 ]]
[[ $(sqlite3 "$board" "select count(*) from task_wakeups where reason='completion'") == 1 ]]
[[ $(sqlite3 "$state/events.sqlite3" "select count(*) from events where kind='inbox' and status='done'") == 1 ]]
