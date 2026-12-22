#!/bin/bash
# Opt-in smoke test. Uses a signed-in Codex CLI and a synthetic profile only.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked -q
umask 077
base=$(mktemp -d /tmp/aw-live.XXXXXXXX)
echo "Test directory $base"
p=$base/data/animas/example
state=$base/state
mkdir -p "$p" "$state"
echo '{"model":"codex/gpt-6.3-astra","enabled":true,"heartbeat_interval_minutes":1}' > "$p/status.json"
echo 'You are a test assistant. Follow the current request only.' > "$p/IDENTITY.md"
echo 'Write the exact bytes pulse into result.txt in this directory using printf in a shell. Reply OK.' > "$p/HEARTBEAT.md"
cat > "$p/cron.md" <<'JOBS'
## command
schedule: * * * * *
type: command
command: printf 'signal'
skip_pattern: ^quiet$
trigger_heartbeat: true
If the output equals "signal", execute this literal shell command in the working directory: printf %s FOLLOWUP_OK > result.txt . Do not include the final period in the command. Reply OK.
## model
schedule: * * * * *
type: llm
Write the exact bytes clock into result.txt in this directory with printf in a shell. Reply OK.
JOBS
stop(){ if [[ -n ${pid:-} ]]; then kill -TERM "$pid"; wait "$pid"; pid=; fi; }
trap stop EXIT
start(){
 AW_V2_AUTO="$1" target/debug/animaworks-v2 "$base/data" "$state" 0 &
 pid=$!
 for i in {1..80}; do [[ -S $state/api.sock ]] && return; sleep .1; done
 exit 1
}
api(){ curl -fsS --unix-socket "$state/api.sock" "http://localhost/api/$1"; }
start ''
api system/scheduler | jq -er '.[] | select(.job.kind=="command") | .digest' > "$state/commands.allow"
stop
start example
for i in {1..120}; do
 if [[ -f $state/work/example/auto-heartbeat-0/result.txt && -f $state/work/example/auto-cron-1/result.txt && -f $state/work/example/follow-auto-command-0/result.txt ]] &&
    [[ $(api system/health |jq '.running+.queued') == 0 ]]; then break; fi
 sleep .5
done
stop
[[ $(cat "$state/work/example/auto-heartbeat-0/result.txt") == pulse ]]
[[ $(cat "$state/work/example/auto-cron-1/result.txt") == clock ]]
[[ $(cat "$state/work/example/follow-auto-command-0/result.txt") == FOLLOWUP_OK ]]
sqlite3 "$state/events.sqlite3" 'select kind,status,count(*) from events group by kind,status'
[[ $(sqlite3 "$state/events.sqlite3" "select count(*) from events where status!='done'") == 0 ]]
