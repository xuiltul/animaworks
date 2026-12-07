# Message Send/Receive Operations Guide

This summarizes operations for message delivery, Inbox startup, and avoiding conversation loops.
The legacy send budget, depth rejection, and Inbox cooldown / cascade / intent filters have been removed.

## Rules Remaining at Send Time

- The intent of `send_message` is `report` or `question`. Use `delegate_task` for task delegation.
- At most one DM to the same recipient per run. This is a guard to avoid duplicate sends, and there is no upper limit on the number of recipients.
- There is no hourly or daily send budget, and no send rejection based on per-pair conversation depth.
- Conversation depth between internal Anima may be recorded in logs for diagnostic purposes. This is observation only and does not discard message bodies or reject sends.

## Inbox Startup and Processing

New JSON files in the Inbox are detected via file change notifications, and if there are unread messages, Inbox processing starts.
Only one Inbox processing instance runs at a time. Messages that arrive during execution are processed together in the next single pass.
In case a file notification is missed, unread messages are rechecked every 45 seconds. On a Provider-side failure, wait for the recovery time of `rate_guard` and leave unread messages in place.

When there are a large number of messages, overflow to `state/overflow_inbox/` remains as capacity protection. This is not suppression by sender or intent, and overflowed messages can be checked and processed later.

## Recording and Verification

`Messenger.send` records sent messages in the activity log. If a conversation continues for a short time, diagnostic logs may be added, but the send result does not change.
The most recent `message_sent` / `channel_post` are used by `core/memory/priming/outbound.py` for priming.

If sending fails, check recipient resolution, permissions, and the actual delivery error of the external channel. There is no need to wait for rate limits or conversation depth exceedance.

## Implementation Locations

| Role | Module |
|------|------------|
| Recipient resolution / external delivery to Slack / Chatwork | `core/messaging/outbound.py` |
| Internal DM delivery / activity log recording / depth diagnostic logging | `core/messaging/messenger.py` |
| DM duplicate prevention / Board in-run duplicate prevention | `core/tooling/handler_comms.py` |
| Inbox file wake / single execution / provider backoff | `core/runtime/inbox_rate_limiter.py` |
| Inbox capacity protection overflow | `core/anima/inbox_overflow.py` |
| Prompt injection of recent sends | `core/memory/priming/outbound.py` |
