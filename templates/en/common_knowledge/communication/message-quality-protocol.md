# Message Quality Protocol

Items to write when asking someone to do work.

## The 4 Required Items for Delegation Instructions

Be sure to include them in `delegate_task` or the request message:

| # | Item | Content |
|---|------|------|
| 1 | Work content | What to do (a 1-2 line summary including background) |
| 2 | Completion criteria | What must be done for it to be considered complete |
| 3 | Reference information | File path / Issue・PR URL / related materials |
| 4 | Deadline and reporting destination | By when, and to whom to report |

**Pre-delegation check**: Confirm with `list_tasks` that there is no incomplete delegation for the same Issue/PR.
