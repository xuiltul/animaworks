# Message Quality Protocol

The items to write when you hand work over.

## Four Required Items for Delegation Instructions

Must be included in `delegate_task` or any request message:

| # | Item | Content |
|---|------|------|
| 1 | Task description | What to do (1-2 line summary including background) |
| 2 | Completion criteria | What constitutes completion |
| 3 | Reference information | File path / Issue・PR URL / related materials |
| 4 | Deadline and report destination | By when, and to whom to report |

**Pre-delegation check**: Verify via `list_tasks` that there are no incomplete delegations for the same Issue/PR.
