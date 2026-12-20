# Data management plan · notice 1

**Owner** — Sushmoy Nandi. Check the current [public notice](privacy_notice.md) against production settings before each release. Keep account details, receipts, links, exports and completed reviews outside source control.

## Inventory and access

- Vercel serves FastAPI. Neon holds pseudonymous registrations, invitation digests, group and order, consent choices, receipts, completed trial logs, quality flags and predicted and observed results. Completed plays from this form include the notice version and chosen language. Older records may lack both. A common-link registration records timing-v2 agreement even without a finished play.
- Use separate writer, dashboard reader and trainer credentials. Limit password access to the study team. Restrict exports to the minimum fields and authorized devices. Keep exports encrypted, log their location privately and remove copies by the source expiry date or earlier on deletion. Avoid exports where possible.
- The trainer consumes eligible features and outcomes. Pending evaluation records remain hidden from routine session views. Retain aggregate decisions and version metadata for reproducibility. Review any onward sharing for small groups or rare timing patterns.
- Confirm hosting regions, provider terms, connection logs, backup lifetimes, access lists, transfer arrangements and the applicable basis for processing. Record decisions in the private review copy before collecting data.

## Retention and requests

Daily cleanup is scheduled at 04:00 UTC. Check it completes. Sessions expire after 90 days. Common cookies and invitations last up to 90 days. Mappings may remain until linked sessions expire. Optional UI responses expire 90 days after the first response or on registration deletion. Check for stale exports and failed jobs. Document separate provider retention and how to reapply deletions after a restore.

1. Prefer self-service in the original browser or private invitation. Withdrawing model permission excludes linked sessions from future model use and retires affected versions. Study reports remain. Leaving deletes registration, linked sessions and optional responses. Aggregate registration counts remain.
2. For lost access, the participant contacts the inviter privately. Relay only the request and receipt if available to the owner. Never solicit a cookie, password or private invitation. Confirm ownership and requested scope privately before making changes. Avoid confirming the existence of another person's records. Escalate ambiguous matches to the owner.
3. Follow the [owner procedures](../../pilot/README.md) to withdraw or delete the verified records. Check linked data, eligibility, model retirement, exports and duplicate copies. Record the date, scope, outcome and outstanding backup limits privately. Reply through the inviter. Prior predictions, aggregate results and downloaded participant copies cannot be recalled.
4. At study close, pause recruitment, check outstanding requests, expire remaining records on schedule and document deletion checks. If access is compromised, pause recruitment, restrict access, rotate affected secrets and assess notification obligations with the responsible reviewer.
