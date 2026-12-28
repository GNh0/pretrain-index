## What Does This PR Add or Change?

- [ ] New technique (`techniques/<category>/<id>.md`) — meets the Inclusion Bar in `CONTRIBUTING.md`
- [ ] New empirical observation appended to `observations[]` (positive, neutral, mixed, or **negative / failed scale transfer**)
- [ ] Frontier lab update or model sub-dossier (`labs/<lab-id>/README.md` or `labs/<lab-id>/models/<slug>.md`)
- [ ] Composed recipe (`recipes/<id>.md`), playbook (`playbooks/<id>.md`), or open problem (`open-problems/<id>.md`)
- [ ] Engine / CLI / MCP / UI / CI improvement

## Evidence, Accuracy & CI Checklist

- [ ] I can contribute my changes under the [project terms](https://github.com/Sudhendra/pretrain-index/blob/main/LICENSING.md) and agree to MIT for software and CC0-1.0 for content, as applicable.
- [ ] Checked for duplicates with `npm run cli -- search "<keywords>"` (prefer appending to `observations[]` over adding overlapping technique files)
- [ ] Clean-room original prose & pseudocode (`CC0-1.0`; zero copy-pasted paper text, NDA material, or unverified rumors)
- [ ] Every metric in `observations[]` cites a live primary `source_url` and exact `locator` (`Table`, `Section`, `Fig.`, `PR`, or public run log); `T1_replicated_ablation` reflects independent/multi-source replication
- [ ] Closed-lab updates keep explicit **Disclosure Boundaries** and update `last_verified` where appropriate; fragile non-arXiv blogs include an optional `archive_url` when available
- [ ] Typed lite-graph `edges` have zero reverse-chronology `evolved_from`/`requires`, symmetric `conflicts_with`, and unique `aliases`
- [ ] Verified locally: `npm run check && npm test && npm run lint:python` (and `npm run verify:sources -- --strict-titles --files "<changed files>"`)
