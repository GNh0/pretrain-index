# Licensing pretrain-index

If you add a Muon run to the index, the observation and its example code stay CC0. If you submit a new CLI filter that finds that run, the filter and its tests use MIT. Both changes can go in the same PR.

## Knowledge base · CC0-1.0

The authors dedicate the following original content and data to the public domain under [CC0 1.0 Universal](LICENSES/CC0-1.0.txt), to the extent permitted by law.

- `techniques/`, `recipes/`, `labs/`, `playbooks/`, `open-problems/` and `templates/`, including observations, pseudocode and reference snippets.
- `taxonomy.yaml`, `SOURCES.md`, the documentation and original illustrations.
- The corpus data in the graph, SQLite catalog, JSON and JSONL exports, API and MCP responses, and Hugging Face dataset.

Citation is appreciated and optional. The papers, code and other third-party material we cite keep their own terms.

## New software contributions · MIT

The [MIT license](LICENSE) covers the software changes in [#11](https://github.com/Sudhendra/pretrain-index/pull/11) and new software contributed under this policy. This includes changes to the engine, CLI, API, MCP server, web app, scripts, tests, build configuration and CI. For example, the validator in `src/schema.ts` is software and the taxonomy it reads is data.

Include the MIT copyright and permission notice when distributing copies or substantial portions of MIT-covered software, including compiled copies. The npm package contains material under both terms (`MIT AND CC0-1.0`). Each part keeps its own terms.

## Earlier contributions

The last commit on `main` before the split was [`23fe927`](https://github.com/Sudhendra/pretrain-index/blob/23fe9274e092805314d30df518f159f8193ebe71/LICENSE). Everything published under CC0 through that commit, including software, stays available under CC0 even when carried into a newer file or release. A later MIT edit only covers the new work.

For earlier code and tests, each additional MIT grant covers only the contributions named by the author, to the extent they hold those rights. The grants recorded at the split were [#1](https://github.com/Sudhendra/pretrain-index/pull/11#issuecomment-8014702808), [#2](https://github.com/Sudhendra/pretrain-index/pull/11#issuecomment-8014507979) and [#5](https://github.com/Sudhendra/pretrain-index/pull/11#issuecomment-8022750259).

The original contributions in [#9](https://github.com/Sudhendra/pretrain-index/pull/9), [#10](https://github.com/Sudhendra/pretrain-index/pull/10), [#12](https://github.com/Sudhendra/pretrain-index/pull/12), [#13](https://github.com/Sudhendra/pretrain-index/pull/13), [#14](https://github.com/Sudhendra/pretrain-index/pull/14) and [#16](https://github.com/Sudhendra/pretrain-index/pull/16) remain under CC0. Authors can grant additional MIT permission for specific PRs in [#11](https://github.com/Sudhendra/pretrain-index/pull/11) at any time.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how this applies to a PR.
