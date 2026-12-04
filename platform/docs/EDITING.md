# Updating the literature catalog

唯一数据源是 `platform/data/literature.csv`，唯一文献目录位于 Pages 根目录。
MusicGen、RL、Reward 与 AMT 共用搜索、筛选和导出。AMT 是 `domain`，不再单独建目录。
网页由 `platform/templates/catalog.html` 生成，不要手改生成的 HTML/JSON。
`README.md` 保持简短，由人工维护。

## One catalog, domain labels

- **AMT**: audio-to-note transcription, multi-instrument/choral transcription, multipitch estimation and voice assignment. Use `domain=AMT`; `RL` may still be its workstream when the paper studies RL. Beat/genre tools used to evaluate generation keep their actual domain, not AMT.
- Each paper has one row, a stable ID and preserved ratings, attributed comments and links. Validation rejects duplicate IDs/titles across the whole CSV.
- `platform/site/data/literature.json` is the canonical public dataset. `{rl,amt}-literature.json` remain generated compatibility subsets; do not edit them or restore separate source files.
- `/amt/` redirects to the root, retaining query parameters and fragments. New paper links always use `/?paper=<stable-id>`. Legacy `MusicTranscription` filter links are accepted as `AMT`.

## Recommended no-install workflow

1. Open the relevant Zhanh, Other (Felix / Jiahao / colleagues) or Hanyu TXT through the [request guide](../../upd_request/README.md). Existing `rl/` and `amt/` request paths remain topic-based inboxes for the same catalog, not separate datasets.
2. Add papers, method ideas, rating changes or corrections below the marker. Keep each person's rating and judgment attributed.
3. Commit the TXT through GitHub's normal web editor. No GitHub App is required.
4. The maintainer/agent verifies the request, archives the original in the same domain's `done_requests/` with an AWST timestamp and processing receipt, then recreates the blank TXT at the stable path.

Historical root archives stay unchanged. The three old root inboxes remain compatibility entry points; if someone adds text there, route it by subject without deleting it. A new method becomes task code under `music-trans/` or `music-gen/` only when implemented.

Contributors who prefer Git may edit the single source CSV directly and open a pull
request. Pages CMS remains optional for accounts allowed to authorize its GitHub App.

## Field rules

- `domain`: one of `MusicFoundation`, `MusicGen(LLM)`, `MusicGen(Small)`, `MusicGen(Mid)`, `MusicGen(Large)`, `MusicGen`, `MusicEval`, `AMT`, `MIR`, `AudioGen`, `Speech`, `SpeechEnhance`,
  `AudioLLM`, `LLM`, `CV`, `MachineLearning`, `SourceSep`, `Multimodal`, or `Other`.
- `workstream`: one of `Reward`, `RL`, `Reward-n-RL`, `基础知识`, or `Other`. Use `基础知识` for foundational or catch-up reading.
- `other_rating` and `zhanh_rating`: blank or a value such as `4/5` or `4.5/5`; append `*` when the rating is provisional and awaiting reread. `other_rating` replaces the former Felix column; identify its contributor in `other_note`. A missing score stays blank.
- `zhanh_note`, legacy `felix_note`, `other_note`, and `hanyu_note`: independently attributed project judgments. Start shared Other notes with the contributor's name, for example `Felix:` or `Jiahao:`.
- `MusicFoundation` means music-understanding representations (MERT/MuQ), not music generators. `MusicGen(LLM)` means token language models or LM+renderer systems, regardless of size and whether text-pretrained. Non-LM generators use `Small` (<1B), `Mid` (1–3B) or `Large` (>3B) based on a sourced reference configuration. Unknown/ambiguous scopes stay `MusicGen`; company size and product marketing are not evidence.
- `direct_project_value`: one publication-ready sentence on what this source contributes to the project. The website and the Obsidian shared view use this same field. Leave it blank when no such sentence is documented.
- `primary_author`: the verified first author’s name, when available. The table also displays `author_org`, year and venue in the same cell.
- `model_size`: reference version and component-wise parameter count; distinguish main generator, encoder, codec, renderer and trainable adapters. `model_params_b` is an optional positive numerical reference in billions; its scope must match the textual description. A family may have several sizes, so its domain never replaces the component list.
- `generation_speed`: author-reported latency, RTF or explicitly labeled relative speed/NFE; not a locally measured benchmark. `measurement_context` must disclose hardware, duration, sampling/precision/batch where known, component scope, RTF direction and any missing conditions. NFE is not wall-clock speed. Never infer end-to-end timing from renderer-only claims.
- `model_size_url` and `generation_speed_url` are mandatory primary-source links whenever the corresponding quantitative text is filled. Missing/unverified quantities stay blank, not zero. Quantitative fields are retained as legacy source metadata for local reading cards.
- `author_org`: short institution/team names for the first-listed author only; multiple affiliations of that author may be retained. Collective resources use their official team. `author_org_url` links the supporting primary source. Unverified affiliations are marked `待核验`.
- `year`: publication year for a paper, or documented release year for a resource. Undated/inaccessible Web leads may leave it blank; do not substitute the year they were added to this catalog.
- `keywords`: at most three useful terms separated with `；`.
- URL columns: blank or complete `https://` links.
- `github_note`: use `unofficial` only when the linked repository is unofficial.
- `id`: a stable, unique ASCII identifier. Do not change it after publication.
- `obsidian_target`: optional private-vault routing metadata; it is excluded from
  the public JSON used by the site.

## Direct data workflow

GitHub's CSV editor remains available at
[Edit literature data](https://github.com/zhanh-he/RL-paper-reading/edit/main/platform/data/literature.csv).
After a local edit, run from the repository root:

```bash
npm --prefix platform run build
npm --prefix platform run check
```

The workflow rejects unsupported labels, duplicate IDs or titles, malformed URLs,
invalid ratings, and keyword lists longer than three terms. The public site normally
updates within a minute after a successful merge to `main`.

## UI Validation

Run `npm --prefix platform run test:catalog` for catalog and note-preservation checks.
With Playwright and a working dedicated testing browser installed, set
`CATALOG_TEST_BROWSER` to its executable and run `npm --prefix platform run test:catalog:ui`
for desktop/mobile rendering, AMT filtering, exports, request paths and legacy paper redirects. If Playwright
is provided by a shared runtime, set `PLAYWRIGHT_MODULE` to its module path.
`CATALOG_BASE_URL` optionally targets the deployed site instead of an ephemeral local server.
The test uses an isolated temporary profile. Never point it at the user's installed Google Chrome,
personal profile or a browser binary known to crash on this machine. Use the in-app browser when no working test browser is available.
