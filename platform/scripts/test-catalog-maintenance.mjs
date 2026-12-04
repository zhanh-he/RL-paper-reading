import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import test from "node:test";
import vm from "node:vm";
import { CATALOG, loadCatalog, parseCsv, renderCatalogPage, renderLegacyAmtPage } from "./sync-catalog.mjs";
import { catalogTable, replaceSection, sharedSection, updateFrontmatter } from "./sync-obsidian.mjs";

const records = loadCatalog();
const record = records[0];
const start = "<!-- shared-catalog:start -->";
const end = "<!-- shared-catalog:end -->";

test("CSV parsing retains quoted commas, multiline cells and escaped quotes", () => {
  assert.deepEqual(parseCsv('a,b\n"x,y","say ""yes""\nnext"\n'), [["a", "b"], ["x,y", 'say "yes"\nnext']]);
});

test("shared blocks preserve private prose and are idempotent", () => {
  const input = "---\ntitle: Example\nimportance: 4.5\n---\n\n# Example\n\nMy original research reasoning.\n";
  const block = sharedSection(record);
  const next = updateFrontmatter(replaceSection(input, block), record);
  assert(next.includes("My original research reasoning."));
  assert(next.includes("importance: 4.5"));
  assert.equal(updateFrontmatter(replaceSection(next, block), record), next);
});

test("malformed/duplicate markers fail rather than overwrite", () => {
  assert.throws(() => replaceSection(start + "bad", "next"), /Malformed/);
  assert.throws(() => replaceSection(start + end + start + end, "next"), /Duplicate/);
});

test("unchanged metadata can retain its sync receipt date", () => {
  const date = "2026-09-01";
  const input = "---\ntitle: Example\n---\n\n# Example\n";
  const next = updateFrontmatter(replaceSection(input, sharedSection(record, date)), record, date);
  assert(next.includes('catalog_synced: "2026-09-01"'));
  assert(next.includes("> 2026-09-01 同步自 GitHub"));
  assert.equal(updateFrontmatter(replaceSection(next, sharedSection(record, date)), record, date), next);
});

test("current table contains exactly one linked row per stable ID", () => {
  const table = catalogTable(records);
  assert.equal(table.split("\n").length, records.length + 2);
  assert.equal(new Set(records.map((r) => r.obsidian_target)).size, records.length);
  // Only vault paths must stay flat; legitimate publisher URLs may contain /articles/.
  assert(!/\[\[[^\]]*\/articles\//.test(table));
  for (const r of records) assert(table.includes(`${r.obsidian_target}\\|`));
});

test("Obsidian tables group the reference fields and show only the shared sentence", () => {
  const example = {
    ...record,
    title: "Example Paper",
    author_org: "Example Institute",
    author_org_url: "https://example.org/institute",
    primary_author: "Author Name",
    year: "2026",
    venue: "arXiv",
    keywords: "first term；second term",
    paper_url: "https://example.org/paper",
    model_size: "model size only on the card",
    zhanh_note: "existing attributed judgment",
    direct_project_value: "Use the paper for foundational reading."
  };
  const table = catalogTable([example], "huawei-rl/literature");
  assert.match(table, /^\| Literature \| Domain \/ Workstream \| Authors \/ Year \/ Venue \| Other \| Zhanh \| Direct Project Value \|/);
  assert(table.includes(`**[[huawei-rl/literature/${example.obsidian_target}\\|Example Paper]]**<br><span style="color:`));
  assert(table.includes("first term；second term</span><br>[Paper](https://example.org/paper)"));
  assert(table.includes("Author Name<br>[Example Institute](https://example.org/institute)<br>2026 · arXiv"));
  assert(table.includes(example.direct_project_value));
  assert(!table.includes(example.model_size));
  assert(!table.includes(example.zhanh_note));
  const card = sharedSection(example);
  assert(card.includes(`### Direct Project Value\n\n${example.direct_project_value}`));
  assert(card.includes(example.model_size));
  assert(card.includes(example.zhanh_note));
  const properties = updateFrontmatter("---\ntitle: Example\n---\n", example);
  assert(properties.includes(`catalog_direct_project_value: "${example.direct_project_value}"`));
  const empty = { ...example, direct_project_value: "" };
  assert(!sharedSection(empty).includes("### Direct Project Value"));
  assert(!updateFrontmatter(properties, empty).includes("catalog_direct_project_value"));
  assert(!catalogTable([empty]).includes(example.zhanh_note));
});

test("understanding foundations, not generators; no ungrounded quantities", () => {
  assert(records.filter((r) => r.domain === "MusicFoundation").every((r) => /MERT|MuQ:/.test(r.title)));
  for (const r of records) {
    if (r.model_size) assert(r.model_size_url);
    if (r.generation_speed) assert(r.generation_speed_url && r.measurement_context);
    if (r.model_params_b) assert(Number(r.model_params_b) > 0);
  }
});

test("published JSON cannot reveal vault routing", () => {
  const json = JSON.parse(fs.readFileSync(new URL("../site/data/literature.json", import.meta.url), "utf8"));
  assert.equal(json.length, records.length);
  assert(json.every((r) => !Object.hasOwn(r, "obsidian_target")));
});

test("one source owns all records; legacy maintenance scopes remain disjoint", () => {
  const byId = new Map(records.map(record => [record.id, record]));
  assert.equal(byId.size, records.length);
  assert.equal(loadCatalog("rl").length + loadCatalog("amt").length, records.length);
  assert(loadCatalog("amt").every(record => record.domain === "AMT"));
  assert(loadCatalog("rl").every(record => record.domain !== "AMT"));
  assert(!fs.existsSync(new URL("../data/rl/literature.csv", import.meta.url)));
  assert(!fs.existsSync(new URL("../data/amt/literature.csv", import.meta.url)));
  assert.throws(() => loadCatalog("unknown"), /Unknown catalog/);
});

test("the root is the only catalog; old JSON subsets and request URLs remain usable", () => {
  const html = renderCatalogPage();
  assert.equal(fs.readFileSync(new URL("../site/index.html", import.meta.url), "utf8"), html);
  assert(html.includes(`<h1 id="catalog-title">${CATALOG.title}</h1>`));
  assert(html.includes("./assets/app.js"));
  assert(html.includes("main/upd_request/README.md"));
  assert(html.includes('href="./musicgen/">MusicGen Live</a>'));
  assert(html.includes('href="./demos/">Music-RL Live</a>'));
  assert(html.includes('href="./amt/demos/">AMT Live</a>'));
  assert(!html.includes('href="./amt/"'));
  assert(!html.includes("{{"));
  const app = fs.readFileSync(new URL("../site/assets/app.js", import.meta.url), "utf8");
  assert(app.includes('new URL("data/literature.json", SITE_ROOT)'));
  assert(!app.includes("window.location.replace"));
  for (const id of ["rl", "amt"]) {
    const json = JSON.parse(fs.readFileSync(new URL(`../site/data/${id}-literature.json`, import.meta.url), "utf8"));
    assert.deepEqual(json.map(record => record.id), loadCatalog(id).map(record => record.id));
    assert(json.every(record => record.catalog === id && !Object.hasOwn(record, "obsidian_target")));
    for (const person of ["zhanh", "other", "hanyu"]) {
      const request = fs.readFileSync(new URL(`../../upd_request/${id}/Update_request_${person}.txt`, import.meta.url), "utf8");
      assert(request.startsWith(`Catalog: ${id.toUpperCase()}`));
    }
  }
  const amt = loadCatalog("amt")[0];
  assert(sharedSection(amt).includes(`/RL-paper-reading/?paper=${encodeURIComponent(amt.id)}`));
});

test("legacy AMT redirects preserve paper IDs, filters, fragments and the Pages prefix", () => {
  const html = renderLegacyAmtPage();
  assert.equal(fs.readFileSync(new URL("../site/amt/index.html", import.meta.url), "utf8"), html);
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  for (const prefix of ["/", "/RL-paper-reading/"]) {
    for (const query of ["", "?search=SheetSage&sort=year&dir=desc", "?paper=2026-arXiv-SheetSage2", "?domain=MusicTranscription&exclude=MusicTranscription"]) {
      const source = new URL(`https://example.org${prefix}amt/${query}#details`);
      let redirected;
      vm.runInNewContext(script, { URL, window: { location: {
        href: source.href, search: source.search, hash: source.hash,
        replace: value => { redirected = new URL(value); }
      } } });
      assert.equal(redirected.pathname, prefix);
      assert.equal(redirected.hash, "#details");
      for (const [key, value] of source.searchParams) assert.equal(redirected.searchParams.get(key), value);
      if (!source.searchParams.has("domain") && !source.searchParams.has("paper")) {
        assert.equal(redirected.searchParams.get("domain"), "AMT");
      }
    }
  }
});

test("the unified source rejects duplicate IDs and titles across domains", t => {
  const source = fs.mkdtempSync(path.join(os.tmpdir(), "catalog-duplicate-test-"));
  t.after(() => fs.rmSync(source, { recursive: true, force: true }));
  const rows = parseCsv(fs.readFileSync(new URL("../data/literature.csv", import.meta.url), "utf8"));
  const duplicate = [...rows[1]];
  duplicate[rows[0].indexOf("domain")] = "AMT";
  rows.push(duplicate);
  fs.writeFileSync(path.join(source, "literature.csv"), rows.map(row => row.map(value => `"${value.replaceAll('"', '""')}"`).join(",")).join("\n") + "\n");
  assert.throws(() => loadCatalog(undefined, source), /duplicate id/);
  assert.throws(() => loadCatalog("amt", source), /duplicate title/);
});

test("Music-RL keeps its replay route and links to the independent MusicGen page", () => {
  const replay = fs.readFileSync(new URL("../site/demos/index.html", import.meta.url), "utf8");
  assert(replay.includes("<title>Music-RL Live | RL Learning</title>"));
  assert(replay.includes("<strong>Music-RL Live</strong>"));
  assert(replay.includes("<h1>Music-RL Live</h1>"));
  assert(replay.includes('href="../musicgen/"'));
  const amt = fs.readFileSync(new URL("../site/amt/demos/index.html", import.meta.url), "utf8");
  assert(amt.includes('href="../../musicgen/">MusicGen Live</a>'));
  assert(amt.includes('href="../../demos/">Music-RL Live</a>'));
  assert(amt.includes('href="../../demos/#choral"'));
});

test("Obsidian sync scopes AMT independently and keeps private prose with two indexes", t => {
  const vault = fs.mkdtempSync(path.join(os.tmpdir(), "catalog-vault-test-"));
  t.after(() => fs.rmSync(vault, { recursive: true, force: true }));
  const project = path.join(vault, "30-projects/huawei-rl");
  const literature = path.join(project, "1 Literature");
  fs.mkdirSync(literature, { recursive: true });
  fs.writeFileSync(path.join(project, "AGENTS.md"), "Test fixture rules\n");
  const rlIndex = path.join(literature, "Huawei RL 文献目录.md");
  const original = `# RL index\n\nPrivate research prose stays.\n\n${start}\nold table\n${end}\n`;
  fs.writeFileSync(rlIndex, original);
  const run = (...args) => spawnSync(process.execPath, [fileURLToPath(new URL("./sync-obsidian.mjs", import.meta.url)), "--vault", vault, "--date", "2026-10-22", ...args], { encoding: "utf8" });
  let result = run("--catalog", "amt", "--write");
  assert.equal(result.status, 0, result.stderr);
  assert.equal(fs.readFileSync(rlIndex, "utf8"), original);
  const amtIndex = fs.readFileSync(path.join(literature, "AMT 文献目录.md"), "utf8");
  for (const record of loadCatalog("amt")) assert(amtIndex.includes(record.title));
  assert(!amtIndex.includes(loadCatalog("rl")[0].title));
  result = run("--write");
  assert.equal(result.status, 0, result.stderr);
  assert(fs.readFileSync(rlIndex, "utf8").includes("Private research prose stays."));
  assert(!fs.readFileSync(rlIndex, "utf8").includes(loadCatalog("amt")[0].title));
  result = run();
  assert.equal(result.status, 0, result.stderr || result.stdout);
  assert.equal(JSON.parse(result.stdout).changes, 0);
});

test("Obsidian sync routes the flat vault and rejects mixed layouts before writing", t => {
  const vault = fs.mkdtempSync(path.join(os.tmpdir(), "catalog-flat-vault-test-"));
  t.after(() => fs.rmSync(vault, { recursive: true, force: true }));
  const rl = path.join(vault, "huawei-rl/literature");
  const amt = path.join(vault, "self-choral-transcription/literature");
  fs.mkdirSync(rl, { recursive: true });
  fs.mkdirSync(amt, { recursive: true });
  fs.writeFileSync(path.join(vault, "AGENTS.md"), "Test fixture rules\n");
  const rlFirst = loadCatalog("rl")[0];
  const amtFirst = loadCatalog("amt")[0];
  const rlCard = path.join(rl, `${rlFirst.obsidian_target}.md`);
  const original = "---\ntitle: Example\n---\n\n# Example\n\nPrivate research prose stays.\n";
  fs.writeFileSync(rlCard, original);
  const run = (...args) => spawnSync(process.execPath, [fileURLToPath(new URL("./sync-obsidian.mjs", import.meta.url)), "--vault", vault, "--date", "2026-11-23", ...args], { encoding: "utf8" });

  let result = run("--catalog", "amt", "--write", "--source-dir", fileURLToPath(new URL("../data", import.meta.url)));
  assert.equal(result.status, 0, result.stderr);
  assert.equal(fs.readFileSync(rlCard, "utf8"), original);
  const amtIndex = fs.readFileSync(path.join(amt, "AMT 文献目录.md"), "utf8");
  assert(amtIndex.includes(`[[self-choral-transcription/literature/${amtFirst.obsidian_target}\\|`));
  const amtCard = fs.readFileSync(path.join(amt, `${amtFirst.obsidian_target}.md`), "utf8");
  assert(amtCard.includes("project: self-choral-transcription"));
  assert(amtCard.includes("[[self-choral-transcription/literature/AMT 文献目录|文献目录]]"));

  const legacy = path.join(vault, "30-projects/huawei-rl/1 Literature");
  fs.mkdirSync(legacy, { recursive: true });
  result = run("--write");
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /Mixed legacy and flat vault layouts/);
  assert.equal(fs.readFileSync(rlCard, "utf8"), original);
  fs.rmSync(legacy, { recursive: true });
  result = run("--write");
  assert.equal(result.status, 0, result.stderr);
  const rlIndex = fs.readFileSync(path.join(rl, "Huawei RL 文献目录.md"), "utf8");
  assert(rlIndex.includes(`[[huawei-rl/literature/${rlFirst.obsidian_target}\\|`));
  assert(fs.readFileSync(rlCard, "utf8").includes("Private research prose stays."));
  result = run();
  assert.equal(result.status, 0, result.stderr || result.stdout);
  assert.equal(JSON.parse(result.stdout).changes, 0);
});
