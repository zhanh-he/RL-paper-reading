# Published sites

`index.html` is the single literature catalog at the existing GitHub Pages root, generated from `platform/templates/catalog.html` and `platform/data/literature.csv`. AMT is a domain filter, not a separate catalog. `amt/index.html` is generated from `platform/templates/amt-redirect.html` and preserves legacy paper links and filters. Run `platform/scripts/sync-catalog.mjs` through the normal build. `data/literature.json` is canonical; the RL/AMT JSON subsets are read-only compatibility outputs. Experiment pages, including `amt/demos/`, keep their existing paths.

Verified experiment demos go under [demos](demos/README.md). A cross-experiment `overview/` website is deferred until comparable, publishable results exist. Until then, the repository README is the overview; no empty result pages or invented numbers are published.
