[한국어](README.md) | **English**

# AI Music Scout — Evidence-Grounded Music Retrieval

[Portfolio](https://jun5007.github.io/) · [GitHub profile](https://github.com/jun5007)

**Individual project · Information retrieval · LLM · metadata engineering · FastAPI**

AI Music Scout explores how natural-language music preferences can be translated into a metadata search and checked against verifiable evidence. It is a research prototype, not a deployed recommendation service. The original project built a large metadata catalog and tested a smaller semantic-search pilot; the public export contains a synthetic demonstration only.

## At a glance

| Component | Implementation |
|---|---|
| Catalog | 659,788 source records, 414,737 unique tracks; 708 items with conflicting statuses excluded from normal search, leaving 414,029 |
| Semantic search | `multilingual-e5-small`, 5,000 tracks, title and tags, 384-dimensional vectors |
| LLM | Qwen3-4B for structured preferences and grounded explanation |
| Validation | Python checks IDs, exclusion conditions, tag evidence, ranking and fallback behavior |
| UI | FastAPI/Jinja2, SQLite, responsive search and recommendation screens |
| Public demo | 60 synthetic tracks; rules/mock fallback when private data and models are absent |

## Architecture

```mermaid
flowchart LR
  A["Natural-language preferences"] --> B["Qwen3<br/>structured preferences"]
  A -.->|model unavailable| R["Rule-based parser"]
  B --> C["multilingual-E5<br/>metadata retrieval"]
  C --> D["Python<br/>ID and evidence validation"]
  R --> D
  S["SQLite catalog"] --> D
  D --> E["Grounded explanation<br/>or safe fallback"]
  E --> F["FastAPI web UI"]
```

The LLM assists with preference interpretation and explanation; Python verifies the actual IDs, exclusions and evidence. Charts, blind battle, AI mentor, Dance Studio and VLM input contracts are pilots, not completed audio or video analysis features.

## Historical experiments

These are documented measurements from the original private-data environment, not new measurements of the public export.

| Experiment | Result | Limit |
|---|---|---|
| E5 embedding | 5,000 tracks, 326.476 s, 15.315 tracks/s | One Windows CPU run |
| Search comparison | 30 identical queries; keyword median 73.903 ms, E5 median 128.032 ms | No human relevance labels |
| GPU recommendation | Qwen3-4B + E5; 3 scenarios, 18 tracks, roughly 2.12–8.31 s | Not controlled repeated trials |
| Rule validation | Required 8/8, detailed 34/34, synthetic ranking 5/5 | GPU quality after changes unverified |
| Original regression suite | 161 passed | Includes tests dependent on private data |

Top-5 overlap of 1.33% shows that the search methods differ, not that one is more accurate. Human-rated relevance and recommendation quality (including Precision@5 and nDCG@5), full-catalog embedding, and production-scale performance remain unverified. See the [experiment record](docs/EXPERIMENT_RESULTS.md) (Korean).

## Run the public demo

Python 3.13. From a clean copy of the repository root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/create_demo_fixture.py
python scripts/run_demo.py
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/create_demo_fixture.py
python scripts/run_demo.py
```

Open `http://127.0.0.1:8000`. The public demo uses 60 fabricated metadata entries and does not download external music or model weights. Generated demo data remain local.

```bash
python -m pytest tests/test_public_demo.py -q
```

The [public demo CI](https://github.com/jun5007/ai-music-scout/actions/runs/52058827103) recorded one passing smoke test; it does not reproduce the original 161-test suite. Some historical tests require private catalog data and embeddings.

![Synthetic 60-track demo screen](docs/assets/synthetic-demo-search.png)

## Connecting private data and models

Documented local configuration names: `AI_MUSIC_SCOUT_DB`, `AI_MUSIC_SCOUT_SEARCH_DB`, `AI_MUSIC_SCOUT_SEMANTIC_DIR`, `AI_MUSIC_SCOUT_LLM_BASE_URL`. Set real values in local environment variables or a local `.env`; do not commit data, embeddings, model weights, or secrets.

## Contribution and reuse

This is an individual project. Codex was used for development; Claude was used to fix installation issues and organize the public export. The source code is licensed under [MIT](LICENSE). Third-party metadata, music, models and libraries have separate terms. Original metadata, audio, lyrics, model weights, embeddings and school-server settings are not redistributed. No permission to reuse the original catalog has been established.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) (Korean)
- [Experiment results](docs/EXPERIMENT_RESULTS.md) (Korean)
- [Project status](docs/PROJECT_STATUS.md) (Korean)
- [Retrospective](docs/PROJECT_RETROSPECTIVE.md) (Korean)
- [Reproducibility and public scope](docs/REPRODUCIBILITY.md) (Korean)

This project demonstrates metadata processing, retrieval and validation design; it does not establish real-world recommendation quality or a deployed service.

### Public catalog regression checks

Run `python -m unittest discover -s tests -p test_public_catalog.py -v` for eight synthetic catalog regression checks. On January 1, 2027, two genre-search cases failed on the original implementation without the optional search index; all eight passed locally after adding a normalized catalog-tag fallback. CI is configured to run these alongside the existing web smoke test. This does not measure live recommendation quality, original-scale data, or GPU inference. The runnable root `app/` was changed; `LLMfinal/` is retained as a historical archive.

[실행 경로 및 보존 구조 / Repository layout](REPOSITORY_LAYOUT.md)

### Synthetic ranking audit (2027-01-01)
Deduplicate candidate song IDs and discard nonfinite scores before deterministic reranking. With 60 synthetic items, six predefined tag queries and equal similarity scores (0.5), catalog-order baseline vs metadata reranking yielded Precision@5 0.167 vs 0.400, Recall@5 0.083 vs 0.200, nDCG@5 0.167 vs 0.553 and 3 vs 0 excluded-tag hits. Five new tests passed. Run `python scripts/evaluate_public_ranking.py`. This tests synthetic rule behavior only, not E5, Qwen, the full catalog or real-user satisfaction.
