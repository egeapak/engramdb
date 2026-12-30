# Extending EngramDB

Each recipe lists which files to touch. Use an existing implementation as the template.

> When you change anything user-facing, also update the relevant pages in `docs/users/`, `docs/agents/`, or `docs/contributors/`.

## Add a new embedding provider

`BurnProvider` (`crates/engram-models/src/embeddings/burn.rs`) is the template.

1. Implement `EmbeddingProvider` in `crates/engram-models/src/embeddings/<name>.rs`. **`model_id()` is persisted to the manifest** — distinct quantization (fp32 vs int8) MUST produce distinct IDs.
2. Add a `ModelSpec` constant and export it from `crates/engram-models/src/embeddings/mod.rs`.
3. Wire the provider string into `provider_specs` in `src/ops/mod.rs`. This is the **single source of truth** the fingerprint check and the resolver both use — don't shortcut it.
4. Add a test in `crates/engram-models/src/embeddings/<name>.rs::tests` and add it to the `ml-models` nextest group.

## Add a new MCP tool (or CLI subcommand)

Existing tools (`create_memory`, `query`) are the template — implement once in `src/ops/`, expose twice.

1. Implement `MyOpParams` / `MyOpResult` and the async function in `src/ops/<name>.rs`. Re-export from `src/ops/mod.rs`.
2. CLI surface: add a `Command::MyOp` variant in `crates/engram-cli/src/app.rs`, a `run_my_op` handler in `crates/engram-cli/src/commands/<name>.rs`, re-export from `commands/mod.rs`, dispatch in `crates/engram-cli/src/lib.rs::run`.
3. MCP surface: add a `#[tool(...)]` method on `EngramDbServer` in `crates/engram-mcp/src/server.rs` with a `MyOpInput` input struct in `crates/engram-mcp/src/server/inputs.rs` (a new tool changes `tool_schemas_are_stable_across_the_split`'s golden: regenerate it with `ENGRAMDB_PIN_REGEN=1`). Resolve the target store (handle the `project` parameter), call `ops::my_op`, serialize the result.
4. Test the op in `src/ops/<name>.rs::tests` and the CLI in `crates/engram-cli/tests/cli/<name>.rs`.

## Add a new memory type variant

1. **`crates/engram-types/src/memory.rs`**:
   - Add the variant to `MemoryType` enum with the `#[serde(rename = "...")]` lowercase form.
   - Update `default_decay` to return the right `Decay` for the new variant.
   - Update `default_epistemic` to map the new variant to its class (fact/observation/decision). The mapping for *existing* variants is frozen — pre-epistemic files must keep parsing to the same classes (see [architecture.md](./architecture.md)).
   - Update `Display`, `FromStr` impls.

2. **`src/ops/parsing.rs`**: extend `parse_memory_type` to accept the new variant string.

3. **`crates/engram-cli/src/output.rs`**: if the variant needs a unique color/glyph for pretty output, wire it in.

4. **Documentation.**
   - `docs/agents/memory-model.md` — add to the types table.
   - `docs/users/cli-reference.md` — update the `add --type` list.

5. **Test** that the round-trip (create → list → get) preserves the new type.

## Add a new config field

1. **`crates/engram-types/src/config.rs`**: add the field with `#[serde(default = "default_my_field")]` and a `fn default_my_field() -> T` returning the default. **Don't use `#[serde(default)]`** with the type's `Default` impl unless the type has the right default — explicit `default_*` functions document the value next to the field.

2. **Validate at deserialization.** If the field has a valid range (e.g. `0..=1.0`), add a custom deserializer or a `validate_*` call in a post-deser hook. Bad configs should fail loading, not at first use.

3. **If the field affects model loading**, decide in `model_demands` (`src/ops/provider_cache.rs`) whether it is part of a model's identity (add it to `ModelKey`), a pool-size demand, or neither. `model_demands` destructures every model section exhaustively, so the build fails until you decide. If the field lives outside `[embeddings]`/`[nli]`/`[rerank]`/`[title]`, also add it to `daemon::ModelSelection`. The test `signature_tracks_model_selection_and_demands` pins the current fields.

4. **Document in `docs/users/configuration.md`** — every section there should match `EngramConfig`.

5. **Default behavior must be backwards-compatible.** Existing `config.toml` files in users' projects don't have your new field. They must continue to work with the default.

## Add a new scoring weight or signal

1. **`src/scoring/composite.rs`**: extend `ScoringContext` with the new input. Extend the formula in `composite_score`.

2. **Decide which scoring mode it affects** — `with_query` / `with_keyword` / `scope_only` / `degraded`, or all of them.

3. **If it's a multiplier**, follow the existing pattern: `multiplier = floor + (1 - floor) * signal`, configurable floor in `[retrieval.scoring]`.

4. **`crates/engram-types/src/config.rs`**: add the weight to `ScoringWeights` or as a top-level field in `ScoringConfig`.

5. **Test the formula in `composite.rs::tests`** with at least: signal=0 (baseline), signal=1 (max), and a midpoint.

## Add a new daemon RPC

1. **`src/daemon/protocol.rs`**:
   - Add the request/response enum variants. Bump `PROTOCOL_VERSION` if the protocol is changing in a backwards-incompatible way.
   - The daemon-mod uses `bincode`-or-similar; check the existing serializer.

2. **`src/daemon/server.rs`**: add the handler. It should call into `src/ops/` or the in-process model providers — don't reinvent.

3. **`src/daemon/remote.rs`**: add the client-side wiring. The remote impl must produce the same trait surface as the local impl (`EmbeddingProvider`, `NliProvider`, `Reranker`).

4. **Test in `src/daemon/tests.rs`.** Pattern: spawn an in-process daemon, connect a client, call the new RPC, assert.

5. **Compatibility.** If you bump `PROTOCOL_VERSION`, the daemon and client must check it on handshake and fall back / error helpfully. **Daemon failures must never break operations** — if the new RPC isn't available on an older daemon, the client should fall back to local-provider behavior.

## Add a new CLI output format

1. **`crates/engram-cli/src/output.rs`**: extend `OutputFormat` enum with the new variant.

2. **Implement the formatting paths** — search the file for places that match on `OutputFormat` and add the new arm.

3. **`crates/engram-cli/src/app.rs`**: extend `--format` to accept the new value (Clap's `value_parser` will pick it up automatically).

4. **Document in `docs/users/cli-reference.md`** under the global flags table.

## Add support for a new hook event

1. **`crates/engram-cli/src/app.rs`**: extend `HookCommand` with the new variant.

2. **`crates/engram-cli/src/commands/hook/`**: add the handler (`events.rs` holds the `process_*` handlers, `mod.rs::execute_hook` dispatches). Read event JSON from stdin (use `serde_json::Value` and `.get("...")` for forward-compat), emit `additionalContext` JSON.

3. **`crates/engram-cli/src/commands/setup.rs`**: update the writer that adds hooks to `settings.json` so the new event is registered when users run `engramdb setup`.

4. **`.claude-plugin/plugin.json`**: add the new hook to the plugin manifest.

5. **Test.** Pipe a fixture event JSON into the new subcommand and assert the output.

## Add a coding harness

An adapter crate and one line in `crates/engram-storage/src/harnesses.rs`: see
[harnesses.md](./harnesses.md).

## Add a graph style

A graph style is one look of the dashboard's graph view. The rules are in [dashboard.md](./dashboard.md), sections [Graph styles](./dashboard.md#graph-styles) and [Surfaces](./dashboard.md#surfaces-svg-and-canvas). Paths below are relative to `crates/engram-dashboard/`.

1. **`web/js/graph/themes/<id>/index.js`**: create the style. It exports, as named exports, `id` (equal to the folder name), `name`, `strings`, `layout`, `drawBackdrop`, `drawNode`, `drawEdge`, `edgeSample` and `legend`. `layout.name` must be a key of `LAYOUTS` in `web/js/graph/layouts.js`. The server computes every layout; a style does not.

2. **`web/js/graph/themes/index.js`**: add the style to `STYLES`.

3. **`web/css/themes/<id>.css`**: write the style's CSS. Put every rule under `[data-graph-style="<id>"]`. Link the file from `web/index.html`.

4. **Wording.** Use the neutral words: graph, memory, relation, scope. Only `themes/grid/` may use other words.

5. **Test.** These tests in `src/tests.rs` must pass: `every_graph_style_exports_the_interface`, `every_graph_style_css_is_linked_and_scoped`, `the_core_frontend_uses_neutral_words`, `every_import_resolves_to_an_embedded_file`. If the style draws on canvas (`renderer = 'canvas'`), `a_canvas_style_exports_every_canvas_hook` must also pass. Then run the browser checks in `bench/browser/checks.mjs` by hand.
