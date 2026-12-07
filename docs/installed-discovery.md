# Installed Hermes discovery compatibility

Hermes may call `get_tool_schemas()` **before** initialization: the installed
`MemoryManager.add_provider()` snapshots dispatch routes, while agent startup
calls `initialize_for_agent()` only after registration. Later tool injection
uses `get_all_tool_schemas()` again. The official provider guide's manager test
example uses this same registration-before-initialization order (even though
its lifecycle table describes schema inspection after initialization).

Nachos therefore advertises the union of its five local tool names and
`nachos_remote` on an uninitialized instance. This step does not resolve a home,
read config or credentials, open a store, construct a remote client, or perform
network work. `initialize()` still binds the explicit profile home and selects
the mode; subsequent schemas expose **only** that initialized mode. No private
Hermes route map is modified. No host API is added or assumed.

The union reserves dispatch routes, not permission to use the inactive mode.
Local mode rejects `nachos_remote` as an unknown tool. Remote mode rejects all
local tool names as unsupported. This deliberately preserves the existing
fail-closed handler behavior; local/remote primary-only write guards and fresh
server authorization are unchanged. Construct a fresh instance for each agent
and mode change; initialized instances are not rebindable profile switches.

## Permanent real installed-wheel regression

`tests/installed_discovery.mjs` owns a finite server and synthetic profile homes
on a **fresh disposable** PostgreSQL+pgvector resource. It invokes
`tests/installed_provider_driver.py` using an isolated Python environment with
the actual built wheel installed, plus the actual installed Hermes modules and
dependencies. It never imports the provider from the checkout. Entry-point
lookup/load, `add_provider`, `initialize_for_agent` and manager tool dispatch run
in ordinary host order. Schema inspection has traps for config/credential/
client/store/network work. Driver responses record schemas, frozen routes,
mode-specific injected tools, installed version, entry point and package path.

Required environment for the Node runner (no defaults to live resources):

- `NACHOS_SERVER_ROOT`: compiled reviewed server package with dependencies.
- `NACHOS_INSTALLED_PYTHON`: isolated wheel environment's Python with Hermes host
  modules/dependencies available (not an active profile installation).
- `NACHOS_DISCOVERY_OUTPUT`: existing evidence directory for `RESULTS.json`.
- `NACHOS_DISCOVERY_HOME_PARENT`: newly allocated owned temporary directory;
  the wrapper removes it in `finally` even if a hard deadline kills the runner.
- `NACHOS_DISCOVERY_CONTAINER`: unique `nachos-discovery-*` disposable resource
  name, provisioned by the owning wrapper; the prefix alone is not a sandbox.
- `NACHOS_FIXTURE_OWNER_URL`: newly generated disposable owner DB connection.
- `NACHOS_FIXTURE_APP_URL`: same fresh DB, nonowner, nonsuperuser, non-BYPASSRLS
  application role, with the reviewed schema and grants applied.

Run `node tests/installed_discovery.mjs` under the supported server Node runtime.
The owning wrapper must always remove and verify absence of its exact PG
container and SSH forward; the runner cleans/verifies its own homes, driver
children and HTTP listener. No inherited provider credentials are passed to
fixture children. The test creates two distinct synthetic principals/tokens,
protected `.env` files, config and local stores. Do not point the wrapper at any
live DB/home, copy credentials, or install into the running Hermes environment.

This finite test checks installed local put/recall and local→remote→fresh local
rollback, actual model capabilities/remote CRUD and recall, inactive-mode
rejection, cron/subagent/flush write guards, distinct-profile auth, token
revocation with fresh reads and no stale recall, and owned runtime cleanup.
It does **not** accept the full multi-profile Stage3 fixture import, separately
restored DB, migration/restore rollback, canary, hosted CI or live deployment.
Keep the original real-host RED and the failing built wheel as negative controls.

The company-brain build package's `installed-discovery/run.py` is the finite
resource owner, extracted from the Stage3 resource pattern without editing its
pilot/import/restore code. `prepare.py red|green` builds/installs only dedicated
fixture environments and verifies wheel bytes; `run.py red|green` invokes this
permanent test. See that package's `HANDOFF.md` for exact paths, pins, artifact
hashes, runnable commands, actual outcomes and remaining holds.

Official references inspected:
- https://hermes-agent.nousresearch.com/docs/developer-guide/memory-provider-plugin
- https://hermes-agent.nousresearch.com/docs/user-guide/features/memory-providers

The docs warn not to pip-inject into a PM-managed active Hermes environment.
These tests install only to an isolated owner-managed fixture environment.
