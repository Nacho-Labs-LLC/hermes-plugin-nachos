// Bounded real installed-host regression. Requires a freshly provisioned disposable PG.
// Never point fixture URLs at a live DB. See docs/installed-discovery.md for the wrapper.
import assert from 'node:assert/strict';
import { randomUUID, createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
import { mkdtemp, mkdir, writeFile, readFile, rm, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const required = name => { assert.ok(process.env[name], `Missing ${name}`); return process.env[name]; };
const serverRoot = required('NACHOS_SERVER_ROOT');
const python = required('NACHOS_INSTALLED_PYTHON');
const output = resolve(required('NACHOS_DISCOVERY_OUTPUT'));
const container = required('NACHOS_DISCOVERY_CONTAINER');
assert.ok(container.startsWith('nachos-discovery-'), 'disposable fixture resource required');
const require = createRequire(join(serverRoot, 'package.json'));
const { Pool } = require('pg');
const { createServer } = await import(join(serverRoot, 'dist/server.js'));
const { RateLimiter } = await import(join(serverRoot, 'dist/rateLimit.js'));
const { hashToken } = await import(join(serverRoot, 'dist/auth.js'));
const owner = new Pool({ connectionString: required('NACHOS_FIXTURE_OWNER_URL') });
const app = new Pool({ connectionString: required('NACHOS_FIXTURE_APP_URL') });
const root = await mkdtemp(join(required('NACHOS_DISCOVERY_HOME_PARENT'), 'homes-'));
const home = join(root, 'profile');
const otherHome = join(root, 'other');
const driver = fileURLToPath(new URL('installed_provider_driver.py', import.meta.url));
const localNames = ['nachos_memory_recall', 'nachos_memory_put', 'nachos_memory_remove', 'nachos_history_search', 'nachos_memory_reconcile'].sort();
const union = [...localNames, 'nachos_remote'].sort();
const checks = [], traces = [], clients = new Set();
const evidence = { started: new Date().toISOString(), checks, traces, python, container, driverPids: [], cleanup: {} };
let server;
const pass = name => { checks.push(name); console.log('PASS ' + name); };
const sql = (text, args) => owner.query(text, args);
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const safeEnv = () => Object.fromEntries(['PATH','HOME','TMPDIR','LANG'].filter(k => process.env[k]).map(k => [k, process.env[k]]));
async function configure(where, url) {
  await writeFile(join(where, 'nachos/config.json'), JSON.stringify(url ? {
    mode: 'remote', remote_url: url, remote_secret_ref: 'FIXTURE_TOKEN',
    remote_fixture_http: true, remote_timeout_s: 5
  } : { mode: 'local', embeddings: 'off', capture: 'off' }), { mode: 0o600 });
}
async function make(where, context = 'primary') {
  const child = spawn(python, [driver], { cwd: root, env: { ...safeEnv(), HERMES_HOME: where, HERMES_ENABLE_PROJECT_PLUGINS: 'false' }, stdio: ['pipe','pipe','pipe'] });
  evidence.driverPids.push(child.pid);
  let stderr = '';
  child.stderr.on('data', data => { stderr += data; });
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  const client = {
    child,
    async rpc(request) {
      child.stdin.write(JSON.stringify({ ...request, home: where }) + '\n');
      let timer;
      try {
        const line = await Promise.race([lines.next(), new Promise((_, reject) => { timer = setTimeout(() => reject(Error('driver RPC timeout: ' + stderr)), 30000); })]);
        assert.ok(!line.done, 'installed host driver exited: ' + stderr);
        return JSON.parse(line.value);
      } finally { clearTimeout(timer); }
    },
    tool: (name, args) => client.rpc({ action: 'tool', name, args }),
    call: (operation, args = {}) => client.tool('nachos_remote', { operation, arguments: args }),
    async close() {
      if (!clients.has(client)) return;
      child.stdin.end();
      await new Promise(resolveExit => {
        if (child.exitCode !== null) return resolveExit();
        const killTimer = setTimeout(() => child.kill('SIGKILL'), 10000);
        child.once('exit', () => { clearTimeout(killTimer); resolveExit(); });
      });
      assert.equal(child.exitCode, 0, stderr);
      clients.delete(client);
    }
  };
  clients.add(client);
  const info = await client.rpc({ action: 'init', context });
  assert.equal(info.ready, true);
  assert.deepEqual(info.routes_before, info.routes_after, 'initialization must not refresh host routes');
  traces.push({ home: where.slice(root.length), context, ...info });
  return client;
}
const item = { key: 'remote-sentinel', title: 'Remote fixture', summary: 'synthetic deployment', category: 'fixture', body: 'SYNTHETIC-REMOTE deploy blue pods' };
try {
  assert.deepEqual((await app.query("SELECT rolsuper,rolbypassrls,(SELECT tableowner=current_user FROM pg_tables WHERE schemaname='public' AND tablename='entries') AS owns FROM pg_roles WHERE rolname=current_user")).rows[0], { rolsuper: false, rolbypassrls: false, owns: false });
  assert.equal((await sql('SELECT count(*)::int AS n FROM principals')).rows[0].n, 0, 'fresh DB required');
  const team = randomUUID(), principal = randomUUID(), peer = randomUUID();
  const token = randomUUID(), peerToken = randomUUID();
  assert.notEqual(token, peerToken);
  await sql("INSERT INTO teams(id,name) VALUES($1,'discovery-fixture')", [team]);
  for (const [id, name, value, where] of [[principal,'discovery-primary',token,home], [peer,'discovery-peer',peerToken,otherHome]]) {
    await sql('INSERT INTO principals(id,name,team_id,token_hash) VALUES($1,$2,$3,$4)', [id,name,team,hashToken(value)]);
    await mkdir(join(where, 'nachos'), { recursive: true, mode: 0o700 });
    await writeFile(join(where, '.env'), `FIXTURE_TOKEN=${value}\n`, { mode: 0o600 });
    await writeFile(join(where, 'config.yaml'), 'memory:\n  provider: nachos\n', { mode: 0o600 });
    await writeFile(join(where, 'USER.md'), 'SYNTHETIC-USER-LOCAL');
    await writeFile(join(where, 'SOUL.md'), 'SYNTHETIC-SOUL-LOCAL');
    assert.equal((await stat(join(where,'.env'))).mode & 0o777, 0o600);
    await configure(where);
  }
  server = createServer({ pool: app, rateLimiter: new RateLimiter(10000,10000) });
  await new Promise(resolveListen => server.listen(0,'127.0.0.1',resolveListen));
  const url = `http://127.0.0.1:${server.address().port}`;
  evidence.httpPort = server.address().port;
  const local = await make(home);
  assert.deepEqual(traces.at(-1).injected.sort(), localNames);
  assert.equal(traces.at(-1).local_service, true);
  assert.equal(traces.at(-1).remote_client, false);
  const put = await local.tool('nachos_memory_put', { title: 'Local sentinel', body: 'SYNTHETIC-LOCAL-ONLY' });
  assert.ok(!put.error, JSON.stringify(put));
  assert.equal((await local.tool('nachos_memory_recall', { key: 'local-sentinel' })).body, 'SYNTHETIC-LOCAL-ONLY');
  assert.match((await local.call('put', item)).error, /Unknown tool: nachos_remote|No memory provider handles tool/);
  await local.close();
  const protectedPaths = ['USER.md','SOUL.md','nachos/memory.db'];
  const before = Object.fromEntries(await Promise.all(protectedPaths.map(async p => [p,digest(await readFile(join(home,p)))])));
  assert.equal((await sql('SELECT count(*)::int AS n FROM entries')).rows[0].n, 0);
  pass('ordinary installed local put/recall, inactive remote fails closed');

  await configure(home, url);
  const remote = await make(home);
  assert.deepEqual(traces.at(-1).injected, ['nachos_remote']);
  assert.equal(traces.at(-1).local_service, false);
  assert.equal(traces.at(-1).remote_client, true);
  const cap = await remote.call('capabilities');
  evidence.discoveryDispatch = cap;
  assert.ok(cap.model, 'STAGE3-INSTALLED-DISCOVERY-01: ' + JSON.stringify({ result: cap, trace: traces.at(-1) }));
  assert.equal(cap.model.id, 'Xenova/all-MiniLM-L6-v2');
  assert.equal(cap.model.dimensions, 384);
  assert.deepEqual(traces.at(-1).schemas_before.sort(), union);
  assert.deepEqual(traces.at(-1).routes_before, union);
  pass('real entry-point/add_provider BEFORE initialize_for_agent/manager dispatch and model capabilities');
  const written = await remote.call('put', item);
  assert.ok(written.entry?.id, JSON.stringify(written));
  const id = written.entry.id;
  assert.equal((await remote.call('get', { id })).entry.body, item.body);
  assert.equal((await remote.call('alias', { key: item.key })).entry.id, id);
  assert.equal((await remote.call('search', { q: 'deployment blue pods' })).results[0].id, id);
  assert.ok((await remote.rpc({ action: 'prefetch', query: 'deployment blue pods' })).recall.includes(id));
  const transient = await remote.call('put', { ...item, key: 'transient-remote' });
  assert.ok(transient.entry?.id, JSON.stringify(transient));
  const transientId = transient.entry.id;
  assert.equal((await remote.call('promote', { id: transientId, visibility: 'common' })).entry.visibility, 'common');
  assert.ok(!(await remote.call('remove', { id: transientId })).error);
  assert.equal((await remote.call('get', { id: transientId })).error, 'http_404');
  const exactRemote = (await sql('SELECT id,updated_at::text AS at,body,visibility FROM entries')).rows;
  for (const name of localNames) assert.equal((await remote.tool(name, { title: 'Do not write', body: 'WRONG-MODE', key: 'local-sentinel' })).error, 'unsupported');
  assert.equal((await sql('SELECT count(*)::int AS n FROM entries')).rows[0].n, 1);
  pass('remote put/get/alias/search/prefetch via manager, all inactive local tools reject without writes');

  for (const context of ['cron','subagent','flush']) {
    const restricted = await make(home, context);
    assert.equal((await restricted.call('get', { id })).entry.id, id);
    for (const [operation, args] of [['put',item], ['multi_put',{ items: [item], start: 0 }], ['remove',{id}], ['promote',{id,visibility:'common'}]]) {
      assert.equal((await restricted.call(operation,args)).error, 'primary_only');
    }
    await restricted.close();
  }
  assert.equal((await remote.call('get',{id})).entry.visibility, 'private');
  assert.deepEqual((await sql('SELECT id,updated_at::text AS at,body,visibility FROM entries')).rows, exactRemote);
  assert.equal(exactRemote.length,1);
  pass('cron/subagent/flush real installed manager reads allowed, all four remote writes primary-only');

  await configure(otherHome, url);
  const other = await make(otherHome);
  assert.equal((await other.call('get', { id })).error, 'http_404');
  assert.equal((await other.call('stats')).counts.readable, '0');
  await other.close();
  await sql('UPDATE principals SET token_hash=$1 WHERE id=$2', [hashToken(randomUUID()), principal]);
  for (const [operation,args] of [['get',{id}], ['alias',{key:item.key}], ['search',{q:'deployment'}], ['list',{}], ['manifest',{}], ['resources',{}], ['stats',{}], ['capabilities',{}]]) {
    assert.equal((await remote.call(operation,args)).error,'http_401');
  }
  const recall = (await remote.rpc({ action:'prefetch', query:'deployment blue pods' })).recall;
  assert.ok(!recall.includes(id) && !recall.includes(item.body));
  assert.deepEqual((await sql('SELECT id,updated_at::text AS at,body,visibility FROM entries')).rows,exactRemote);
  await remote.close();
  pass('distinct synthetic profile auth and revoked token fail fresh manager reads/prefetch without stale disclosure');

  for (const p of protectedPaths) assert.equal(digest(await readFile(join(home,p))),before[p]);
  await configure(home);
  for (const context of ['cron','subagent','flush']) {
    const restricted = await make(home,context);
    assert.equal((await restricted.tool('nachos_memory_recall',{key:'local-sentinel'})).body,'SYNTHETIC-LOCAL-ONLY');
    assert.equal((await restricted.tool('nachos_memory_put',{title:'forbidden',body:'forbidden'})).skipped,'non-primary agent context');
    assert.equal((await restricted.tool('nachos_memory_remove',{key:'local-sentinel'})).skipped,'non-primary agent context');
    await restricted.close();
  }
  const restored = await make(home);
  assert.deepEqual(traces.at(-1).injected.sort(),localNames);
  assert.equal((await restored.tool('nachos_memory_recall',{key:'local-sentinel'})).body,'SYNTHETIC-LOCAL-ONLY');
  assert.match((await restored.call('get',{id})).error,/Unknown tool: nachos_remote/);
  await restored.close();
  assert.deepEqual((await sql('SELECT id,updated_at::text AS at,body,visibility FROM entries')).rows,exactRemote);
  pass('fresh local rollback retains local store, local non-primary guards and remote rows; protected files unchanged');
} catch (error) {
  evidence.failure = String(error.stack || error);
  throw error;
} finally {
  const remaining = [...clients];
  for (const client of remaining) {
    try { await client.close(); } catch (error) { evidence.cleanup.childError = String(error); client.child.kill('SIGKILL'); }
  }
  evidence.cleanup.childrenStopped = remaining.every(c => c.child.exitCode !== null || c.child.signalCode !== null);
  if (server) {
    await new Promise(resolveClose => { server.close(resolveClose); server.closeAllConnections(); });
  }
  evidence.cleanup.httpStopped = !server?.listening;
  await app.end(); await owner.end();
  await rm(root,{recursive:true,force:true});
  evidence.cleanup.homesAbsent = await stat(root).then(() => false, () => true);
  evidence.cleanup.trackedChildren = clients.size;
  evidence.finished = new Date().toISOString();
  await writeFile(join(output,'RESULTS.json'),JSON.stringify(evidence,null,2)+'\n');
  console.log('Owned fixture cleanup: '+JSON.stringify(evidence.cleanup));
}
assert.deepEqual(evidence.cleanup, { childrenStopped: true, httpStopped: true, homesAbsent: true, trackedChildren: 0 });
