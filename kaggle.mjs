import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const token = fs.readFileSync('kaggle_key.txt', 'utf8').trim();
let sequence = 0;
let session;
async function rpc(method, params) {
  const response = await fetch('https://www.kaggle.com/mcp', {
    method: 'POST',
    headers: {Authorization: `Bearer ${token}`, Accept: 'application/json, text/event-stream',
      'Content-Type': 'application/json', ...(session ? {'Mcp-Session-Id': session} : {})},
    body: JSON.stringify({jsonrpc: '2.0', id: ++sequence, method, params}),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`MCP HTTP ${response.status}`);
  session = response.headers.get('Mcp-Session-Id') ?? session;
  const raw = await response.text();
  const payload = raw.startsWith('event:') || raw.startsWith('data:')
    ? JSON.parse(raw.split('\n').find(line => line.startsWith('data:')).slice(5)) : JSON.parse(raw);
  if (payload.error) throw new Error(JSON.stringify(payload.error));
  return payload.result;
}
const [command, argument] = process.argv.slice(2);
if (command !== 'validate')
  await rpc('initialize', {protocolVersion: '2025-03-26', capabilities: {}, clientInfo: {name: 'fraud-modeling', version: '1.0'}});
const models = ['linear', 'xgb_shallow', 'xgb_deep', 'catboost', 'blend'];
const notebook = {userName: 'abishpius', kernelSlug: 'credit-fraud-round-1-baselines'};
async function call(name, request) {
  return unpack(await rpc('tools/call', {name, arguments: {request}}));
}
function validateSubmissions() {
  const expected = fs.readFileSync('data/sample_submission.csv', 'utf8').trim().split(/\r?\n/)
    .slice(1).map(line => line.split(',')[0]);
  const hashes = new Set();
  for (const name of models) {
    const text = fs.readFileSync(`artifacts/submission_${name}.csv`, 'utf8');
    const lines = text.trim().split(/\r?\n/);
    if (lines.shift() !== 'id,is_fraud' || lines.length !== expected.length) throw new Error(`Invalid shape: ${name}`);
    let minimum = 1, maximum = 0;
    lines.forEach((line, i) => {
      const [id, probability, extra] = line.split(',');
      const value = Number(probability);
      if (id !== expected[i] || extra !== undefined || !probability || !Number.isFinite(value) || value < 0 || value > 1)
        throw new Error(`Invalid submission: ${name} row ${i}`);
      minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
    });
    if (minimum === maximum) throw new Error(`Constant predictions: ${name}`);
    const hash = crypto.createHash('sha256').update(text).digest('hex');
    if (hashes.has(hash)) throw new Error(`Duplicate predictions: ${name}`);
    hashes.add(hash);
    console.log(JSON.stringify({model: name, rows: expected.length, minimum, maximum, sha256: hash}));
  }
}
function unpack(result) {
  if (result.isError) throw new Error(JSON.stringify(result));
  const text = result.content?.filter(c => c.type === 'text').map(c => c.text).join('\n');
  try { return JSON.parse(text); } catch { return text ?? result; }
}
if (command === 'tools') {
  const result = await rpc('tools/list', {});
  for (const tool of result.tools.filter(t => new RegExp(argument ?? 'notebook|submission|competition').test(t.name)))
    console.log(JSON.stringify(tool));
} else if (command === 'call') {
  const input = {name: argument, arguments: {request: JSON.parse(fs.readFileSync(0, 'utf8').replace(/^\uFEFF/, ''))}};
  const result = await rpc('tools/call', input);
  console.log(JSON.stringify(unpack(result), null, 2));
} else if (command === 'launch' || command === 'launch-api') {
  const request = {newTitle: 'Credit Fraud Round 1 Baselines', hasNewTitle: true,
    text: fs.readFileSync('round1.py', 'utf8'), hasText: true,
    language: 'python', hasLanguage: true, kernelType: 'script', hasKernelType: true,
    isPrivate: true, hasIsPrivate: true, enableGpu: true, hasEnableGpu: true,
    enableInternet: false, hasEnableInternet: true,
    competitionDataSources: ['playground-series-s6e11'],
    sessionTimeoutSeconds: 5400, hasSessionTimeoutSeconds: true,
    kernelExecutionType: 'SaveAndRunAll', hasKernelExecutionType: true};
  if (fs.existsSync('artifacts/remote.json')) {
    request.slug = 'abishpius/credit-fraud-round-1-baselines';
    request.hasSlug = true;
  }
  let result;
  if (command === 'launch-api') {
    const response = await fetch('https://www.kaggle.com/api/v1/kernels/push', {
      method: 'POST', headers: {Authorization: `Bearer ${token}`, 'Content-Type': 'application/json'},
      body: JSON.stringify(request), signal: AbortSignal.timeout(120000),
    });
    if (!response.ok) throw new Error(`Kaggle push HTTP ${response.status}: ${(await response.text()).slice(0, 500)}`);
    result = await response.json();
  } else {
    result = unpack(await rpc('tools/call', {name: 'save_notebook', arguments: {request}}));
  }
  fs.mkdirSync('artifacts', {recursive: true});
  fs.writeFileSync('artifacts/remote.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
} else if (command === 'progress') {
  const request = notebook;
  console.log(JSON.stringify(unpack(await rpc('tools/call', {
    name: 'get_notebook_session_status', arguments: {request}}))));
  const output = unpack(await rpc('tools/call', {name: 'list_notebook_session_output', arguments: {request}}));
  if (output.log) {
    const entries = JSON.parse(output.log);
    const log = entries.map(e => e.data).join('');
    fs.writeFileSync('artifacts/round1.log', log);
    console.log(log.split('\n').slice(-18).join('\n'));
  }
  if (output.files) console.log(JSON.stringify(output.files.map(f => f.file_name ?? f.fileName)));
} else if (command === 'download') {
  const status = await call('get_notebook_session_status', notebook);
  if (status.status !== 'COMPLETE') throw new Error(`Notebook status: ${status.status}`);
  const output = await call('list_notebook_session_output', {...notebook, pageSize: 30, hasPageSize: true});
  const allowed = new Set(['experiments.csv', 'predictions.npz', 'summary.json', ...models.map(n => `submission_${n}.csv`)]);
  for (const file of output.files ?? []) {
    const filename = file.file_name ?? file.fileName;
    if (!allowed.has(filename)) continue;
    if (!file.url || new URL(file.url).protocol !== 'https:') throw new Error('Invalid download URL');
    const response = await fetch(file.url, {signal: AbortSignal.timeout(120000)});
    if (!response.ok) throw new Error(`Download ${filename}: HTTP ${response.status}`);
    fs.writeFileSync(path.join('artifacts', filename), Buffer.from(await response.arrayBuffer()));
    console.log(`Downloaded ${filename}`);
  }
  for (const filename of allowed) if (!fs.existsSync(path.join('artifacts', filename))) throw new Error(`Missing ${filename}`);
  validateSubmissions();
} else if (command === 'validate') {
  validateSubmissions();
} else if (command === 'submit') {
  validateSubmissions();
  const ledgerPath = 'artifacts/submissions.json';
  const ledger = fs.existsSync(ledgerPath) ? JSON.parse(fs.readFileSync(ledgerPath, 'utf8')) : [];
  for (const name of models) {
    if (ledger.some(entry => entry.model === name)) {
      console.log(`Already recorded ${name}; skipping to avoid a duplicate submission.`);
      continue;
    }
    const filename = `submission_${name}.csv`;
    const bytes = fs.readFileSync(path.join('artifacts', filename));
    const upload = await call('start_competition_submission_upload', {
      competitionName: 'playground-series-s6e11', hasCompetitionName: true,
      contentLength: bytes.length, lastModifiedEpochSeconds: Math.floor(Date.now() / 1000), fileName: filename});
    const url = upload.create_url ?? upload.createUrl;
    if (!url || !upload.token) throw new Error('Upload response did not contain URL/token');
    const response = await fetch(url, {method: 'PUT', body: bytes, signal: AbortSignal.timeout(120000)});
    if (!response.ok) throw new Error(`Upload ${filename}: HTTP ${response.status}`);
    const entry = {model: name, filename, submitted_at: new Date().toISOString(), state: 'requesting'};
    ledger.push(entry);
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    entry.result = await call('submit_to_competition', {
      competitionName: 'playground-series-s6e11', blobFileTokens: upload.token,
      submissionDescription: `Round 1: ${name}; shared stratified 3-fold CV; seed 20261103`, hasSubmissionDescription: true});
    entry.state = 'submitted';
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    console.log(JSON.stringify(entry));
  }
} else if (command === 'scores') {
  const ledgerPath = 'artifacts/submissions.json';
  const ledger = JSON.parse(fs.readFileSync(ledgerPath, 'utf8'));
  for (const entry of ledger) {
    if (!entry.result?.ref) throw new Error(`Unconfirmed submission: ${entry.model}`);
    entry.scoring = await call('get_competition_submission', {ref: entry.result.ref});
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    console.log(JSON.stringify({model: entry.model, ...entry.scoring}));
  }
} else {
  throw new Error('Usage: tools [regex] | call TOOL (request JSON on stdin) | launch-api | progress | download | validate | submit | scores');
}
