import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import os from 'node:os';
import {spawnSync} from 'node:child_process';

const token = fs.readFileSync('kaggle_key.txt', 'utf8').split(/[\r\n]+/)
  .map(line => line.trim()).find(line => /^KGAT_[A-Za-z0-9_-]+$/.test(line));
process.on('uncaughtException', error => {
  const message = String(error?.message ?? error).replace(/KGAT_[A-Za-z0-9_-]+/g, '[REDACTED]');
  console.error(message);
  process.exitCode = 1;
});
if (!token) throw new Error('No standalone Kaggle API token line found in kaggle_key.txt');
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
const args = process.argv.slice(2);
const round = args.find(a => a.startsWith('--round='))?.split('=')[1] ?? '10';
if (!['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'].includes(round)) throw new Error('Supported rounds: 1 through 11');
const splitSeed = args.find(a => a.startsWith('--split-seed='))?.split('=')[1] ?? (Number(round) >= 10 ? '42' : '20261104');
if (!['42', '20261104'].includes(splitSeed)) throw new Error('Unsupported validation regime');
const smoke = args.includes('--smoke');
const resume = args.includes('--resume');
const [command, argument] = args.filter(a => !a.startsWith('--round=') && !a.startsWith('--split-seed=') && !['--smoke', '--resume'].includes(a));
const artifactDir = round === '1' ? 'artifacts' : `artifacts/round${round}${smoke ? '/preflight' : ''}`;
fs.mkdirSync(artifactDir, {recursive: true});
if (!['validate', 'audit', 'audit-public', 'review-c1', 'watch', 'ensemble', 'self-check'].includes(command))
  await rpc('initialize', {protocolVersion: '2025-03-26', capabilities: {}, clientInfo: {name: 'fraud-modeling', version: '1.0'}});
let candidates = round === '1'
  ? ['linear', 'xgb_shallow', 'xgb_deep', 'catboost', 'blend'].map(model => ({model, filename: `submission_${model}.csv`}))
  : fs.existsSync(`${artifactDir}/candidates.json`)
    ? JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`, 'utf8')) : [];
const remotePath = fs.existsSync(`${artifactDir}/remote.json`) ? `${artifactDir}/remote.json`
  : fs.existsSync('artifacts/round5/remote.json') ? 'artifacts/round5/remote.json' : 'artifacts/round4/remote.json';
const remote = fs.existsSync(remotePath) ? JSON.parse(fs.readFileSync(remotePath, 'utf8')) : null;
const remoteParts = remote?.ref?.split('/').filter(Boolean).filter(p => p !== 'code');
const notebook = {userName: remoteParts?.at(-2) ?? 'abishpius',
  kernelSlug: remoteParts?.at(-1) ?? 'credit-fraud-round-1-baselines'};
if (round === '6' && !fs.existsSync(`${artifactDir}/remote.json`))
  notebook.kernelSlug = 'credit-fraud-five-fold-additive-models';
if (['7', '8', '9'].includes(round)) {
  notebook.userName = 'abishpius';
  notebook.kernelSlug = round === '8' ? 'credit-fraud-tabm-five-fold' :
    round === '7' ? 'credit-fraud-encoding-seed-a' : 'credit-fraud-encoding-seed-b';
}
if (Number(round) >= 10) {
  notebook.userName = 'abishpius';
  notebook.kernelSlug = round === '10' ? 'credit-fraud-seed42-control' : 'credit-fraud-c1-model-bank';
  if (smoke) notebook.kernelSlug = 'credit-fraud-c1-preflight';
}
async function call(name, request) {
  return unpack(await rpc('tools/call', {name, arguments: {request}}));
}
function validateSubmissions(arrays) {
  if (!candidates.length || (round !== '1' && candidates.length > 2)) throw new Error('Missing or excessive candidate manifest');
  const expected = fs.readFileSync('data/sample_submission.csv', 'utf8').trim().split(/\r?\n/)
    .slice(1).map(line => line.split(',')[0]);
  const hashes = new Set();
  for (const {model: name, filename} of candidates) {
    if (path.basename(filename) !== filename || !/^submission_[a-z0-9_]+\.csv$/.test(filename)) throw new Error('Invalid filename');
    const text = fs.readFileSync(path.join(artifactDir, filename), 'utf8');
    const lines = text.trim().split(/\r?\n/);
    if (lines.shift() !== 'id,is_fraud' || lines.length !== expected.length) throw new Error(`Invalid shape: ${name}`);
    let minimum = 1, maximum = 0;
    lines.forEach((line, i) => {
      const [id, probability, extra] = line.split(',');
      const value = Number(probability);
      if (id !== expected[i] || extra !== undefined || !probability || !Number.isFinite(value) || value < 0 || value > 1)
        throw new Error(`Invalid submission: ${name} row ${i}`);
      if (arrays && Math.abs(value - arrays[name + '_test'][i]) > 1e-9)
        throw new Error(`CSV differs from saved predictions: ${name} row ${i}`);
      minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
    });
    if (minimum === maximum) throw new Error(`Constant predictions: ${name}`);
    const hash = crypto.createHash('sha256').update(text).digest('hex');
    if (hashes.has(hash)) throw new Error(`Duplicate predictions: ${name}`);
    hashes.add(hash);
    console.log(JSON.stringify({model: name, rows: expected.length, minimum, maximum, sha256: hash}));
  }
}
function readPredictionArchive(filename) {
  const zip = fs.readFileSync(filename);
  let end = zip.length - 22;
  while (end >= Math.max(0, zip.length - 65557) && zip.readUInt32LE(end) !== 0x06054b50) end--;
  if (end < 0 || zip.readUInt32LE(end) !== 0x06054b50) throw new Error('Invalid prediction archive');
  let offset = zip.readUInt32LE(end + 16);
  const arrays = {};
  for (let j = 0; j < zip.readUInt16LE(end + 10); j++) {
    if (zip.readUInt32LE(offset) !== 0x02014b50) throw new Error('Invalid ZIP entry');
    const nameLength = zip.readUInt16LE(offset + 28), extra = zip.readUInt16LE(offset + 30), comment = zip.readUInt16LE(offset + 32);
    const name = zip.subarray(offset + 46, offset + 46 + nameLength).toString().replace(/\.npy$/, '');
    const local = zip.readUInt32LE(offset + 42), size = zip.readUInt32LE(offset + 20);
    const start = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    const raw = zlib.inflateRawSync(zip.subarray(start, start + size));
    arrays[name] = readNpy(raw);
    offset += 46 + nameLength + extra + comment;
  }
  return arrays;
}
function readNpy(raw) {
  if (raw.subarray(0, 6).toString('hex') !== '934e554d5059') throw new Error('Invalid NPY magic');
  const start = raw[6] === 1 ? 10 : 12;
  const length = raw[6] === 1 ? raw.readUInt16LE(8) : raw.readUInt32LE(8);
  const header = raw.subarray(start, start + length).toString();
  const dtype = header.match(/'descr': '([^']+)'/)[1];
  const types = {'<f4': Float32Array, '<f8': Float64Array, '|i1': Int8Array, '<i8': BigInt64Array};
  if (!types[dtype] || !header.includes("'fortran_order': False")) throw new Error('Unsupported NPY layout');
  return new types[dtype](new Uint8Array(raw.subarray(start + length)).buffer);
}

function auditPublic() {
  const dir = 'data/public_gpt2';
  const manifest = JSON.parse(fs.readFileSync(`${dir}/manifest.json`, 'utf8'));
  const sha = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  for (const name of ['train', 'test'])
    if (sha(`data/${name}.csv`) !== manifest.inputs[name + '_csv'].sha256) throw new Error('Public data hash mismatch');
  for (const name of ['oof.npy', 'test.npy'])
    if (sha(`${dir}/${name}`) !== manifest.sha256[name]) throw new Error('Public prediction hash mismatch');
  if (sha(`${dir}/fold_ids.npy`) !== manifest.inputs.fold_ids.sha256) throw new Error('Public fold hash mismatch');
  const target = readPredictionArchive('artifacts/round2/predictions.npz').target;
  const oof = readNpy(fs.readFileSync(`${dir}/oof.npy`));
  const test = readNpy(fs.readFileSync(`${dir}/test.npy`));
  const fold = readNpy(fs.readFileSync(`${dir}/fold_ids.npy`));
  if (oof.length !== target.length || fold.length !== target.length || test.length !== 299984 ||
      [oof, test].some(a => a.some(p => !Number.isFinite(p)))) throw new Error('Invalid public array coverage');
  const pooled = rocAuc(target, oof);
  if (Math.abs(pooled - manifest.auc.pooled) > 1e-12) throw new Error('Public pooled AUC mismatch');
  const folds = Array.from({length: 5}, (_, f) => {
    const indices = Array.from(fold.keys()).filter(i => fold[i] === f);
    const auc = rocAuc(target, oof, indices);
    if (indices.length !== 139992 || Math.abs(auc - manifest.per_fold[f].auc) > 1e-12) throw new Error('Public fold AUC mismatch');
    return auc;
  });
  let exactLocalFoldMatch = false;
  const reconstructedFoldFile = fs.existsSync('artifacts/round10/predictions.npz') ? 'artifacts/round10/predictions.npz'
    : fs.existsSync('artifacts/round11/preflight/predictions.npz') ? 'artifacts/round11/preflight/predictions.npz' : null;
  if (reconstructedFoldFile) {
    const control = readPredictionArchive(reconstructedFoldFile);
    if (fold.some((v, i) => v !== control.fold[i])) throw new Error('Public folds differ from our seed-42 reconstruction');
    exactLocalFoldMatch = true;
  }
  const result = {source: 'masayakawamata/s6e11-gpt2-target-first-oof', dataset_version: 2,
    author: 'Masaya Kawamata', license: 'CC BY 4.0', method_credit: 'Chris Deotte',
    training_source_commit: '8446fb73c11583df4f7006aa08fa34472249b318',
    provenance: 'Source-only replica; classifier drops held-out fold before tokenization; fixed training duration. Published code inspected; weights not independently retrained.',
    scale: 'log-odds', pooled_auc: pooled, fold_auc: folds, fingerprint_checks: 'passed',
    exact_local_fold_match: exactLocalFoldMatch, reconstructed_fold_file: reconstructedFoldFile, fold_sha256: crypto.createHash('sha256').update(Buffer.from(fold)).digest('hex'),
    eligible_for_fixed_blend: exactLocalFoldMatch, eligible_for_nested_stack: false};
  fs.writeFileSync(`${dir}/audit.json`, JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
}

function reviewC1() {
  if (round !== '11') throw new Error('C1 results live in round 11');
  auditPredictions();
  auditPublic();
  const publicAudit = JSON.parse(fs.readFileSync('data/public_gpt2/audit.json', 'utf8'));
  if (!publicAudit.eligible_for_fixed_blend) throw new Error('Public artifact alignment has not passed');
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const control = readPredictionArchive('artifacts/round10/predictions.npz');
  const baseline = rocAuc(control.target, control.r10_glm_boost_oof);
  const records = readExperiments();
  const internal = records.filter(r => /^r11_e1[123]_/.test(r.run_id) && r.status === 'complete')
    .sort((a, b) => Number(b.oof_auc) - Number(a.oof_auc));
  if (internal.length !== 3) throw new Error('Three complete first-wave C1 models required');
  const selected = internal[0].run_id, name = 'r11_e14_gpt2_blend';
  for (const suffix of ['_oof', '_test']) {
    const logits = readNpy(fs.readFileSync(`data/public_gpt2/${suffix === '_oof' ? 'oof' : 'test'}.npy`));
    arrays[name + suffix] = Float32Array.from(arrays[selected + suffix], (p, i) => .75 * p + .25 / (1 + Math.exp(-logits[i])));
  }
  const indices = Array.from({length: 5}, (_, f) => Array.from(arrays.fold.keys()).filter(i => arrays.fold[i] === f));
  const record = {run_id: name, status: 'complete', hypothesis: 'Prespecified 75% strongest internal C1 model plus 25% public GPT-2 in probability space',
    split_seed: 42, cv: 'matched-stratified-5fold-fixed-weights-research-selected-internal-member',
    config: JSON.stringify({sources: [selected, publicAudit.source], weights: [.75, .25], attribution: publicAudit}),
    oof_auc: rocAuc(arrays.target, arrays[name + '_oof']),
    fold_auc: JSON.stringify(indices.map(ids => rocAuc(arrays.target, arrays[name + '_oof'], ids))),
    prediction_keys: name + '_oof,' + name + '_test'};
  const review = [...internal, record].map(r => {
    const scores = indices.map(ids => rocAuc(arrays.target, arrays[r.run_id + '_oof'], ids));
    const deltas = scores.map((score, f) => score - rocAuc(control.target, control.r10_glm_boost_oof, indices[f]));
    return {model: r.run_id, oof_auc: Number(r.oof_auc), delta_vs_control: Number(r.oof_auc) - baseline,
      fold_deltas: deltas, fold_wins: deltas.filter(d => d > 0).length,
      meets_material_gain_gate: Number(r.oof_auc) - baseline >= .00020 && deltas.filter(d => d > 0).length >= 4};
  });
  writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
  writeExperiments([...records.filter(r => r.run_id !== name), record]);
  // Lock this pair before reading public submission scores; no blend-weight search.
  candidates = [internal[0], record].map((r, i) => ({model: r.run_id,
    filename: i ? 'submission_gpt2_blend.csv' : 'submission_internal.csv', oof_auc: Number(r.oof_auc)}));
  for (const c of candidates) fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' +
    Array.from(arrays[c.model + '_test'], (p, i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  const summaryPath = `${artifactDir}/summary.json`, summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  summary.ensemble_review = {control_oof_auc: baseline, results: review, locked_candidates: candidates,
    next_step: 'Apply promotion gates and, when justified, confirm the internal model on the historical folds before submission.'};
  summary.candidates = candidates;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
  validateSubmissions(arrays);
  console.log(JSON.stringify(summary.ensemble_review, null, 2));
}

async function watchC1() {
  if (round !== '11' || smoke || resume) throw new Error('Use watch --round=11 for the first-wave batch');
  const manifestPath = `${artifactDir}/remote.json`;
  if (!fs.existsSync(manifestPath)) throw new Error('Launch the batch before monitoring it');
  const started = Date.now();
  let retries = 0, lastStatus;
  function state(phase, details = {}) {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    manifest.monitoring = {pid: process.pid, started_at: new Date(started).toISOString(),
      updated_at: new Date().toISOString(), phase, timeout_resumes: retries, ...details};
    fs.writeFileSync(manifestPath + '.tmp', JSON.stringify(manifest, null, 2));
    fs.renameSync(manifestPath + '.tmp', manifestPath);
    console.log(JSON.stringify(manifest.monitoring));
  }
  function runChild(command, whichRound = '11') {
    const result = spawnSync(process.execPath, ['kaggle.mjs', command, `--round=${whichRound}`],
      {encoding: 'utf8', windowsHide: true, timeout: 300000, maxBuffer: 8 * 1024 * 1024});
    if (result.status !== 0) throw new Error(`${command} failed: ${String(result.stderr || result.stdout || result.error).slice(-2000)}`);
    return result.stdout;
  }
  try {
    state('monitoring');
    while (Date.now() - started < 6.5 * 60 * 60 * 1000) {
      const output = runChild('progress');
      const status = JSON.parse(output.split(/\r?\n/)[0]).status;
      if (status !== lastStatus) { state('monitoring', {remote_status: status}); lastStatus = status; }
      if (status === 'COMPLETE' || status === 'ERROR') {
        state('retrieving', {remote_status: status});
        console.log(runChild('download'));
        const summary = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
        if (summary.status === 'partial') {
          const completed = Object.keys(summary.c1_progress ?? {}).length;
          if (status === 'ERROR' && /TimeoutError/.test(summary.error ?? '') && completed > 0 && retries < 2) {
            retries++;
            state('resuming_budget_timeout', {completed_folds: completed});
            const result = spawnSync(process.execPath, ['kaggle.mjs', 'launch-api', '--round=11', '--resume'],
              {encoding: 'utf8', windowsHide: true, timeout: 180000, maxBuffer: 1024 * 1024});
            if (result.status !== 0) throw new Error('Checkpoint resume failed: ' + String(result.stderr || result.stdout).slice(-1500));
            console.log(result.stdout);
            lastStatus = null;
          } else {
            throw new Error(`Batch needs review: ${summary.error ?? status}; completed folds=${completed}`);
          }
        } else {
          const control = JSON.parse(fs.readFileSync('artifacts/round10/summary.json', 'utf8'));
          if (control.status !== 'complete' || control.split_seed !== 42) throw new Error('Complete seed-42 control required for review');
          state('auditing_and_reviewing');
          console.log(runChild('review-c1'));
          const log = fs.readFileSync(`${artifactDir}/model.log`, 'utf8');
          const solverWarnings = log.split(/\r?\n/).filter(line => /line search failed|convergencewarning|iteration limit/i.test(line));
          const reviewPath = `${artifactDir}/summary.json`;
          const reviewed = JSON.parse(fs.readFileSync(reviewPath, 'utf8'));
          reviewed.ensemble_review.solver_warnings = solverWarnings;
          reviewed.ensemble_review.submission_status = 'Not submitted; review promotion gates and solver warnings first';
          fs.writeFileSync(reviewPath, JSON.stringify(reviewed, null, 2));
          state('complete', {review_file: reviewPath, solver_warning_count: solverWarnings.length, submitted: false});
          return;
        }
      }
      await new Promise(resolve => setTimeout(resolve, 45000));
    }
    throw new Error('Monitor reached its 6.5-hour wall-time limit');
  } catch (error) {
    state('needs_attention', {error: String(error.message).replace(/KGAT_[A-Za-z0-9_-]+/g, '[REDACTED]')});
    throw error;
  }
}
function readExperiments(directory = artifactDir) {
  const source = fs.readFileSync(`${directory}/experiments.csv`, 'utf8');
  const rows = [];
  let row = [], field = '', quoted = false;
  for (let i = 0; i < source.length; i++) {
    const char = source[i];
    if (char === '"') {
      if (quoted && source[i + 1] === '"') {field += '"'; i++;} else quoted = !quoted;
    } else if (!quoted && (char === ',' || char === '\n')) {
      row.push(field); field = '';
      if (char === '\n') {rows.push(row); row = [];}
    } else if (quoted || char !== '\r') field += char;
  }
  if (quoted) throw new Error('Unterminated experiment CSV field');
  if (field || row.length) {row.push(field); rows.push(row);}
  const headers = rows.shift();
  return rows.filter(r => r.length === headers.length).map(r => Object.fromEntries(headers.map((h, i) => [h, r[i]])));
}
function writeExperiments(records) {
  const headers = [...new Set(records.flatMap(r => Object.keys(r)))];
  const quote = v => '"' + String(v ?? '').replaceAll('"', '""') + '"';
  const lines = [headers, ...records.map(r => headers.map(h => r[h] ?? ''))];
  fs.writeFileSync(`${artifactDir}/experiments.csv`, lines.map(r => r.map(quote).join(',')).join('\n') + '\n');
}
function writePredictionArchive(filename, arrays) {
  const chunks = [], directory = [];
  let offset = 0;
  for (const [key, values] of Object.entries(arrays)) {
    const dtype = values instanceof Float32Array ? '<f4' : values instanceof Float64Array ? '<f8'
      : values instanceof Int8Array ? '|i1' : values instanceof BigInt64Array ? '<i8' : null;
    if (!dtype || !/^[a-zA-Z0-9_]+$/.test(key)) throw new Error('Unsupported prediction array');
    let header = `{'descr': '${dtype}', 'fortran_order': False, 'shape': (${values.length},), }`;
    header += ' '.repeat((64 - (10 + header.length + 1) % 64) % 64) + '\n';
    const prefix = Buffer.from([0x93, 78, 85, 77, 80, 89, 1, 0, 0, 0]);
    prefix.writeUInt16LE(header.length, 8);
    const raw = Buffer.concat([prefix, Buffer.from(header), Buffer.from(values.buffer, values.byteOffset, values.byteLength)]);
    const compressed = zlib.deflateRawSync(raw, {level: 3}), crc = zlib.crc32(raw);
    const name = Buffer.from(key + '.npy');
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50); local.writeUInt16LE(20, 4); local.writeUInt16LE(8, 8);
    local.writeUInt32LE(crc, 14); local.writeUInt32LE(compressed.length, 18); local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(name.length, 26);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50); central.writeUInt16LE(20, 4); central.writeUInt16LE(20, 6);
    central.writeUInt16LE(8, 10); central.writeUInt32LE(crc, 16); central.writeUInt32LE(compressed.length, 20);
    central.writeUInt32LE(raw.length, 24); central.writeUInt16LE(name.length, 28); central.writeUInt32LE(offset, 42);
    chunks.push(local, name, compressed); directory.push(central, name);
    offset += local.length + name.length + compressed.length;
  }
  const centralBytes = Buffer.concat(directory), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50); end.writeUInt16LE(Object.keys(arrays).length, 8);
  end.writeUInt16LE(Object.keys(arrays).length, 10); end.writeUInt32LE(centralBytes.length, 12); end.writeUInt32LE(offset, 16);
  fs.writeFileSync(filename + '.tmp', Buffer.concat([...chunks, centralBytes, end]));
  fs.renameSync(filename + '.tmp', filename);
}
function rocAuc(target, scores, indices) {
  const order = indices ? Array.from(indices) : Array.from({length: target.length}, (_, i) => i);
  order.sort((a, b) => scores[a] - scores[b]);
  let negatives = 0, positives = 0, wins = 0;
  for (let start = 0; start < order.length;) {
    let stop = start + 1;
    while (stop < order.length && scores[order[stop]] === scores[order[start]]) stop++;
    let p = 0, n = 0;
    for (let k = start; k < stop; k++) target[order[k]] ? p++ : n++;
    wins += p * (negatives + n / 2); positives += p; negatives += n; start = stop;
  }
  if (!positives || !negatives) throw new Error('AUC requires both classes');
  return wins / (positives * negatives);
}
const sigmoid = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
const logit = p => {const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q) - Math.log1p(-q);};
function fitMeta(features, target, ridge = 100) {
  const n = target.length, d = features.length;
  const means = features.map(a => a.reduce((s, x) => s + logit(x), 0) / n);
  const scales = features.map((a, j) => Math.max(1e-6, Math.sqrt(a.reduce((s, x) => s + (logit(x) - means[j]) ** 2, 0) / n)));
  const z = Array.from({length: n}, (_, i) => [...features.map((a, j) => (logit(a[i]) - means[j]) / scales[j]), 1]);
  const theta = [...Array(d).fill(0), logit(target.reduce((s, y) => s + y, 0) / n)];
  const loss = t => z.reduce((s, x, i) => {
    const a = x.reduce((v, u, j) => v + u * t[j], 0);
    return s + Math.max(a, 0) - target[i] * a + Math.log1p(Math.exp(-Math.abs(a)));
  }, 0) + ridge / 2 * t.slice(0, d).reduce((s, t) => s + t * t, 0);
  for (let iteration = 0; iteration < 40; iteration++) {
    const g = theta.map((t, j) => j < d ? ridge * t : 0);
    const h = Array.from({length: d + 1}, (_, j) => Array.from({length: d + 1}, (_, k) => j === k && j < d ? ridge : 0));
    for (let i = 0; i < n; i++) {
      const p = sigmoid(z[i].reduce((s, x, j) => s + x * theta[j], 0)), w = p * (1 - p);
      for (let j = 0; j <= d; j++) {
        g[j] += (p - target[i]) * z[i][j];
        for (let k = 0; k <= d; k++) h[j][k] += w * z[i][j] * z[i][k];
      }
    }
    const matrix = h.map((row, j) => [...row, g[j]]);
    for (let j = 0; j <= d; j++) {
      let pivot = j;
      for (let k = j + 1; k <= d; k++) if (Math.abs(matrix[k][j]) > Math.abs(matrix[pivot][j])) pivot = k;
      [matrix[j], matrix[pivot]] = [matrix[pivot], matrix[j]];
      const divisor = matrix[j][j];
      if (Math.abs(divisor) < 1e-12) throw new Error('Singular meta Hessian');
      for (let k = j; k <= d + 1; k++) matrix[j][k] /= divisor;
      for (let row = 0; row <= d; row++) if (row !== j) {
        const factor = matrix[row][j];
        for (let k = j; k <= d + 1; k++) matrix[row][k] -= factor * matrix[j][k];
      }
    }
    const step = matrix.map(row => row[d + 1]), previous = loss(theta);
    let rate = 1, next;
    do {next = theta.map((t, j) => t - rate * step[j]); rate /= 2;}
    while (loss(next) > previous + 1e-8 && rate > 1e-6);
    const change = Math.max(...theta.map((t, j) => Math.abs(t - next[j])));
    theta.splice(0, theta.length, ...next);
    if (change < 1e-7) return {theta, means, scales, ridge, iterations: iteration + 1};
  }
  throw new Error('Meta logistic regression did not converge');
}
function metaPredict(model, values) {
  return sigmoid(model.theta.at(-1) + values.reduce((s, p, j) => s + model.theta[j] * (logit(p) - model.means[j]) / model.scales[j], 0));
}
function makeEnsembles() {
  if (round !== '7') throw new Error('Ensemble artifacts are consolidated in round 7');
  const baseline = readPredictionArchive('artifacts/round6/predictions.npz');
  const first = readPredictionArchive('artifacts/round7/predictions.npz');
  const second = readPredictionArchive('artifacts/round9/predictions.npz');
  const neural = fs.existsSync('artifacts/round8/predictions.npz') ? readPredictionArchive('artifacts/round8/predictions.npz') : null;
  const sources = [baseline, first, second, ...(neural ? [neural] : [])];
  const baselineSummary = JSON.parse(fs.readFileSync('artifacts/round6/summary.json', 'utf8'));
  for (const sourceRound of [7, 9, ...(neural ? [8] : [])]) {
    const s = JSON.parse(fs.readFileSync(`artifacts/round${sourceRound}/summary.json`, 'utf8'));
    if (s.split_seed !== baselineSummary.split_seed || ['train', 'test', 'source'].some(k => s.fingerprints[k] !== baselineSummary.fingerprints[k]))
      throw new Error('Ensemble data fingerprint or fold seed mismatch');
  }
  for (const arrays of sources) for (const key of ['train_id', 'test_id', 'target', 'fold'])
    if (arrays[key].length !== first[key].length || arrays[key].some((v, i) => v !== first[key][i])) throw new Error(`Ensemble alignment mismatch: ${key}`);
  const average = arrays => Float32Array.from(arrays[0], (_, i) => arrays.reduce((s, a) => s + a[i], 0) / arrays.length);
  const y = first.target, fold = first.fold;
  const folds = Array.from({length: 5}, (_, f) => Array.from({length: y.length}, (_, i) => i).filter(i => fold[i] === f));
  const baselineAuc = rocAuc(y, baseline.r6_glm_boost_oof), added = [];
  const record = (name, hypothesis, cv, parameters) => {
    const scores = folds.map(indices => rocAuc(y, first[name + '_oof'], indices));
    const r = {run_id: name, status: 'complete', hypothesis, cv, parameters: JSON.stringify(parameters),
      split_seed: '20261104', execution: 'Local prediction arithmetic and tiny logistic meta-model only',
      oof_auc: rocAuc(y, first[name + '_oof']), fold_auc: JSON.stringify(scores),
      prediction_keys: name + '_oof,' + name + '_test', delta_vs_baseline: rocAuc(y, first[name + '_oof']) - baselineAuc};
    r.fingerprints = JSON.stringify(baselineSummary.fingerprints);
    r.fold_wins = scores.filter((score, f) => score > rocAuc(y, baseline.r6_glm_boost_oof, folds[f])).length;
    added.push(r); console.log(JSON.stringify(r));
  };
  const bag = 'r7_seedbag';
  first[bag + '_oof'] = average([baseline.r6_glm_boost_oof, first.r7_glm_encoding_seed_oof, second.r9_glm_encoding_seed_oof]);
  first[bag + '_test'] = average([baseline.r6_glm_boost_test, first.r7_glm_encoding_seed_test, second.r9_glm_encoding_seed_test]);
  record(bag, 'Fixed equal average of three cross-fitting encoding seeds; all cumulative features retained',
    'shared-stratified-5fold-fixed-weights', {sources: ['r6_glm_boost', 'r7_glm_encoding_seed', 'r9_glm_encoding_seed'], weights: [1/3, 1/3, 1/3]});
  const metaModels = [];
  if (neural?.r8_tabm_oof) {
    const blend = 'r7_neural_blend';
    for (const suffix of ['_oof', '_test'])
      first[blend + suffix] = Float32Array.from(first[bag + suffix], (p, i) => 0.9 * p + 0.1 * neural['r8_tabm' + suffix][i]);
    record(blend, 'Predeclared 90% three-seed additive average plus 10% TabM; no learned weights',
      'shared-stratified-5fold-fixed-weights', {weights: [0.9, 0.1], sources: ['r7_seedbag', 'r8_tabm']});
    const name = 'r7_isolated_stack', glmOof = average([first.r7_glm_encoding_seed_oof, second.r9_glm_encoding_seed_oof]);
    first[name + '_oof'] = new Float32Array(y.length); first[name + '_test'] = new Float32Array(first.test_id.length);
    for (let f = 0; f < 5; f++) {
      const ids = Array.from(first['meta_index_f' + f], Number);
      if (new Set(ids).size !== ids.length || ids.some(i => i < 0 || i >= y.length || fold[i] === f)) throw new Error('Meta labels overlap outer validation fold');
      for (const a of [second, neural]) if (a['meta_index_f' + f].length !== ids.length || a['meta_index_f' + f].some((v, i) => Number(v) !== ids[i]))
        throw new Error('Inner meta holdouts differ');
      const p = average([first['meta_probe_f' + f], second['meta_probe_f' + f]]), q = neural['meta_probe_f' + f];
      for (const a of [p, q]) if (a.length !== ids.length || a.some(v => !Number.isFinite(v) || v < 0 || v > 1)) throw new Error('Invalid meta probabilities');
      const model = fitMeta([p, q], ids.map(i => y[i]), 100);
      metaModels.push({...model, fold: f, inner_rows: ids.length});
      for (const i of folds[f]) first[name + '_oof'][i] = metaPredict(model, [glmOof[i], neural.r8_tabm_oof[i]]);
      const gt = average([first['meta_test_f' + f], second['meta_test_f' + f]]), nt = neural['meta_test_f' + f];
      if (gt.length !== first.test_id.length || nt.length !== gt.length) throw new Error('Missing outer-refit test predictions');
      for (let i = 0; i < gt.length; i++) first[name + '_test'][i] += metaPredict(model, [gt[i], nt[i]]) / 5;
    }
    record(name, 'Two-feature ridge logistic stack fitted on inner holdout predictions; every outer scored fold excluded from both base and meta fitting',
      'outer-stratified-5fold-inner-holdout-meta-fit-full-outer-base-refit', {ridge: 100, inputs: ['mean of two GLM encoding seeds', 'TabM'], meta_models: metaModels});
  }
  const existing = readExperiments().filter(r => !added.some(a => a.run_id === r.run_id));
  writePredictionArchive(`${artifactDir}/predictions.npz`, first);
  writeExperiments([...existing, ...added]);
  const summaryPath = `${artifactDir}/summary.json`, summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  summary.ensemble_review = {baseline_oof_auc: baselineAuc, candidates: added, source_rounds: neural ? [6, 7, 8, 9] : [6, 7, 9],
    note: 'No global OOF features were used to fit the meta-model. Base probes and meta labels are confined to each outer training partition.'};
  candidates = added.filter(r => r.oof_auc > baselineAuc).sort((a, b) => b.oof_auc - a.oof_auc).slice(0, 2).map(r => ({model: r.run_id,
    filename: r.run_id.endsWith('seedbag') ? 'submission_seedbag.csv' : r.run_id.endsWith('neural_blend') ? 'submission_neural_blend.csv' : 'submission_stack.csv', oof_auc: r.oof_auc}));
  for (const c of candidates) fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' +
    Array.from(first[c.model + '_test'], (p, i) => `${first.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
  summary.candidates = candidates;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  if (candidates.length) validateSubmissions(first);
  else console.log('No ensemble improved the historical OOF benchmark; no ensemble candidate selected.');
}
function recoverCompletedModels(remoteStatus) {
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const completed = readExperiments().filter(r => r.status === 'complete' && Number.isFinite(Number(r.oof_auc)));
  completed.sort((a, b) => Number(b.oof_auc) - Number(a.oof_auc));
  const best = completed[0];
  if (!best) throw new Error('No complete five-fold models to recover');
  const values = arrays[best.run_id + '_test'];
  const oof = arrays[best.run_id + '_oof'];
  if (!values || !oof || oof.length !== arrays.target.length || values.length !== arrays.test_id.length ||
      [values, oof].some(a => a.some(v => !Number.isFinite(v) || v < 0 || v > 1)))
    throw new Error('Recovered predictions are incomplete');
  const filename = 'submission_best.csv';
  fs.writeFileSync(`${artifactDir}/${filename}`, 'id,is_fraud\n' +
    Array.from(values, (value, i) => `${arrays.test_id[i]},${value.toFixed(10)}`).join('\n') + '\n');
  candidates = [{model: best.run_id, filename, oof_auc: Number(best.oof_auc)}];
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  const summaryPath = `${artifactDir}/summary.json`;
  const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  summary.recovery = {remote_status: remoteStatus, completed_models: completed.map(r => r.run_id),
    note: 'Recovered only complete five-fold models from a stopped job; partial models were excluded'};
  summary.status = 'partial'; summary.candidates = candidates;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary.recovery));
}
function auditPredictions() {
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const {target, fold, train_id, test_id} = arrays;
  if (Number(round) >= 3) {
    const reference = readPredictionArchive('artifacts/round2/predictions.npz');
    for (const key of (Number(round) >= 10 ? ['target', 'train_id', 'test_id'] : ['target', 'fold', 'train_id', 'test_id'])) {
      if (arrays[key].length !== reference[key].length || arrays[key].some((value, i) => value !== reference[key][i]))
        throw new Error(`Historical alignment differs: ${key}`);
    }
  }
  if (Number(round) >= 10) {
    const manifest = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
    if (manifest.split_seed !== Number(splitSeed) || manifest.folds !== 5 ||
        crypto.createHash('sha256').update(Buffer.from(fold)).digest('hex') !== manifest.fold_sha256)
      throw new Error('Validation regime/hash mismatch');
    if (splitSeed === '42') {
      const publicFold = readNpy(fs.readFileSync('data/public_gpt2/fold_ids.npy'));
      if (fold.length !== publicFold.length || fold.some((v, i) => v !== publicFold[i]))
        throw new Error('Seed-42 fold reconstruction differs from the independently published fold vector');
    }
  }
  if (round === '1' || target.length !== train_id.length || fold.length !== target.length) throw new Error('Invalid alignment');
  const counts = Array.from({length: 5}, () => ({rows: 0, positives: 0}));
  for (let i = 0; i < target.length; i++) {
    if (![0, 1].includes(target[i]) || fold[i] < 0 || fold[i] > 4) throw new Error('Invalid target or fold');
    if (train_id[i] !== BigInt(i)) throw new Error('Unexpected train ID ordering');
    counts[fold[i]].rows++; counts[fold[i]].positives += target[i];
  }
  if (Math.max(...counts.map(c => c.positives)) - Math.min(...counts.map(c => c.positives)) > 1) throw new Error('Unstratified folds');
  if (Number(round) >= 7 && Number(round) <= 10) {
    const averaged = new Float64Array(test_id.length);
    for (let f = 0; f < 5; f++) {
      const ids = arrays['meta_index_f' + f], probe = arrays['meta_probe_f' + f], test = arrays['meta_test_f' + f];
      if (!ids || !probe || !test || ids.length !== probe.length || test.length !== test_id.length ||
          new Set(ids).size !== ids.length || ids.some(id => id < 0n || id >= BigInt(target.length) || fold[Number(id)] === f) ||
          [probe, test].some(a => a.some(p => !Number.isFinite(p) || p < 0 || p > 1)))
        throw new Error(`Invalid isolated meta inputs in fold ${f}`);
      for (let i = 0; i < test.length; i++) averaged[i] += test[i] / 5;
    }
    const base = readExperiments().find(r => r.status === 'complete' && r.config);
    if (!base || averaged.some((p, i) => Math.abs(p - arrays[base.run_id + '_test'][i]) > 1e-7))
      throw new Error('Fold test predictions do not reproduce the base model average');
    console.log(JSON.stringify({meta_holdouts_exclude_outer_folds: true, fold_test_average_reproduced: true}));
  }
  if (round === '11') {
    const control = readPredictionArchive('artifacts/round10/predictions.npz');
    if (fold.some((v, i) => v !== control.fold[i])) throw new Error('C1/control folds differ');
    for (const name of ['r11_e11_glm_boost', 'r11_e12_elastic', 'r11_e13_xgb_margin']) {
      const averaged = new Float64Array(test_id.length);
      for (let f = 0; f < 5; f++) {
        const vp = arrays[`${name}_foldval_f${f}`], tp = arrays[`${name}_foldtest_f${f}`];
        const ids = Array.from(fold.keys()).filter(i => fold[i] === f);
        if (!vp || !tp || vp.length !== ids.length || tp.length !== test_id.length ||
            [vp, tp].some(a => a.some(v => !Number.isFinite(v) || v < 0 || v > 1)) ||
            ids.some((i, j) => vp[j] !== arrays[name + '_oof'][i])) throw new Error('C1 fold coverage/reconstruction failed');
        for (let i = 0; i < tp.length; i++) averaged[i] += tp[i] / 5;
      }
      if (averaged.some((p, i) => Math.abs(p - arrays[name + '_test'][i]) > 1e-7)) throw new Error('C1 test fold mean failed');
    }
  }
  for (const [name, values] of Object.entries(arrays)) {
    if (!name.startsWith(`r${round}_`) || !/_(oof|test)$/.test(name)) continue;
    const expected = name.endsWith('_oof') ? target.length : test_id.length;
    if (values.length !== expected || values.some(v => !Number.isFinite(v) || v < 0 || v > 1)) throw new Error(`Invalid predictions: ${name}`);
  }
  function auc(scores) {
    const order = Array.from({length: target.length}, (_, i) => i).sort((a, b) => scores[a] - scores[b]);
    let negatives = 0, positives = 0, wins = 0;
    for (let start = 0; start < order.length;) {
      let stop = start + 1;
      while (stop < order.length && scores[order[stop]] === scores[order[start]]) stop++;
      let p = 0, n = 0;
      for (let k = start; k < stop; k++) target[order[k]] ? p++ : n++;
      wins += p * (negatives + n / 2); positives += p; negatives += n; start = stop;
    }
    return wins / (positives * negatives);
  }
  for (const name of Object.keys(arrays).filter(k => k.startsWith(`r${round}_`) && k.endsWith('_oof'))) {
    const independentAuc = auc(arrays[name]);
    const candidate = candidates.find(c => c.model + '_oof' === name);
    const record = readExperiments().find(r => r.run_id + '_oof' === name && r.status === 'complete');
    if (!record || Math.abs(independentAuc - Number(record.oof_auc)) > 1e-7 ||
        (candidate && Math.abs(independentAuc - candidate.oof_auc) > 1e-7)) throw new Error('AUC did not reproduce');
    console.log(JSON.stringify({model: name.slice(0, -4), independentlyRecomputedAuc: independentAuc}));
  }
  console.log(JSON.stringify({folds: counts, predictionArrays: Object.keys(arrays).filter(k => k.startsWith(`r${round}_`)).length}));
  validateSubmissions(arrays);
}
function unpack(result) {
  if (result.isError) throw new Error(JSON.stringify(result));
  const text = result.content?.filter(c => c.type === 'text').map(c => c.text).join('\n');
  try { return JSON.parse(text); } catch { return text ?? result; }
}
if (command === 'self-check') {
  const filename = path.join(os.tmpdir(), 'fraud-ensemble-selfcheck.npz');
  const original = {float32: new Float32Array([-1.25, 0, 0.5]), float64: new Float64Array([-3.5, 0.1, 1]),
    target: new Int8Array([0, 1, 1]), train_id: new BigInt64Array([0n, 1n, 699959n])};
  writePredictionArchive(filename, original);
  const recovered = readPredictionArchive(filename);
  for (const key of Object.keys(original)) if (recovered[key].length !== original[key].length || recovered[key].some((x, i) => x !== original[key][i]))
    throw new Error('Prediction archive roundtrip failed');
  if (rocAuc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) !== 0.75 || rocAuc([0, 1], [0.5, 0.5]) !== 0.5)
    throw new Error('AUC reference cases failed');
  const constant = fitMeta([Array(100).fill(0.2), Array(100).fill(0.4)], Array.from({length: 100}, (_, i) => +(i < 30)));
  if (Math.abs(metaPredict(constant, [0.2, 0.4]) - 0.3) > 1e-6) throw new Error('Meta intercept calibration failed');
  const features = [Array.from({length: 200}, (_, i) => (i + 0.5) / 200), Array(200).fill(0.5)];
  const labels = Array.from({length: 200}, (_, i) => +(i > 99)), fitted = fitMeta(features, labels);
  if (metaPredict(fitted, [0.9, 0.5]) <= metaPredict(fitted, [0.1, 0.5])) throw new Error('Meta coefficient direction failed');
  console.log(JSON.stringify({archive_roundtrip: 'passed', tie_aware_auc: 'passed', logistic_calibration: 'passed', logistic_direction: 'passed', filename}));
} else if (command === 'ensemble') {
  makeEnsembles();
} else if (command === 'watch') {
  await watchC1();
} else if (command === 'review-c1') {
  reviewC1();
} else if (command === 'audit-public') {
  auditPublic();
} else if (command === 'tools') {
  const result = await rpc('tools/list', {});
  for (const tool of result.tools.filter(t => new RegExp(argument ?? 'notebook|submission|competition').test(t.name)))
    console.log(JSON.stringify(tool));
} else if (command === 'call') {
  const input = {name: argument, arguments: {request: JSON.parse(fs.readFileSync(0, 'utf8').replace(/^\uFEFF/, ''))}};
  const result = await rpc('tools/call', input);
  console.log(JSON.stringify(unpack(result), null, 2));
} else if (command === 'launch' || command === 'launch-api') {
  if (!['10', '11'].includes(round)) throw new Error('Launch the new rounds 10 or 11; earlier outputs are archived.');
  if (fs.existsSync(`${artifactDir}/remote.json`)) {
    const status = await call('get_notebook_session_status', notebook);
    if (['RUNNING', 'QUEUED'].includes(status.status)) throw new Error('Notebook already active; inspect progress before relaunching');
  }
  const titles = {'10': 'Credit Fraud Seed42 Control', '11': 'Credit Fraud C1 Model Bank', '7': 'Credit Fraud Encoding Seed A', '8': 'Credit Fraud TabM Five Fold', '9': 'Credit Fraud Encoding Seed B'};
  if (resume && (!remote?.versionNumber || !fs.existsSync(`${artifactDir}/summary.json`)))
    throw new Error('Resume requires downloaded checkpoints and the original notebook version');
  const pipelineSource = resume ? remote.pipelineSource : fs.readFileSync('model.py', 'utf8');
  if (!pipelineSource) throw new Error('No frozen pipeline source available for strict resume');
  const resumeCode = resume ? `\nos.environ['FRAUD_RESUME_DIR'] = str(next(p.parent for p in __import__('pathlib').Path('/kaggle/input').rglob('summary.json') if 'credit-fraud' in str(p)))\n` : '';
  const request = {newTitle: smoke ? 'Credit Fraud C1 Preflight' : titles[round], hasNewTitle: true,
    text: `import os\nos.environ['FRAUD_ROUND'] = '${round}'\nos.environ['FRAUD_SPLIT_SEED'] = '${splitSeed}'\nos.environ['FRAUD_SMOKE'] = '${smoke ? '1' : '0'}'\n${resumeCode}` + pipelineSource, hasText: true,
    language: 'python', hasLanguage: true, kernelType: 'script', hasKernelType: true,
    isPrivate: true, hasIsPrivate: true, enableGpu: ['8', '11'].includes(round), hasEnableGpu: true,
    enableInternet: ['8', '11'].includes(round), hasEnableInternet: true,
    competitionDataSources: ['playground-series-s6e11'],
    datasetDataSources: ['uditjain13/credit-card-fraud-detection-2026'],
    kernelDataSources: resume ? [`${notebook.userName}/${notebook.kernelSlug}/${remote.versionNumber}`] : [],
    slug: `${notebook.userName}/${notebook.kernelSlug}`, hasSlug: true,
    sessionTimeoutSeconds: Number(round) >= 10 ? 7200 : 3900, hasSessionTimeoutSeconds: true,
    kernelExecutionType: 'SaveAndRunAll', hasKernelExecutionType: true};
  // MCP save_notebook drops data sources; the official API attaches them correctly.
  const response = await fetch('https://www.kaggle.com/api/v1/kernels/push', {
    method: 'POST', headers: {Authorization: `Bearer ${token}`, 'Content-Type': 'application/json'},
    body: JSON.stringify(request), signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`Kaggle push HTTP ${response.status}: ${(await response.text()).slice(0, 500)}`);
  const result = await response.json();
  if (result.error || ['invalidDatasetSources', 'invalidCompetitionSources'].some(key => result[key]?.length))
    throw new Error(JSON.stringify(result));
  fs.writeFileSync(`${artifactDir}/remote.json`, JSON.stringify({...result, pipelineSource,
    pipeline_sha256: crypto.createHash('sha256').update(pipelineSource.split('"""Kaggle cumulative modeling:')[1]).digest('hex')}, null, 2));
  console.log(JSON.stringify(result, null, 2));
} else if (command === 'progress') {
  const request = notebook;
  console.log(JSON.stringify(unpack(await rpc('tools/call', {
    name: 'get_notebook_session_status', arguments: {request}}))));
  const output = unpack(await rpc('tools/call', {name: 'list_notebook_session_output', arguments: {request}}));
  if (output.log) {
    const entries = JSON.parse(output.log);
    const log = entries.map(e => e.data).join('');
    fs.writeFileSync(`${artifactDir}/model.log`, log);
    console.log(log.split('\n').filter(line => /FOLD|COMPLETE|FAILED|Traceback|Error|SOURCE_AUDIT/.test(line)).slice(-12).join('\n'));
  }
  if (output.files) console.log(JSON.stringify(output.files.map(f => f.file_name ?? f.fileName)));
} else if (command === 'download') {
  if (!['7', '8', '9', '10', '11'].includes(round)) throw new Error('Earlier archives are preserved; use the existing local files');
  if (fs.existsSync(`${artifactDir}/summary.json`) && JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8')).ensemble_review)
    throw new Error('This archive contains consolidated ensembles; use audit instead of overwriting it with remote base predictions');
  const status = await call('get_notebook_session_status', notebook);
  if (!['COMPLETE', 'ERROR'].includes(status.status)) throw new Error(`Notebook status: ${status.status}`);
  const output = await call('list_notebook_session_output', {...notebook, pageSize: 30, hasPageSize: true});
  const allowed = new Set(['experiments.csv', 'predictions.npz', 'summary.json', 'candidates.json', 'submission_best.csv', 'submission_seedbag.csv']);
  const downloaded = new Set();
  for (const file of output.files ?? []) {
    const filename = file.file_name ?? file.fileName;
    if (!allowed.has(filename)) continue;
    if (!file.url || new URL(file.url).protocol !== 'https:') throw new Error('Invalid download URL');
    const response = await fetch(file.url, {signal: AbortSignal.timeout(120000)});
    if (!response.ok) throw new Error(`Download ${filename}: HTTP ${response.status}`);
    fs.writeFileSync(path.join(artifactDir, filename), Buffer.from(await response.arrayBuffer()));
    downloaded.add(filename);
    console.log(`Downloaded ${filename}`);
  }
  for (const filename of ['experiments.csv', 'predictions.npz', 'summary.json'])
    if (!downloaded.has(filename)) throw new Error(`Current remote run did not provide ${filename}`);
  const downloadedSummary = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
  if (smoke || (round === '11' && downloadedSummary.status === 'partial')) {
    console.log(JSON.stringify({status: downloadedSummary.status, error: downloadedSummary.error,
      completed_folds: Object.keys(downloadedSummary.c1_progress ?? {}), note: 'Checkpoint/preflight artifacts only; no submission candidate'}));
  } else {
    if (status.status === 'ERROR' || !downloaded.has('candidates.json') || !downloaded.has('submission_best.csv'))
      recoverCompletedModels(status.status);
    candidates = JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`, 'utf8'));
    validateSubmissions();
  }
} else if (command === 'validate') {
  validateSubmissions();
} else if (command === 'audit') {
  auditPredictions();
} else if (command === 'submit') {
  validateSubmissions();
  const ledgerPath = `${artifactDir}/submissions.json`;
  const ledger = fs.existsSync(ledgerPath) ? JSON.parse(fs.readFileSync(ledgerPath, 'utf8')) : [];
  for (const {model: name, filename, oof_auc} of candidates) {
    if (ledger.some(entry => entry.model === name)) {
      console.log(`Already recorded ${name}; skipping to avoid a duplicate submission.`);
      continue;
    }
    const bytes = fs.readFileSync(path.join(artifactDir, filename));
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
      submissionDescription: `Round ${round}: ${name}; stratified ${round === '1' ? 3 : 5}-fold CV; OOF ${oof_auc ?? 'archived'}`, hasSubmissionDescription: true});
    entry.state = 'submitted';
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    console.log(JSON.stringify(entry));
  }
} else if (command === 'scores') {
  const ledgerPath = `${artifactDir}/submissions.json`;
  const ledger = JSON.parse(fs.readFileSync(ledgerPath, 'utf8'));
  for (const entry of ledger) {
    if (!entry.result?.ref) throw new Error(`Unconfirmed submission: ${entry.model}`);
    entry.scoring = await call('get_competition_submission', {ref: entry.result.ref});
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    console.log(JSON.stringify({model: entry.model, ...entry.scoring}));
  }
} else {
  throw new Error('Usage: tools [regex] | call TOOL (JSON stdin) | launch-api | progress | download | validate | audit | ensemble | self-check | submit | scores | audit-public | review-c1 | watch [--round=1..11] [--split-seed=42|20261104] [--smoke] [--resume]');
}
