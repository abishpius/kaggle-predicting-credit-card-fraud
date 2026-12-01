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
async function readKaggleProgress(request) {
  try {
    return await request();
  } catch (error) {
    if (error.message!=='fetch failed' && !['TimeoutError','AbortError'].includes(error.name) &&
        !/^MCP HTTP (408|429|5\d\d)$/.test(error.message)) throw error;
    await new Promise(resolve=>setTimeout(resolve,1200));
    return request();
  }
}
async function rpc(method, params) {
  const progress = command==='progress';
  const fetchPayload = async () => {
    const response = await fetch('https://www.kaggle.com/mcp', {
      method: 'POST',
      headers: {Authorization: `Bearer ${token}`, Accept: 'application/json, text/event-stream',
        'Content-Type': 'application/json', ...(session ? {'Mcp-Session-Id': session} : {})},
      body: JSON.stringify({jsonrpc: '2.0', id: ++sequence, method, params}),
      signal: AbortSignal.timeout(progress?30000:120000),
    });
    if (!response.ok) throw new Error(`MCP HTTP ${response.status}`);
    session = response.headers.get('Mcp-Session-Id') ?? session;
    return response.text();
  };
  const raw = await (progress?readKaggleProgress(fetchPayload):fetchPayload());
  const payload = raw.startsWith('event:') || raw.startsWith('data:')
    ? JSON.parse(raw.split('\n').find(line => line.startsWith('data:')).slice(5)) : JSON.parse(raw);
  if (payload.error) throw new Error(JSON.stringify(payload.error));
  return payload.result;
}
const args = process.argv.slice(2);
const round = args.find(a => a.startsWith('--round='))?.split('=')[1] ?? '10';
if (!['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round)) throw new Error('Supported rounds:1 through45 and47 through58;46 is local saved-vector research');
const splitSeed = args.find(a => a.startsWith('--split-seed='))?.split('=')[1] ?? (Number(round) >= 10 && !['13', '16'].includes(round) ? '42' : '20261104');
if (!['42', '20261104'].includes(splitSeed)) throw new Error('Unsupported validation regime');
const smoke = args.includes('--smoke');
const resume = args.includes('--resume');
const supersedePreflight = args.includes('--supersede-preflight');
const completeBatch = args.includes('--complete-batch');
if (supersedePreflight && (!['14','54'].includes(round) || !smoke || resume))
  throw new Error('Superseding is limited to a corrected round 14 or 54 resource preflight');
const version = args.find(a => a.startsWith('--version='))?.split('=')[1];
if (version && !/^\d+$/.test(version)) throw new Error('Version must be a positive integer');
const [command, argument] = args.filter(a => !a.startsWith('--round=') && !a.startsWith('--split-seed=') && !a.startsWith('--version=') && !['--smoke', '--resume', '--supersede-preflight', '--complete-batch'].includes(a));
if (completeBatch && (command !== 'watch' || !['14', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '48', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round)))
  throw new Error('Automatic batch completion is limited to the authorized round-14/20/23/27/28 monitors');
if(completeBatch&&['27','28','31','33','35'].includes(round)&&smoke)throw new Error('Automatic new-model handoff monitors the full run; its resource probe must pass the separate full-launch guard first');

if(round==='61'&&(resume||command==='submit'||completeBatch))throw new Error('Use the dedicated E68 audit for the refit comparison');
if(round==='45'&&(smoke||resume||command==='submit'))throw new Error('Secondary meta validation has no competition submission');
if(round==='43'&&(smoke||resume||command==='submit'))throw new Error('Round43 is a label-free partition diagnostic without a competition candidate');
if(round==='42'&&(smoke||resume))throw new Error('Multisource comparison requires independent audit before candidate submission is enabled');
if(['47','59'].includes(round)&&(smoke||resume))throw new Error('E53 requires its frozen paired bundle and full meta CV');
if(round==='48'&&(resume||command==='submit'||completeBatch&&smoke))throw new Error('E54 submission requires its own incremental review; automatic handoff requires full CV');
if(round==='49'&&(resume||completeBatch||command==='submit'))throw new Error('E55 base predictions require measured CPU gates and independent incremental review');
if(round==='50'&&(smoke||resume||completeBatch))throw new Error('E55 fixed incremental stack requires complete audited sources');
if(round==='51'&&(smoke||resume||completeBatch))throw new Error('E54 fixed incremental stack requires complete audited sources');
if(['52','53','54','55','56','57','58','60','62','63'].includes(round)&&resume)throw new Error('Inspect target-encoding checkpoints before implementing an exact completed-fold resume');
if(round==='41'&&(smoke||resume||command==='submit'))throw new Error('Round41 is an inference diagnostic with no competition candidate');
if(round==='40'&&(!smoke||resume||command==='submit'))throw new Error('E46 currently supports only its bounded resource probe');
if(round==='39'&&(smoke||resume))throw new Error('Round39 requires full audited inputs without smoke or resume');
if(round==='31'&&resume)throw new Error('Inspect the saved smooth checkpoints before enabling a resume');
if(round==='38'&&completeBatch)throw new Error('Support probe/full results require explicit audit before automatic handoff is enabled');
if(round==='35'&&(smoke||resume))throw new Error('Negative-only Cleanlab uses the already-proven full-row pipeline; inspect checkpoints before any resume');
if(['31','33','35','38'].includes(round)&&command==='submit')throw new Error('A resource probe has no competition submission');
const newRecipe = ['53','54','55','56','57','58','60','62','63'].includes(round);
const frequencyRecipe = ['55','57'].includes(round);
const cpuFrequency = round==='57';
const pairedRecipe = round==='53' || frequencyRecipe;
const densityRecipe = round==='56';
const sparseDigits = round==='58';
const atypicality = round==='60';
const fourier = round==='62';
const countTree = round==='63';
const denseCorrectionWidth = fourier ? 256 : atypicality ? 16 : 0;
const replayE58 = sparseDigits || countTree || denseCorrectionWidth > 0;
const recipeKind = {'53':'excess_risk','54':'digit_cnn','55':'source_frequency','56':'density_qda','57':'source_frequency','58':'sparse_digits','60':'atypicality','62':'fourier','63':'count_tree'}[round];
const confirmation = (newRecipe || round==='61') && splitSeed !== '42';
if(confirmation && (smoke || command==='submit')) throw new Error('Repeat split is for confirmation only');
const artifactDir = round === '1' ? 'artifacts' : `artifacts/round${round}${smoke ? '/preflight' : confirmation ? '/confirmation' : ''}`;
fs.mkdirSync(artifactDir, {recursive: true});
if (!['audit-refit-policy','audit-new-recipe','prepare-recipe-submission','prepare-amount-submission','prepare-amount-exploratory','audit-target','prepare-target-submissions'].includes(command) && !['prepare-count-inputs','audit-tan','audit-tan-probe','audit-tail','audit-tail-probe','audit-tail-ensembles','prepare-tail-submissions','audit-multisource','prepare-multisource-submissions','audit-support-comparison','prepare-support-submissions','audit-support','prepare-expansion-submissions','audit-expansion','search-cleanlab-members','audit-cleanlab-members','search-cleanlab-logit','audit-cleanlab-logit'].includes(command) && !['validate', 'audit', 'audit-saved-ensembles', 'audit-public-ensembles', 'audit-ranking', 'audit-foundation-ensembles', 'audit-neural-ensembles', 'audit-column-ensembles', 'prepare-new-submissions', 'audit-cleanlab-probe', 'audit-smooth-probe', 'diagnose-ensemble', 'prepare-foundation-submissions', 'prepare-public-submissions', 'prepare-stack-submissions', 'audit-public', 'review-c1', 'prepare-final', 'review-e15', 'review-source', 'prepare-refit', 'search-blends', 'audit-domain', 'review-distill', 'search-student-blends', 'audit-student-blends', 'review-logit', 'watch', 'ensemble', 'self-check'].includes(command))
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
  if (round === '12') notebook.kernelSlug = 'credit-fraud-elastic-solver-verification';
  if (round === '13') notebook.kernelSlug = 'credit-fraud-elastic-historical-confirmation';
  if (round === '14') notebook.kernelSlug = 'credit-fraud-realmlp-c1-five-fold';
  if (round === '15') notebook.kernelSlug = 'credit-fraud-c2-source-teachers';
  if (round === '16') notebook.kernelSlug = 'credit-fraud-c2-source-confirmation';
  if (round === '17') notebook.kernelSlug = 'credit-fraud-c2-full-data-refit';
  if (round === '19') notebook.kernelSlug = 'credit-fraud-train-test-shift-probe';
  if (round === '61') notebook.kernelSlug = smoke ? 'credit-fraud-refit-policy-probe' : 'credit-fraud-refit-policy-cv';
  if (round === '20') notebook.kernelSlug = 'credit-fraud-c2-fold-local-distillation';
  if (round === '21') notebook.kernelSlug = 'credit-fraud-saved-oof-ensembles';
  if (round === '22') notebook.kernelSlug = 'credit-fraud-public-diversity-rank-stacks';
  if (round === '23') notebook.kernelSlug = smoke?'credit-fraud-tabicl-c2-resource-probe':'credit-fraud-tabicl-c2-five-fold';
  if (round === '24') notebook.kernelSlug = 'credit-fraud-pairwise-ranking-stack';
  if (round === '25') notebook.kernelSlug = 'credit-fraud-foundation-incremental-stacks';
  if (round === '26') notebook.kernelSlug = 'credit-fraud-conditional-stack-residuals';
  if (round === '27') notebook.kernelSlug = 'credit-fraud-c2-periodic-neural-residuals';
  if (round === '28') notebook.kernelSlug = 'credit-fraud-column-likelihood-distilgpt2';
  if (round === '29') notebook.kernelSlug = 'credit-fraud-neural-incremental-stacks';
  if (round === '30') notebook.kernelSlug = 'credit-fraud-column-evidence-stacks';
  if (round === '31') notebook.kernelSlug = 'credit-fraud-c2-smooth-interactions';
  if (round === '32') notebook.kernelSlug = 'credit-fraud-smooth-incremental-stacks';
  if (round === '33') notebook.kernelSlug = 'credit-fraud-nested-cleanlab-cv';
  if (round === '34') notebook.kernelSlug = 'credit-fraud-cleanlab-incremental-stacks';
  if (round === '35') notebook.kernelSlug = 'credit-fraud-cleanlab-negative-only';
  if (round === '36') notebook.kernelSlug = 'credit-fraud-cleanlab-negative-stacks';
  if (round === '37') notebook.kernelSlug = 'credit-fraud-expanded-bank-lm7';
  if (round === '39') notebook.kernelSlug = 'credit-fraud-support-incremental-stacks';
  if (round === '40') notebook.kernelSlug = 'credit-fraud-three-leaf-resource-probe';
  if (round === '41') notebook.kernelSlug = 'credit-fraud-fold-inference-diagnostic';
  if (round === '42') notebook.kernelSlug = 'credit-fraud-multisource-stability-stacks';
  if (round === '59') notebook.kernelSlug = 'credit-fraud-new-foundation-pairs';
  if (round === '47') notebook.kernelSlug = 'credit-fraud-missing-family-stack';
  if (countTree) notebook.kernelSlug = smoke ? 'credit-fraud-count-tree-probe' : 'credit-fraud-count-tree-cv';
  if (fourier) notebook.kernelSlug = smoke ? 'credit-fraud-fourier-correction-probe' : 'credit-fraud-fourier-correction-cv';
  if (atypicality) notebook.kernelSlug = smoke ? 'credit-fraud-atypicality-probe' : 'credit-fraud-atypicality-cv';
  if (sparseDigits) notebook.kernelSlug = smoke ? 'credit-fraud-sparse-digits-probe' : 'credit-fraud-sparse-digits-cv';
  if (cpuFrequency) notebook.kernelSlug = smoke ? 'credit-fraud-source-frequency-cpu-probe' : 'credit-fraud-source-frequency-cpu-cv';
  if (densityRecipe) notebook.kernelSlug = smoke ? 'credit-fraud-gaussian-density-probe' : 'credit-fraud-gaussian-density-cv';
  if (round === '55') notebook.kernelSlug = smoke ? 'credit-fraud-source-frequency-probe' : 'credit-fraud-source-frequency-cv';
  if (round === '54') notebook.kernelSlug = smoke ? 'credit-fraud-digit-cnn-probe' : 'credit-fraud-digit-cnn-cv';
  if (round === '53') notebook.kernelSlug = smoke ? 'credit-fraud-excess-risk-probe' : 'credit-fraud-excess-risk-cv';
  if (round === '52') notebook.kernelSlug = smoke ? 'credit-fraud-interaction-te-probe' : 'credit-fraud-interaction-te-cv';
  if (round === '48') notebook.kernelSlug = smoke?'credit-fraud-count-matched-resource-probe':'credit-fraud-count-matched-cv';
  if (round === '49') notebook.kernelSlug = smoke?'credit-fraud-tan-resource-probe':'credit-fraud-tan-cv';
  if (round === '50') notebook.kernelSlug = 'credit-fraud-tan-incremental-stack';
  if (round === '51') notebook.kernelSlug = 'credit-fraud-count-matched-stacks';
  if (round === '43') notebook.kernelSlug = 'credit-fraud-numeric-token-partition-audit';
  if (round === '44') notebook.kernelSlug = smoke?'credit-fraud-token-tail-resource-probe':'credit-fraud-token-tail-cv';
  if (round === '45') notebook.kernelSlug = 'credit-fraud-secondary-meta-validation';
  if (round === '38') notebook.kernelSlug = smoke?'credit-fraud-response-support-probe':'credit-fraud-response-support-cv';
  if (confirmation) notebook.kernelSlug += '-confirmation';
  if (smoke) notebook.kernelSlug = round==='61' ? 'credit-fraud-refit-policy-probe' : countTree ? 'credit-fraud-count-tree-probe' : fourier ? 'credit-fraud-fourier-correction-probe' : atypicality ? 'credit-fraud-atypicality-probe' : sparseDigits ? 'credit-fraud-sparse-digits-probe' : cpuFrequency ? 'credit-fraud-source-frequency-cpu-probe' : densityRecipe ? 'credit-fraud-gaussian-density-probe' : round === '55' ? 'credit-fraud-source-frequency-probe' : round === '54' ? 'credit-fraud-digit-cnn-probe' : round === '53' ? 'credit-fraud-excess-risk-probe' : round === '52' ? 'credit-fraud-interaction-te-probe' : round === '49' ? 'credit-fraud-tan-resource-probe' : round === '48' ? 'credit-fraud-count-matched-resource-probe' : round === '44' ? 'credit-fraud-token-tail-resource-probe' : round === '40' ? 'credit-fraud-three-leaf-resource-probe' : round === '38' ? 'credit-fraud-response-support-probe' : round === '33' ? 'credit-fraud-cleanlab-resource-probe' : round === '31' ? 'credit-fraud-c2-smooth-resource-probe' : round === '28' ? 'credit-fraud-column-lm-resource-probe' : round === '27' ? 'credit-fraud-c2-neural-resource-probe' : round === '23' ? 'credit-fraud-tabicl-c2-resource-probe' : round === '14' ? 'credit-fraud-realmlp-c1-preflight' : 'credit-fraud-c1-preflight';
}
if (version || remote?.executionVersion) {
  notebook.versionLabel = 'v' + (version ?? remote.executionVersion);
  notebook.hasVersionLabel = true;
}
async function call(name, request) {
  const result = unpack(await rpc('tools/call', {name, arguments: {request}}));
  // KernelWorkerStatus.QUEUED is zero and omitted by SDK default serialization.
  if (name === 'get_notebook_session_status' && result && !result.status) result.status = 'QUEUED';
  return result;
}
async function snapshotLiveLog(request) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4000);
  let raw = '';
  try {
    const url = new URL(`https://www.kaggle.com/api/v1/kernels/logs/stream/${encodeURIComponent(request.userName)}/${encodeURIComponent(request.kernelSlug)}`);
    url.searchParams.set('waitForLogsUrlSeconds', '1');
    if (request.versionLabel) url.searchParams.set('versionLabel', request.versionLabel);
    const response = await fetch(url, {headers: {Authorization: `Bearer ${token}`}, signal: controller.signal});
    if (!response.ok) return '';
    const reader = response.body.getReader();
    while (raw.length < 500000) {
      const chunk = await reader.read();
      if (chunk.done) break;
      raw += new TextDecoder().decode(chunk.value);
    }
  } catch { /* Live logs are optional; batch status remains authoritative. */ }
  finally { clearTimeout(timer); controller.abort(); }
  return raw.split('\n').filter(line => line.startsWith('data:')).flatMap(line => {
    try { return [JSON.parse(line.slice(5)).data ?? '']; } catch { return []; }
  }).join('');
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
  const zip = Buffer.isBuffer(filename) ? filename : fs.readFileSync(filename);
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
    if (raw.length !== zip.readUInt32LE(offset + 24) || zlib.crc32(raw) !== zip.readUInt32LE(offset + 16))
      throw new Error('Prediction archive size/CRC check failed: ' + name);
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

async function completeNeuralBatch(runChild,state,comparisonRound='29') {
  if(!['29','30','32','34','36'].includes(comparisonRound))throw new Error('Unsupported incremental handoff');
  const dir=`artifacts/round${comparisonRound}`,label=comparisonRound==='29'?'neural':comparisonRound==='30'?'column_evidence':comparisonRound==='32'?'smooth':'cleanlab';
  if(fs.existsSync(`${dir}/remote.json`))throw new Error('Incremental comparison already recorded; inspect its existing session instead of launching a duplicate');
  state(`launching_${label}_incremental_comparison`);
  console.log(runChild('launch-api',comparisonRound,{smoke:false,version:undefined}));
  let complete=false;
  for(let poll=0;poll<90;poll++) {
    const output=runChild('progress',comparisonRound,{smoke:false,version:undefined}),status=JSON.parse(output.split(/\r?\n/)[0]).status;
    state(`awaiting_${label}_incremental_comparison`,{comparison_round:Number(comparisonRound),remote_status:status,poll});
    if(status==='COMPLETE'){complete=true;break;}
    if(!['RUNNING','QUEUED'].includes(status))throw new Error('Incremental comparison needs review: '+status);
    await new Promise(resolve=>setTimeout(resolve,45000));
  }
  if(!complete)throw new Error(`Observation window ended; inspect the same round${comparisonRound} session without relaunching it`);
  state(`auditing_${label}_incremental_comparison`);
  console.log(runChild('download',comparisonRound,{smoke:false,version:undefined}));
  console.log(runChild('reconcile-ensemble-sources',comparisonRound,{smoke:false,version:undefined}));
  console.log(runChild('prepare-new-submissions',comparisonRound,{smoke:false,version:undefined}));
  const summary=JSON.parse(fs.readFileSync(`${dir}/summary.json`)),review=summary.new_submission_review;
  const proof=comparisonRound==='29'?summary.neural_ensemble_audit:comparisonRound==='30'?summary.column_evidence_audit:comparisonRound==='32'?summary.smooth_ensemble_audit:comparisonRound==='36'?summary.negative_cleanlab_ensemble_audit:summary.cleanlab_ensemble_audit;
  if(!review?.authorization||!proof?.frozen_inputs_and_source_verified)throw new Error('Incremental comparison audit/decision missing');
  if(!review.candidates.length) {
    state(`${label}_comparison_complete_no_promotion`,{submitted:false,comparison_round:Number(comparisonRound),review_file:`${dir}/summary.json`});
    return;
  }
  state(`submitting_locked_${label}_candidates`,{comparison_round:Number(comparisonRound),count:review.candidates.length});
  console.log(runChild('submit',comparisonRound,{smoke:false,version:undefined}));
  for(let poll=0;poll<20;poll++) {
    console.log(runChild('scores',comparisonRound,{smoke:false,version:undefined}));
    const ledger=JSON.parse(fs.readFileSync(`${dir}/submissions.json`));
    if(ledger.length===review.candidates.length&&ledger.every(e=>e.result?.ref&&e.scoring?.status==='COMPLETE')) {
      const results=ledger.map(e=>({model:e.model,ref:e.result.ref,public_score:e.scoring.public_score,sha256:e.sha256}));
      state(`${label}_submissions_complete`,{submitted:true,comparison_round:Number(comparisonRound),results});return;
    }
    if(ledger.some(e=>/ERROR|FAIL|CANCEL/.test(e.scoring?.status??'')))throw new Error('Incremental submission scoring failed; inspect existing ledger');
    state(`awaiting_${label}_submission_scoring`,{comparison_round:Number(comparisonRound),poll});
    await new Promise(resolve=>setTimeout(resolve,45000));
  }
  throw new Error('Incremental submissions still awaiting scores; retain existing refs and do not resubmit');
}
async function completeNewRecipe(runChild,state) {
  const audit = JSON.parse(fs.readFileSync(`${artifactDir}/recipe_audit.json`));
  if (!audit.points.blend.primary_pass) {
    state('completed_below_promotion_screen',{result:audit.points});
    return;
  }
  state('confirming_on_second_split',{result:audit.points,split_seed:20261104});
  const confirmOptions={smoke:false,splitSeed:'20261104',version:undefined};
  for (const recipe of round==='54'?['53','54']:[round]) {
    const dir=`artifacts/round${recipe}/confirmation`;
    fs.mkdirSync(dir,{recursive:true});
    const stamp=dir+'/recipe_audit.json', lease=dir+'/monitor.lock';
    const until=Date.now()+6.5*60*60*1000;
    while (!fs.existsSync(stamp)) {
      let fd;
      try { fd=fs.openSync(lease,'wx'); }
      catch (error) {
        if(error.code!=='EEXIST'||Date.now()>until)throw error;
        await new Promise(resolve=>setTimeout(resolve,45000));
        continue;
      }
      try {
        fs.writeFileSync(fd,String(process.pid));
        if (!fs.existsSync(stamp)) {
          if (!fs.existsSync(dir+'/remote.json'))console.log(runChild('launch-api',recipe,confirmOptions));
          console.log(runChild('watch',recipe,{...confirmOptions,timeout:6.6*60*60*1000}));
          if (!fs.existsSync(stamp))throw new Error('Confirmation stopped before its audited outputs');
        }
      } finally {
        fs.closeSync(fd);
        fs.unlinkSync(lease);
      }
    }
  }
  try { console.log(runChild('prepare-recipe-submission')); }
  catch (error) {
    if (!String(error).includes('gain did not repeat')) throw error;
    state('confirmation_below_control',{result:audit.points});return;
  }
  if (fourier || countTree) {
    state('confirmed_candidate_prepared');
    return;
  }
  state('submitting_confirmed_blend');
  console.log(runChild('submit'));
  for (let poll=0;poll<30;poll++) {
    console.log(runChild('scores'));
    const [entry]=JSON.parse(fs.readFileSync(`${artifactDir}/submissions.json`));
    if (entry.scoring?.status==='COMPLETE') {
      const [lock]=JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`));
      if (!entry.scoring.public_score || entry.sha256!==lock.sha256 ||
          entry.scoring.ref!==entry.result.ref || entry.scoring.file_name!==lock.filename ||
          Number(entry.scoring.total_bytes)!==fs.statSync(`${artifactDir}/${lock.filename}`).size ||
          Date.parse(entry.scoring.date)<Date.parse(lock.locked_at))
        throw new Error('Kaggle scoring or locked submission bytes differ');
      state('confirmed_submission_complete',{ref:entry.result.ref,public_auc:Number(entry.scoring.public_score),lock});
      return;
    }
    if (['ERROR','INVALID','CANCELLED'].includes(entry.scoring?.status)) throw new Error('Kaggle scoring error');
    await new Promise(resolve=>setTimeout(resolve,15000));
  }
  throw new Error('Scoring pending. Follow the recorded submission reference.');
}

function prepareRecipeSubmission(verifyOnly=false) {
  if (!newRecipe||smoke||confirmation) throw new Error('Use primary recipe results');
  const audit=auditNewRecipe();
  if (!audit.points.blend.primary_pass) throw new Error('Primary blend falls below the planned promotion screen');
  const readRepeat=(n)=>{
    const dir=`artifacts/round${n}/confirmation`;
    const a=JSON.parse(fs.readFileSync(dir+'/recipe_audit.json'));
    const r=JSON.parse(fs.readFileSync(dir+'/remote.json'));
    if(a.round!==n||a.seed!==20261104||a.source_sha256!==r.pipeline_sha256 ||
       a.source_sha256!==JSON.parse(fs.readFileSync(`artifacts/round${n}/preflight/remote.json`)).pipeline_sha256)
      throw new Error('Repeat split audit or source mismatch');
    return {audit:a,foldSha:JSON.parse(fs.readFileSync(dir+'/summary.json')).fold_sha256};
  };
  const current=readRepeat(round), control=round==='54'?readRepeat('53'):current;
  const kind=recipeKind;
  const confirmationGain=current.audit.points[kind].auc-control.audit.points[replayE58?'excess_risk':densityRecipe?'density_diagonal':'interaction_te'].auc;
  if(current.foldSha!==control.foldSha||!(confirmationGain>0)||
     (countTree&&!(current.audit.points.count_tree.auc>current.audit.points.raw_tree.auc)))
    throw new Error('The gain did not repeat against the fold-matched internal control');
  const z=readPredictionArchive(`${artifactDir}/predictions.npz`);
  const reference=readPredictionArchive('artifacts/round42/predictions.npz');
  const p=z[`r${round}_${kind}_test`],b=reference.r42_rank_mild_test;
  const test=Float32Array.from(b,(v,i)=>Math.fround(Math.fround(Math.fround(.9)*v)+Math.fround(Math.fround(.1)*p[i])));
  const model=`r${round}_${kind}_w10`,filename=`submission_${model}.csv`;
  const body='id,is_fraud\r\n'+Array.from(z.test_id,(id,i)=>`${id},${test[i].toFixed(10)}\r\n`).join('');
  const hash=crypto.createHash('sha256').update(body).digest('hex');
  if(verifyOnly || candidates.length) {
    if(candidates.length!==1||candidates[0].model!==model||candidates[0].filename!==filename||
       candidates[0].sha256!==hash||fs.readFileSync(`${artifactDir}/${filename}`,'utf8')!==body)
      throw new Error('Locked recipe submission differs from verified blend');
  } else {
    candidates=[{model,filename,sha256:hash,oof_auc:audit.points.blend.auc,confirmation_gain:confirmationGain,
      locked_at:new Date().toISOString(),
      description:`90% round42 stack + 10% ${kind}. Five-fold seed42 OOF ${audit.points.blend.auc.toFixed(10)}. Internal repeat-split native gain ${confirmationGain.toFixed(10)}. GPT2 Masaya Kawamata and Chris Deotte CC BY 4.0.`}];
    fs.writeFileSync(`${artifactDir}/${filename}`,body);
    fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  }
  validateSubmissions({[model+'_test']:test});
}

async function prepareAmountSubmission(verifyOnly=false, exploratory=false) {
  if(round!=='53'||smoke||confirmation) throw new Error('E62 requires the primary excess-risk archive');
  auditNewRecipe();
  const load=file=>JSON.parse(fs.readFileSync(file,'utf8'));
  const primary=readPredictionArchive('artifacts/round53/predictions.npz');
  const repeat=readPredictionArchive('artifacts/round53/confirmation/predictions.npz');
  const champion=readPredictionArchive('artifacts/round42/predictions.npz');
  const primarySummary=load('artifacts/round53/summary.json');
  const repeatSummary=load('artifacts/round53/confirmation/summary.json');
  const repeatAudit=load('artifacts/round53/confirmation/recipe_audit.json');
  const repeatManifest=load('artifacts/round53/confirmation/remote.json');
  if (repeatAudit.round!=='53'||repeatAudit.seed!==20261104||repeatSummary.status!=='complete'||
      repeatSummary.split_seed!==20261104||repeatAudit.source_sha256!==repeatManifest.pipeline_sha256||
      repeatAudit.source_sha256!==primarySummary.code_sha256||repeatSummary.code_sha256!==repeatAudit.source_sha256||
      repeatSummary.fold_sha256===primarySummary.fold_sha256||
      crypto.createHash('sha256').update(Buffer.from(repeat.fold)).digest('hex')!==repeatSummary.fold_sha256)
    throw new Error('E62 confirmation did not refit the frozen model on the alternate outer split');
  for(const key of ['train_id','test_id','target'])
    if(repeat[key].length!==primary[key].length||!repeat[key].every((v,i)=>v===primary[key][i]))
      throw new Error('E62 confirmation row IDs or labels differ');
  const readline=await import('node:readline');
  async function amounts(split,ids) {
    const stream=fs.createReadStream(`data/${split}.csv`);
    const hash=crypto.createHash('sha256'), out=new Float64Array(ids.length);
    stream.on('data',part=>hash.update(part));
    let width=0,row=0;
    for await(const line of readline.createInterface({input:stream,crlfDelay:Infinity})) {
      const fields=line.split(',');
      if(!width){
        if(fields[0]!=='id'||fields[1]!=='amount_usd')throw new Error('E62 data columns differ');
        width=fields.length;continue;
      }
      if(row>=ids.length||fields.length!==width||fields[0]!==String(ids[row])||
         !fields[1]||!Number.isFinite(Number(fields[1]))) throw new Error('E62 raw amount alignment failed');
      out[row++]=Number(fields[1]);
    }
    if(row!==ids.length||hash.digest('hex')!==primarySummary.fingerprints[split])
      throw new Error('E62 dataset fingerprint differs');
    return out;
  }
  const raw=await amounts('train',primary.train_id);
  const mix=(base,extra,x)=>Float32Array.from(base,(v,i)=>{
    const w=x===null||x[i]<100?.1:Math.max(0,.1*(250-x[i])/150);
    return Math.fround(Math.fround(Math.fround(1-w)*v)+Math.fround(Math.fround(w)*extra[i]));
  });
  function compare(base,extra,fold) {
    const tapered=mix(base,extra,raw), fixed=mix(base,extra,null), y=primary.target;
    const auc=rocAuc(y,tapered), gain=auc-rocAuc(y,base);
    const fixedGain=auc-rocAuc(y,fixed);
    const groups=Array.from({length:5},()=>[]);
    fold.forEach((f,i)=>groups[f].push(i));
    const deltas=groups.map(ids=>rocAuc(y,tapered,ids)-rocAuc(y,base,ids));
    return {auc,gain,gain_vs_fixed:fixedGain,fold_deltas:deltas,fold_wins:deltas.filter(v=>v>0).length};
  }
  const original=compare(champion.r42_rank_mild_oof,primary.r53_excess_risk_oof,primary.fold);
  const confirmed=compare(repeat.r53_interaction_te_oof,repeat.r53_excess_risk_oof,repeat.fold);
  const repeatedNativeGain=repeatAudit.points.excess_risk.auc-repeatAudit.points.interaction_te.auc;
  const primaryPassed=original.gain>=.00005&&original.fold_wins>=4&&original.gain_vs_fixed>0;
  const improvedControl=confirmed.gain>0&&repeatedNativeGain>0;
  const passed=primaryPassed&&improvedControl&&confirmed.gain_vs_fixed>0;
  const exploratoryEligible=primaryPassed&&improvedControl&&!passed;
  const review={experiment:'E62',original,confirmed,repeated_native_gain:repeatedNativeGain,passed,exploratoryEligible};
  fs.writeFileSync('artifacts/e62_amount_confirmation.json',JSON.stringify(review,null,2)+'\n');
  console.log(JSON.stringify(review));
  if(!(passed||exploratory&&exploratoryEligible))
    throw new Error('E62 did not meet the required alternate-fold evidence for this submission mode');
  const test=mix(champion.r42_rank_mild_test,primary.r53_excess_risk_test,await amounts('test',primary.test_id));
  const model='r53_amount_taper',filename=`submission_${model}.csv`;
  const contents='id,is_fraud\r\n'+Array.from(primary.test_id,(id,i)=>`${id},${test[i].toFixed(10)}\r\n`).join('');
  const sha256=crypto.createHash('sha256').update(contents).digest('hex');
  if(verifyOnly||candidates.length) {
    if(candidates.length!==1||candidates[0].model!==model||candidates[0].filename!==filename||
       candidates[0].sha256!==sha256||Boolean(candidates[0].research_only)!==exploratory||
       fs.readFileSync(`${artifactDir}/${filename}`,'utf8')!==contents)
      throw new Error('E62 locked submission differs from the audited blend');
  } else {
    candidates=[{model,filename,sha256,oof_auc:original.auc,repeat_gain:confirmed.gain,
      locked_at:new Date().toISOString(),research_only:exploratory,
      description:`E62 fixed amount-tapered excess-risk blend. OOF ${original.auc.toFixed(10)}. ${exploratory
        ? 'Exploratory: positive repeat gain against the matched control; taper increment did not repeat.'
        : 'Confirmed on fresh outer folds.'} GPT2 Masaya Kawamata and Chris Deotte CC BY 4.0.`}];
    fs.writeFileSync(`${artifactDir}/${filename}`,contents);
    fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  }
  validateSubmissions({[model+'_test']:test});
}

async function completeTargetBatch(runChild,state) {
  state('auditing_target_cv');console.log(runChild('audit-target'));
  let s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));
  if(!s.target_submission_review){state('preparing_two_fixed_target_blends');console.log(runChild('prepare-target-submissions'));}
  state('submitting_fixed_exploratory_target_blends');console.log(runChild('submit'));
  for(let poll=0;poll<30;poll++) {
    console.log(runChild('scores'));
    const ledger=JSON.parse(fs.readFileSync(`${artifactDir}/submissions.json`));
    if(ledger.some(v=>['ERROR','INVALID','CANCELLED'].includes(v.scoring?.status)))throw new Error('Target submission scoring failed; retain refs and inspect');
    if(ledger.length===2&&ledger.every(v=>v.scoring?.status==='COMPLETE'&&Number.isFinite(Number(v.scoring.public_score)))) {
      s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));const review=s.target_submission_review;
      const acceptance=ledger.map(v=>{
        const c=review.candidates.find(c=>c.model===v.model),bytes=fs.readFileSync(`${artifactDir}/${c.filename}`);
        if(v.sha256!==c.sha256||crypto.createHash('sha256').update(bytes).digest('hex')!==c.sha256||
           Number(v.scoring.total_bytes)!==bytes.length||Date.parse(review.locked_before_public_scoring_at)>=Date.parse(v.submitted_at))throw new Error('Target submitted bytes or pre-score lock mismatch');
        return {model:v.model,ref:v.result.ref,filename:c.filename,sha256:c.sha256,public_auc:Number(v.scoring.public_score),public_delta_vs42:Number(v.scoring.public_score)-.95225,original_promotion_gate_passed:c.original_promotion_gate_passed};
      });
      const result={status:'exploratory_submissions_complete',verified_at:new Date().toISOString(),results:acceptance,prior_champion:{round:42,public_auc:.95225},research_only:true};
      s.target_submission_acceptance=result;fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));
      const r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));r.finalization=result;fs.writeFileSync(`${artifactDir}/remote.json`,JSON.stringify(r,null,2));
      state(result.status,result);return;
    }
    state('awaiting_target_submission_scores',{refs:ledger.map(v=>v.result?.ref)});
    await new Promise(resolve=>setTimeout(resolve,15000));
  }
  throw new Error('Scoring still pending; follow recorded refs without resubmitting');
}

async function completeCountBatch(runChild,state) {
  const dir='artifacts/round51',options={smoke:false,version:undefined,completeBatch:false};
  state('auditing_countmatched_full_cv');console.log(runChild('audit-tail'));
  if(!fs.existsSync(`${dir}/remote.json`)) {
    state('launching_frozen_countmatched_comparison');console.log(runChild('launch-api','51',options));
  } else {
    const status=JSON.parse(runChild('progress','51',options).split(/\r?\n/)[0]).status;
    if(!['RUNNING','QUEUED','COMPLETE'].includes(status))throw new Error('Inspect existing51; comparison is '+status+'; no duplicate launch');
  }
  let summary=fs.existsSync(`${dir}/summary.json`)?JSON.parse(fs.readFileSync(`${dir}/summary.json`)):null;
  if(summary?.status!=='complete') {
    state('monitoring_existing_countmatched_comparison');
    console.log(runChild('watch','51',{...options,timeout:6.6*60*60*1000}));
  }
  console.log(runChild('reconcile-ensemble-sources','51',options));
  summary=JSON.parse(fs.readFileSync(`${dir}/summary.json`));
  console.log(runChild(summary.new_submission_review?'audit-multisource':'prepare-multisource-submissions','51',options));
  summary=JSON.parse(fs.readFileSync(`${dir}/summary.json`));const review=summary.new_submission_review;
  if(summary.status!=='complete'||!review?.authorization||!summary.multisource_audit)throw new Error('Complete audited count-policy decision required');
  const status=!review.candidates.length?'complete_no_promotion':review.requires_secondary_outer_validation&&!review.secondary_outer_validation_passed?'requires_secondary_outer_validation':'requires_final_submission_acceptance';
  const result={status,verified_at:new Date().toISOString(),comparison_round:51,submitted:false,candidates:review.candidates.map(c=>c.model),review_file:`${dir}/summary.json`};
  for(const file of [`${artifactDir}/remote.json`,`${dir}/remote.json`]) {
    const manifest=JSON.parse(fs.readFileSync(file));manifest.finalization=result;fs.writeFileSync(file,JSON.stringify(manifest,null,2));
  }
  state(status,result);
}

async function completeTailBatch(runChild,state) {
  function finish(status,details={}) {
    const p=`${artifactDir}/remote.json`,r=JSON.parse(fs.readFileSync(p));
    r.finalization={status,verified_at:new Date().toISOString(),...details};fs.writeFileSync(p,JSON.stringify(r,null,2));state(status,details);
  }
  state('auditing_token_tail_full_cv');console.log(runChild('audit-tail'));
  const initial=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));
  if(!initial.new_submission_review){state('preparing_fixed_tail_comparisons');console.log(runChild('prepare-tail-submissions'));}
  else console.log(runChild('audit-tail-ensembles'));
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),review=s.new_submission_review;
  if(!review?.authorization)throw new Error('Tail comparison review not locked');
  const probe=JSON.parse(fs.readFileSync('artifacts/round44/preflight/summary.json')).resource_probe;
  const seedSeconds=300+2*Math.max(0,probe.full_seconds_projection-300);
  if(!Number.isFinite(seedSeconds)||seedSeconds<=0)throw new Error('Encoding-seed resource decision lacks measured timing');
  const seedDecision={two_additional_seeds_conservative_seconds:seedSeconds,maximum_seconds:10800,
    decision:seedSeconds>10800?'defer_resource_gate':'requires_encoding_seed_followup',
    note:'Uses the measured dual-model experiment as a conservative upper bound for each selected single-model seed. Failure to certify the budget is not proof that a dedicated one-model probe cannot fit.'};
  if(review.requires_secondary_outer_validation&&!review.secondary_outer_validation_passed) {
    finish('requires_secondary_outer_validation',{submitted:false,review_file:`${artifactDir}/summary.json`,reason:'A newly engineered internal tail model qualifies; repeat actual outer CV against its matching control before promotion.'});return;
  }
  if(!review.candidates.length) {
    finish(seedSeconds>10800?'complete_no_promotion':'requires_encoding_seed_followup',{submitted:false,baseline:review.baseline,E51:seedDecision});return;
  }
  state('submitting_locked_tail_candidates');console.log(runChild('submit'));
  for(let poll=0;poll<20;poll++) {
    console.log(runChild('scores'));
    const ledger=JSON.parse(fs.readFileSync(`${artifactDir}/submissions.json`));
    const verified=review.candidates.map(c=>{
      const e=ledger.find(v=>v.model===c.model);
      if(!e?.result?.ref||e.scoring?.status!=='COMPLETE')return null;
      if(!Number.isFinite(Number(e.scoring.public_score))||Number(e.scoring.public_score)<0||Number(e.scoring.public_score)>1||Number(e.scoring.ref)!==Number(e.result.ref)||e.sha256!==c.sha256||crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==c.sha256||Number(e.scoring.total_bytes)!==fs.statSync(`${artifactDir}/${c.filename}`).size||Date.parse(review.locked_before_public_scoring_at)>Date.parse(e.submitted_at))throw new Error('Scored tail submission differs from locked file');
      return {model:c.model,ref:e.result.ref,public_auc:Number(e.scoring.public_score),sha256:c.sha256};
    });
    if(verified.every(Boolean)) {
      const updated=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));updated.submission_acceptance={status:'complete',verified_at:new Date().toISOString(),pre_score_locks_and_csv_hashes_verified:true,submissions:verified,baseline:review.baseline};fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(updated,null,2));
      finish(seedSeconds>10800?'submission_complete':'submission_complete_pending_seed_followup',{submissions:verified,baseline:review.baseline,E51:seedDecision});return;
    }
    if(ledger.some(e=>['ERROR','CANCELLED','FAILED'].includes(e.scoring?.status)))throw new Error('Tail submission scoring failed; retain its reference');
    state('awaiting_tail_submission_scores',{poll});await new Promise(resolve=>setTimeout(resolve,45000));
  }
  throw new Error('Tail submissions still scoring; retain refs and do not resubmit');
}

async function watchC1() {
  if (!['11', '14', '15', '16', '17', '19', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round) || (!['14','23','27','28','31','33','38','40','44','48','49','52','53','54','55','56','57','58','60','61','62','63'].includes(round) && smoke) || resume)
    throw new Error('Watch the round-11 batch or round-14 resource/full-CV run');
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
  function runChild(command, whichRound = round, options = {}) {
    const childSmoke = options.smoke ?? smoke;
    const childVersion = Object.hasOwn(options, 'version') ? options.version : version;
    const result = spawnSync(process.execPath, ['kaggle.mjs', command, `--round=${whichRound}`,
      ...(['53','54','55','56','57','58','60','61','62','63'].includes(whichRound)?[`--split-seed=${options.splitSeed ?? splitSeed}`]:[]),
      ...(childSmoke ? ['--smoke'] : []), ...(childVersion ? [`--version=${childVersion}`] : []),
      ...(options.completeBatch ? ['--complete-batch'] : [])],
      {encoding: 'utf8', windowsHide: true, timeout: options.timeout ?? 300000, maxBuffer: 8 * 1024 * 1024});
    if (result.status !== 0) throw new Error(`${command} failed: ${String(result.stderr || result.stdout || result.error).slice(-2000)}`);
    return result.stdout;
  }
  try {
    state('monitoring');
    while (Date.now() - started < (round==='28'?10:6.5) * 60 * 60 * 1000) {
      const output = runChild('progress');
      const status = JSON.parse(output.split(/\r?\n/)[0]).status;
      state('monitoring', {remote_status: status, status_changed: status !== lastStatus});
      lastStatus = status;
      if (['CANCEL_REQUESTED', 'CANCEL_ACKNOWLEDGED'].includes(status)) {
        state('cancelled', {remote_status: status});
        return;
      }
      if (status === 'COMPLETE' || status === 'ERROR') {
        state('retrieving', {remote_status: status});
        console.log(runChild('download'));
        const summary = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
        if (smoke) {
          if (summary.status !== 'smoke_complete') throw new Error(`Preflight failed: ${summary.error ?? status}`);
          if(round==='61'){
            console.log(runChild('audit-refit-policy'));
            state('refit_cost_measured');
            return;
          }
          if(newRecipe) {
            console.log(runChild('audit-new-recipe'));
            state('resource_probe_complete',{resource_probe:summary.resource_probe});
            if (!completeBatch || !summary.resource_probe?.gate_passed) return;
            const fullPath=`artifacts/round${round}/remote.json`;
            const full=fs.existsSync(fullPath)?JSON.parse(fs.readFileSync(fullPath,'utf8')):null;
            const sparseReplayRepair=sparseDigits&&full?.monitoring?.phase==='needs_attention'&&
              full.monitoring.error?.includes('Archived E58 prediction replay')&&
              full.pipeline_sha256!==summary.code_sha256;
            if(!full||sparseReplayRepair)
              console.log(runChild('launch-api',round,{smoke:false,version:undefined}));
            state('full_recipe_cv_launched');
            console.log(runChild('watch',round,{smoke:false,version:undefined,completeBatch:true,timeout:6.6*60*60*1000}));
            state('full_recipe_monitor_finished');
            return;
          }
          if(round==='52') {
            console.log(runChild('audit-target'));
            if(!summary.resource_probe?.gate_passed){state('complete_resource_rejection',{submitted:false,resource_probe:summary.resource_probe});return;}
            state('resource_probe_complete',{resource_probe:summary.resource_probe,submitted:false});
            if(completeBatch) {
              if(fs.existsSync('artifacts/round52/remote.json'))throw new Error('Full52 exists; follow its session instead of relaunching');
              console.log(runChild('launch-api','52',{smoke:false,version:undefined}));
              state('full_target_cv_launched',{full_manifest:'artifacts/round52/remote.json'});
              console.log(runChild('watch','52',{smoke:false,version:undefined,completeBatch:true,timeout:6.6*60*60*1000}));
              state('full_target_monitor_finished');
            }
            return;
          }
          if(round==='31')console.log(runChild('audit-smooth-probe'));
          if(round==='33')console.log(runChild('audit-cleanlab-probe'));
          if(round==='48')console.log(runChild('audit-tail-probe'));
          if(round==='49')console.log(runChild('audit-tan-probe'));
          state('resource_probe_complete', {resource_probe: summary.resource_probe, submitted: false});
          if(completeBatch&&round==='44') {
            console.log(runChild('audit-tail-probe'));
            const proof=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).token_tail_audit;
            if(!proof.resource_gate_passed){state('complete_resource_rejection',{submitted:false,resource_probe:summary.resource_probe});return;}
            if(fs.existsSync('artifacts/round44/remote.json'))throw new Error('Full tail run already recorded; inspect it instead of launching a duplicate');
            state('launching_verified_token_tail_cv');console.log(runChild('launch-api',round,{smoke:false,version:undefined}));
            state('full_token_tail_monitor_active');console.log(runChild('watch',round,{smoke:false,version:undefined,completeBatch:true,timeout:6.6*60*60*1000}));
            const full=JSON.parse(fs.readFileSync('artifacts/round44/remote.json'));state('token_tail_batch_monitor_finished',{full_finalization:full.finalization});return;
          }
          if (completeBatch && round === '23') {
            if (fs.existsSync('artifacts/round23/remote.json'))
              throw new Error('Full TabICL run already recorded; refusing an automatic duplicate launch');
            state('validating_and_launching_foundation_cv');
            // The child enforces every measured resource/source gate before SaveKernel.
            console.log(runChild('launch-api', round, {smoke: false, version: undefined}));
            state('full_foundation_monitor_active', {full_manifest: 'artifacts/round23/remote.json'});
            console.log(runChild('watch', round, {smoke: false, version: undefined, timeout: 6.6 * 60 * 60 * 1000}));
            const full = JSON.parse(fs.readFileSync('artifacts/round23/remote.json', 'utf8'));
            state('foundation_monitor_finished', {full_monitoring: full.monitoring});
            return;
          }
          if (completeBatch) {
            const probe = summary.resource_probe;
            const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
            const currentSource = fs.readFileSync('model.py', 'utf8').replace(/\r\n?/g, '\n');
            const frozenSource = manifest.pipelineSource.replace(/\r\n?/g, '\n');
            const hash = crypto.createHash('sha256').update(frozenSource.split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
            if (currentSource !== frozenSource || hash !== summary.code_sha256 ||
                summary.split_seed !== 42 || summary.realmlp_config.n_ens !== 4 ||
                !probe.no_validation_refit_interface_passed || probe.rows !== 170000 || probe.members !== 4 ||
                !(probe.gpu_total_bytes > 0) || !(probe.full_row_linear_memory_projection > 0) ||
                probe.full_row_linear_memory_projection > .8 * probe.gpu_total_bytes ||
                !Number.isFinite(probe.full_epoch_seconds_linear_projection))
              throw new Error('Resource, source or interface gate requires review before full CV');
            if (fs.existsSync('artifacts/round14/remote.json'))
              throw new Error('Full E15 run already recorded; refusing an automatic duplicate launch');
            state('launching_full_cv', {resource_probe: probe, source_verified: true});
            console.log(runChild('launch-api', round, {smoke: false, version: undefined}));
            state('full_cv_monitor_active', {full_manifest: 'artifacts/round14/remote.json'});
            console.log(runChild('watch', round, {smoke: false, version: undefined,
              completeBatch: true, timeout: 6.6 * 60 * 60 * 1000}));
            const full = JSON.parse(fs.readFileSync('artifacts/round14/remote.json', 'utf8'));
            state('batch_monitor_finished', {full_monitoring: full.monitoring});
          }
          return;
        }
        if(['38','44','48'].includes(round)&&!smoke&&status==='COMPLETE'&&summary.status==='complete') {
          if(round==='44'&&completeBatch){await completeTailBatch(runChild,state);return;}
          if(round==='48'&&completeBatch){await completeCountBatch(runChild,state);return;}
          state('support_cv_complete_pending_independent_audit',{submitted:false,review_file:`${artifactDir}/summary.json`});return;
        }
        if(round==='61'&&status==='COMPLETE'&&summary.status==='complete'){
          console.log(runChild('audit-refit-policy'));
          state('refit_comparison_audited');
          return;
        }
        if(newRecipe && status==='COMPLETE' && summary.status==='complete') {
          console.log(runChild('audit-new-recipe'));
          state('recipe_cv_audited');
          if(completeBatch && !confirmation) await completeNewRecipe(runChild,state);
          return;
        }
        if(round==='52'&&!smoke&&status==='COMPLETE'&&summary.status==='complete'&&completeBatch){await completeTargetBatch(runChild,state);return;}
        if(['47','49','50','51','52','53','54','55','56','57','58','59','60','61','62','63'].includes(round)&&status==='COMPLETE'&&summary.status==='complete') {
          state('missing_family_complete_pending_independent_audit',{submitted:false,review_file:`${artifactDir}/summary.json`});return;
        }
        if (summary.status === 'partial' || (['33','35'].includes(round)&&status==='ERROR'&&summary.status!=='complete')) {
          const completed = Object.keys(summary.c1_progress ?? {}).length;
          if (round!=='52' && status === 'ERROR' && /TimeoutError/.test(summary.error ?? '') && completed > 0 && retries < 2) {
            retries++;
            state('resuming_budget_timeout', {completed_folds: completed});
            const result = spawnSync(process.execPath, ['kaggle.mjs', 'launch-api', `--round=${round}`, '--resume'],
              {encoding: 'utf8', windowsHide: true, timeout: 180000, maxBuffer: 1024 * 1024});
            if (result.status !== 0) throw new Error('Checkpoint resume failed: ' + String(result.stderr || result.stdout).slice(-1500));
            console.log(result.stdout);
            lastStatus = null;
          } else {
            throw new Error(`Batch needs review: ${summary.error ?? status}; completed folds=${completed}`);
          }
        } else {
          if (['23','27','28','31','33','35'].includes(round)) {
            state('auditing_completed_new_base_model');
            console.log(runChild('audit'));
            if(['27','28','31','33','35'].includes(round)&&completeBatch) {
              await completeNeuralBatch(runChild,state,round==='27'?'29':round==='28'?'30':round==='31'?'32':round==='35'?'36':'34');return;
            }
            state('complete', {submitted: false, review_file: `${artifactDir}/summary.json`,
              note: 'Complete five-fold foundation predictions await incremental ensemble review'});
            return;
          }
          if (round === '20') {
            state('auditing_distillation');
            console.log(runChild('audit'));
            if (completeBatch) {
              state('reviewing_fixed_distillation_blends');
              console.log(runChild('review-distill'));
              const reviewed = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
              if (reviewed.distillation_review.promoted_candidates.length === 1) {
                state('submitting_validated_candidate');
                console.log(runChild('audit'));
                console.log(runChild('submit'));
                for (let poll = 0; poll < 20; poll++) {
                  console.log(runChild('scores'));
                  const ledger = JSON.parse(fs.readFileSync(`${artifactDir}/submissions.json`, 'utf8'));
                  if (ledger.length === 1 && ledger[0].scoring?.status === 'COMPLETE') {
                    state('submission_complete', {submitted: true, ref: ledger[0].result.ref,
                      public_score: ledger[0].scoring.public_score, sha256: ledger[0].sha256});
                    return;
                  }
                  if (ledger.some(e => /ERROR|FAIL|CANCEL/.test(e.scoring?.status ?? '')))
                    throw new Error('Kaggle submission scoring failed; inspect the saved ledger');
                  state('awaiting_submission_scoring', {poll});
                  await new Promise(resolve => setTimeout(resolve, 45000));
                }
                throw new Error('Submission scoring still pending after bounded polling; do not resubmit');
              }
              state('complete_no_promotion', {submitted: false,
                note: 'All four fixed student blends failed the preregistered promotion criteria'});
              return;
            }
            state('complete', {review_file: `${artifactDir}/summary.json`, submitted: false,
              note: 'Await fixed control/distillation blend comparison and candidate lock'});
            return;
          }
          if (round === '19') {
            console.log(runChild('audit-domain'));
            state('domain_diagnostic_complete', {submitted: false,
              note: 'Dataset membership classifier, never a fraud submission candidate'});
            return;
          }
          if (round === '17') {
            state('full_refit_complete_waiting_review', {review_file: `${artifactDir}/summary.json`, submitted: false});
            return;
          }
          if (['15', '16'].includes(round)) {
            state('auditing_completed_source_model');
            console.log(runChild('audit'));
            state('complete', {review_file: `${artifactDir}/summary.json`, submitted: false,
              note: 'Await paired seed-42 and historical source-model review'});
            return;
          }
          if (round === '14') {
            state('auditing_and_reviewing');
            console.log(runChild('review-e15'));
            const reviewed = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
            if (completeBatch && reviewed.e15_review.promoted_candidates.length === 1) {
              state('submitting_validated_candidate');
              console.log(runChild('audit'));
              console.log(runChild('submit'));
              for (let poll = 0; poll < 20; poll++) {
                console.log(runChild('scores'));
                const ledger = JSON.parse(fs.readFileSync(`${artifactDir}/submissions.json`, 'utf8'));
                if (ledger.length === 1 && ledger[0].scoring?.status === 'COMPLETE') {
                  state('submission_complete', {submitted: true, ref: ledger[0].result.ref,
                    public_score: ledger[0].scoring.public_score, sha256: ledger[0].sha256});
                  return;
                }
                if (ledger.some(e => /ERROR|FAIL|CANCEL/.test(e.scoring?.status ?? '')))
                  throw new Error('Kaggle submission scoring failed; inspect the saved ledger');
                state('awaiting_submission_scoring', {poll});
                await new Promise(resolve => setTimeout(resolve, 45000));
              }
              throw new Error('Submission scoring still pending after bounded polling; do not resubmit');
            }
            state('complete', {review_file: `${artifactDir}/summary.json`,
              promoted_candidates: reviewed.e15_review.promoted_candidates, submitted: false});
            return;
          }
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

function prepareFinal() {
  if (round !== '12') throw new Error('Prepare the verified candidate in round 12');
  auditPredictions();
  auditPublic();
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const historical = readPredictionArchive('artifacts/round13/predictions.npz');
  const discovery = readPredictionArchive('artifacts/round11/predictions.npz');
  const control = readPredictionArchive('artifacts/round10/predictions.npz');
  const champion = readPredictionArchive('artifacts/round7/predictions.npz');
  const summary = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
  const confirmation = JSON.parse(fs.readFileSync('artifacts/round13/summary.json', 'utf8'));
  if (summary.code_sha256 !== confirmation.code_sha256) throw new Error('Verification and confirmation pipeline sources differ');
  for (const [which, s] of [['12', summary], ['13', confirmation]]) {
    const launch = JSON.parse(fs.readFileSync(`artifacts/round${which}/remote.json`, 'utf8'));
    const body = launch.pipelineSource.split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:');
    const rawHash = crypto.createHash('sha256').update(body).digest('hex');
    // Python read_text() normalizes Windows CRLF before computing the runtime hash.
    const runtimeHash = crypto.createHash('sha256').update(body.replace(/\r\n?/g, '\n')).digest('hex');
    if (![rawHash, runtimeHash].includes(launch.pipeline_sha256) || runtimeHash !== s.code_sha256)
      throw new Error('Downloaded output does not match its frozen launch source');
  }
  for (const s of [summary, confirmation]) {
    if (s.status !== 'complete' || s.feature_release !== 'C1' || Object.keys(s.c1_progress).length !== 5 ||
        Object.values(s.c1_progress).some(f => f.features !== 893 || !(f.max_kkt_residual < 1e-5)))
      throw new Error('Five complete C1 folds with per-fit stationarity checks are required');
  }
  if (confirmation.split_seed !== 20261104 || historical.fold.some((v, i) => v !== champion.fold[i]))
    throw new Error('Historical split mismatch');
  for (const key of ['fingerprints', 'tokenizer', 'response_key_registry', 'feature_packs', 'c1_configs', 'solver_refinement'])
    if (JSON.stringify(summary[key]) !== JSON.stringify(confirmation[key])) throw new Error('Confirmation recipe differs: ' + key);
  const base = 'r12_elastic_verified', blend = 'r12_gpt2_blend';
  let maxReplayDifference = 0;
  for (let i = 0; i < arrays.target.length; i++)
    maxReplayDifference = Math.max(maxReplayDifference, Math.abs(arrays[base + '_oof'][i] - discovery.r11_e12_elastic_oof[i]));
  const publicAudit = JSON.parse(fs.readFileSync('data/public_gpt2/audit.json', 'utf8'));
  if (!publicAudit.eligible_for_fixed_blend) throw new Error('Public artifact is not eligible');
  for (const suffix of ['_oof', '_test']) {
    const external = readNpy(fs.readFileSync(`data/public_gpt2/${suffix === '_oof' ? 'oof' : 'test'}.npy`));
    arrays[blend + suffix] = Float32Array.from(arrays[base + suffix], (p, i) => .75 * p + .25 / (1 + Math.exp(-external[i])));
  }
  const foldIndices = Array.from({length: 5}, (_, f) => Array.from(arrays.fold.keys()).filter(i => arrays.fold[i] === f));
  const historicalIndices = Array.from({length: 5}, (_, f) => Array.from(historical.fold.keys()).filter(i => historical.fold[i] === f));
  const foldAuc = foldIndices.map(ids => rocAuc(arrays.target, arrays[blend + '_oof'], ids));
  const deltas = foldAuc.map((auc, f) => auc - rocAuc(control.target, control.r10_glm_boost_oof, foldIndices[f]));
  const blendAuc = rocAuc(arrays.target, arrays[blend + '_oof']);
  const baselineAuc = rocAuc(control.target, control.r10_glm_boost_oof);
  if (blendAuc - baselineAuc < .00020 || deltas.filter(d => d > 0).length < 4)
    throw new Error('Verified fixed blend does not meet discovery promotion gate');
  const record = {run_id: blend, status: 'complete', hypothesis: 'Prespecified 75/25 verified C1 elastic-net and GPT-2 probability blend',
    config: JSON.stringify({sources: [base, publicAudit.source], weights: [.75, .25], attribution: publicAudit}),
    split_seed: 42, cv: 'matched-stratified-5fold-fixed-weights-research-selected-internal-member',
    oof_auc: blendAuc, fold_auc: JSON.stringify(foldAuc), prediction_keys: blend + '_oof,' + blend + '_test'};
  const review = {control_oof_auc: baselineAuc, verified_internal_auc: rocAuc(arrays.target, arrays[base + '_oof']),
    fixed_blend_auc: blendAuc, delta_vs_control: blendAuc - baselineAuc, fold_deltas: deltas,
    fold_wins: deltas.filter(d => d > 0).length, discovery_replay_max_probability_difference: maxReplayDifference,
    historical_internal_auc: rocAuc(historical.target, historical.r13_elastic_confirmation_oof),
    historical_champion_auc: rocAuc(champion.target, champion.r7_neural_blend_oof),
    historical_fold_deltas_vs_champion: historicalIndices.map(ids => rocAuc(historical.target, historical.r13_elastic_confirmation_oof, ids) - rocAuc(champion.target, champion.r7_neural_blend_oof, ids)),
    caveats: ['Secondary split reuses the same labeled rows and is not an untouched holdout.',
      'GPT-2 component is validated only on seed-42 folds; no historical-fold CV claim for this blend.',
      'Internal model was selected during discovery; no learned blend-weight search.'],
    per_fit_kkt_passed: true, submitted: false};
  writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
  writeExperiments([...readExperiments().filter(r => r.run_id !== blend), record]);
  // Only the robust fixed blend is promoted; the standalone model is diagnostic.
  candidates = [{model: blend, filename: 'submission_gpt2_blend.csv', oof_auc: blendAuc}];
  const c = candidates[0];
  fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' +
    Array.from(arrays[c.model + '_test'], (p, i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  summary.ensemble_review = review; summary.candidates = candidates;
  fs.writeFileSync(`${artifactDir}/summary.json`, JSON.stringify(summary, null, 2));
  validateSubmissions(arrays);
  console.log(JSON.stringify(review, null, 2));
}

function searchBlends() {
  if (round !== '18') throw new Error('Bounded blend search is in round 18');
  if (fs.existsSync(`${artifactDir}/summary.json`)) throw new Error('Weight search already recorded; use audit instead of repeating selection');
  auditPublic();
  const cv = readPredictionArchive('artifacts/round15/predictions.npz');
  const full = readPredictionArchive('artifacts/round17/predictions.npz');
  const old = readPredictionArchive('artifacts/round12/predictions.npz');
  for (const b of [full, old]) for (const key of ['train_id', 'test_id', 'target', 'fold'])
    if (cv[key].length !== b[key].length || cv[key].some((v, i) => v !== b[key][i]))
      throw new Error('Blend sources do not share exact IDs, labels and folds');
  const arrays = Object.fromEntries(['train_id', 'test_id', 'target', 'fold'].map(k => [k, cv[k]]));
  const probabilities = {};
  for (const suffix of ['oof', 'test']) probabilities[suffix] = Float64Array.from(
    readNpy(fs.readFileSync(`data/public_gpt2/${suffix}.npy`)), z => 1/(1 + Math.exp(-z)));
  const foldRows = Array.from({length: 5}, (_, f) => Array.from(cv.fold.keys()).filter(i => cv.fold[i] === f));
  const base = rocAuc(cv.target, cv.r15_source_gpt2_blend_oof);
  const oldBase = rocAuc(cv.target, old.r12_gpt2_blend_oof);
  const curve = [], records = [];
  for (const weight of [0, .10, .20, .25, .30, .40, .50, .60, .75, 1]) {
    const name = 'r18_gpt2_w' + String(Math.round(weight*100)).padStart(3, '0');
    arrays[name + '_reference_oof'] = Float32Array.from(cv.r15_elastic_source_teachers_oof,
      (p, i) => (1-weight)*p + weight*probabilities.oof[i]);
    arrays[name + '_test'] = Float32Array.from(full.r17_elastic_full_refit_test,
      (p, i) => (1-weight)*p + weight*probabilities.test[i]);
    if (weight === .25 && (arrays[name + '_reference_oof'].some((p, i) => p !== cv.r15_source_gpt2_blend_oof[i]) ||
        arrays[name + '_test'].some((p, i) => p !== full.r17_full_refit_gpt2_test[i])))
      throw new Error('Quarter-weight replay differs from the frozen reference');
    const auc = rocAuc(cv.target, arrays[name + '_reference_oof']);
    const foldAuc = foldRows.map(rows => rocAuc(cv.target, arrays[name + '_reference_oof'], rows));
    const delta = foldAuc.map((v, f) => v - rocAuc(cv.target, cv.r15_source_gpt2_blend_oof, foldRows[f]));
    const oldDelta = foldAuc.map((v, f) => v - rocAuc(cv.target, old.r12_gpt2_blend_oof, foldRows[f]));
    const point = {model: name, gpt2_weight: weight, elastic_weight: 1-weight,
      reference_oof_auc: auc, fold_auc: foldAuc, delta_vs_c2: auc-base, delta_vs_c1: auc-oldBase,
      fold_deltas_vs_c2: delta, fold_deltas_vs_c1: oldDelta,
      fold_wins_vs_c2: delta.filter(d => d > 0).length, fold_wins_vs_c1: oldDelta.filter(d => d > 0).length};
    point.promotable = point.delta_vs_c2 >= .00010 && point.delta_vs_c1 >= .00005 &&
      point.fold_wins_vs_c2 >= 4 && point.fold_wins_vs_c1 >= 4;
    curve.push(point);
    records.push({run_id: name, status: 'complete', hypothesis: 'E22 preregistered bounded probability-weight grid',
      gpt2_weight: weight, elastic_weight: 1-weight, reference_oof_auc: auc, fold_auc: JSON.stringify(foldAuc),
      cv: 'Research-selected fixed-weight recipe OOF reference; full-refit test outputs only',
      prediction_keys: name + '_reference_oof,' + name + '_test'});
  }
  const maximum = Math.max(...curve.map(p => p.reference_oof_auc));
  const selected = curve.filter(p => p.reference_oof_auc >= maximum-.00002)
    .sort((a,b) => Math.abs(a.gpt2_weight-.25)-Math.abs(b.gpt2_weight-.25) || a.gpt2_weight-b.gpt2_weight)[0];
  const sourceFiles = ['artifacts/round15/predictions.npz', 'artifacts/round17/predictions.npz',
    'artifacts/round12/predictions.npz', 'data/public_gpt2/oof.npy', 'data/public_gpt2/test.npy'];
  const sourceHashes = Object.fromEntries(sourceFiles.map(p => [p, crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')]));
  candidates = selected.promotable ? [{model: selected.model, filename: 'submission_optimized_blend.csv',
    reference_oof_auc: selected.reference_oof_auc, gpt2_weight: selected.gpt2_weight,
    description: `E22 C2 909-feature full-fit EL ${selected.elastic_weight}/GPT2 ${selected.gpt2_weight}; recipe CV reference ${selected.reference_oof_auc}; weights research-selected, no full-fit OOF; GPT2 Masaya Kawamata/Chris Deotte CC BY 4.0 v2`}] : [];
  for (const c of candidates) {
    fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' + Array.from(arrays[c.model + '_test'],
      (p,i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
    c.sha256 = crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');
  }
  const review = {status: 'complete', selected, curve, baseline_c2_reference_auc: base, baseline_c1_reference_auc: oldBase,
    selection_rule: 'Closest to 0.25 within 0.00002 of the fixed grid maximum; tie chooses smaller GPT2 weight',
    source_hashes: sourceHashes, algorithm_sha256: crypto.createHash('sha256').update(searchBlends.toString()+rocAuc.toString()).digest('hex'),
    test_only_full_refit: true, full_fit_rows: 699960, feature_count: 909,
    caveat: 'Weight selection uses previously examined OOF predictions. This is research selection, not unbiased nested CV or an untouched holdout. Full-fit outputs have no new OOF score.',
    candidates_locked_before_public_scoring_at: new Date().toISOString(), promoted_candidates: candidates};
  writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
  writeExperiments(records);
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  fs.writeFileSync(`${artifactDir}/summary.json`, JSON.stringify({status:'complete', experiment:'E22', weight_search:review, ensemble_review:review, candidates}, null, 2));
  if (candidates.length) validateSubmissions(arrays);
  console.log(JSON.stringify(review, null, 2));
}

function auditBlends(requireCandidate = false) {
  if (round !== '18') throw new Error('Audit optimized weights in round 18');
  const s = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8')).weight_search;
  if (s.status !== 'complete' || s.algorithm_sha256 !== crypto.createHash('sha256').update(searchBlends.toString()+rocAuc.toString()).digest('hex'))
    throw new Error('Blend selection algorithm changed after the candidate lock');
  for (const [p, hash] of Object.entries(s.source_hashes))
    if (crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex') !== hash) throw new Error('Blend source changed: '+p);
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`), p = s.selected;
  const expected = s.curve.filter(v => v.reference_oof_auc >= Math.max(...s.curve.map(v => v.reference_oof_auc))-.00002)
    .sort((a,b) => Math.abs(a.gpt2_weight-.25)-Math.abs(b.gpt2_weight-.25) || a.gpt2_weight-b.gpt2_weight)[0];
  const eligible = p.delta_vs_c2 >= .00010 && p.delta_vs_c1 >= .00005 && p.fold_wins_vs_c2 >= 4 && p.fold_wins_vs_c1 >= 4;
  if (s.curve.length !== 10 || expected.model !== p.model || p.promotable !== eligible ||
      candidates.length !== (eligible ? 1 : 0) || (eligible && candidates[0].model !== p.model) ||
      Math.abs(rocAuc(arrays.target, arrays[p.model+'_reference_oof'])-p.reference_oof_auc)>1e-12)
    throw new Error('Optimized blend selection evidence failed');
  if (requireCandidate && !eligible) throw new Error('Optimized blend did not pass promotion gates');
  if (eligible && crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${candidates[0].filename}`)).digest('hex') !== s.promoted_candidates[0].sha256)
    throw new Error('Optimized blend candidate bytes changed');
  if (eligible) validateSubmissions(arrays);
  console.log(JSON.stringify({fixed_grid_points:10, selected:p, source_hashes_verified:true, eligible, candidate_lock_verified:eligible}));
}

function reviewDistill() {
  if (round !== '20') throw new Error('Review fold-local distillation in round 20');
  auditPredictions();
  auditPublic();
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const reference = readPredictionArchive('artifacts/round15/predictions.npz');
  const champion = readPredictionArchive('artifacts/round12/predictions.npz');
  const summaryPath = `${artifactDir}/summary.json`, s = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  const launch = JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`, 'utf8'));
  const parent = JSON.parse(fs.readFileSync('artifacts/round15/remote.json', 'utf8'));
  const parentSummary = JSON.parse(fs.readFileSync('artifacts/round15/summary.json', 'utf8'));
  const hash = src => crypto.createHash('sha256').update(src.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if (s.status !== 'complete' || s.feature_release !== 'C2' || s.split_seed !== 42 ||
      hash(launch.pipelineSource) !== s.code_sha256 || s.code_sha256 !== launch.pipeline_sha256 ||
      !s.distillation_api_probe?.fractional_labels_supported || !s.distillation_api_probe.device.startsWith('cuda') ||
      s.distillation_config.hard_label_weight !== .5 || s.distillation_config.teacher_weight !== .5 ||
      Object.keys(s.c1_progress).length !== 5)
    throw new Error('Complete frozen five-fold C2 GPU distillation required');
  for (const key of ['train', 'test', 'source']) if (s.fingerprints[key] !== parentSummary.fingerprints[key])
    throw new Error('Distillation dataset fingerprint changed');
  const parameters=s.distillation_config.params;
  if (parameters.objective!=='reg:logistic' || parameters.max_depth!==3 || parameters.max_bin!==128 ||
      parameters.min_child_weight!==80 || parameters.reg_lambda!==30 || parameters.eta!==.035 ||
      parameters.max_delta_step!==1 || parameters.subsample!==.85 || parameters.colsample_bytree!==1 ||
      parameters.nthread!==2 || parameters.seed!==20261103 || s.distillation_config.max_rounds!==1500 ||
      s.distillation_config.inner_patience!==120 || JSON.stringify(s.versions)!==JSON.stringify(parentSummary.versions))
    throw new Error('Distillation parameters or library versions changed');
  const normalize = src => src.replace(/\r\n?/g, '\n').replaceAll('(15, 16, 17, 20)', '(15, 16)').replaceAll('(15, 16, 17)', '(15, 16)');
  const shared = src => {
    src = normalize(src); const start = src.indexOf('def run_c1_batch():');
    const rest = src.slice(start), stop = rest.search(/\n    if ROUND == (14|20):\n/);
    if (start < 0 || stop < 0) throw new Error('Cannot verify shared C2 teacher code');
    return rest.slice(0, stop);
  };
  if (shared(launch.pipelineSource) !== shared(parent.pipelineSource)) throw new Error('C2 teacher, encoders or numerical solver changed');
  for (const other of [reference, champion]) for (const key of ['train_id', 'test_id', 'target', 'fold'])
    if (arrays[key].length !== other[key].length || arrays[key].some((v,i) => v !== other[key][i]))
      throw new Error('Distillation sources have different IDs, labels or folds');
  const foldRows = Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f));
  for (let f=0;f<5;f++) {
    const p=s.c1_progress[String(f)], ids=arrays[`inner_index_f${f}`], outerTrain=arrays.target.length-foldRows[f].length;
    if (p.features!==909 || !ids || ids.length!==Math.ceil(.15*outerTrain) || new Set(ids).size!==ids.length ||
        ids.some(i=>i<0n || i>=BigInt(arrays.target.length) || arrays.fold[Number(i)]===f) ||
        ['control','distilled'].some(k=>!Number.isInteger(p.rounds[k]) || p.rounds[k]<1 || p.rounds[k]>1500))
      throw new Error('Invalid inner stopping partition or selected rounds');
    for (const [stage, rows] of [['probe',outerTrain-ids.length],['refit',outerTrain]]) {
      const c=p.teacher_certificates[stage];
      if(c.rows!==rows || !c.elastic || !(c.max_kkt_residual<1e-5)) throw new Error('Teacher partition/numerical certificate failed');
    }
  }
  let maxReplayDifference=0;
  for(const suffix of ['_oof','_test'])for(let i=0;i<arrays['r20_teacher_elastic'+suffix].length;i++)
    maxReplayDifference=Math.max(maxReplayDifference,Math.abs(arrays['r20_teacher_elastic'+suffix][i]-reference['r15_elastic_source_teachers'+suffix][i]));
  const teacherAuc=rocAuc(arrays.target,arrays.r20_teacher_elastic_oof);
  if(maxReplayDifference>1e-4 || Math.abs(teacherAuc-rocAuc(reference.target,reference.r15_elastic_source_teachers_oof))>1e-6)
    throw new Error('Fold-local teacher replay differs from the verified C2 reference');
  const baseAuc=rocAuc(arrays.target,champion.r12_gpt2_blend_oof);
  const hypotheses=[
    {model:'r20_control_gpt2',teacher:0,control:.75,distilled:0},
    {model:'r20_distilled_gpt2',teacher:0,control:0,distilled:.75},
    {model:'r20_control_partial',teacher:.375,control:.375,distilled:0},
    {model:'r20_distilled_partial',teacher:.375,control:0,distilled:.375}];
  const added=[];
  for(const suffix of ['_oof','_test']){
    const logits=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`));
    for(const h of hypotheses)arrays[h.model+suffix]=Float32Array.from(arrays['r20_teacher_elastic'+suffix],(p,i)=>
      h.teacher*p+h.control*arrays['r20_residual_control'+suffix][i]+h.distilled*arrays['r20_distilled'+suffix][i]+.25/(1+Math.exp(-logits[i])));
  }
  for(const h of hypotheses){
    h.oof_auc=rocAuc(arrays.target,arrays[h.model+'_oof']);h.delta_vs_champion=h.oof_auc-baseAuc;
    h.fold_deltas=foldRows.map(ids=>rocAuc(arrays.target,arrays[h.model+'_oof'],ids)-rocAuc(arrays.target,champion.r12_gpt2_blend_oof,ids));
    h.fold_wins=h.fold_deltas.filter(v=>v>0).length;h.promotable=h.delta_vs_champion>=.00010&&h.fold_wins>=4;
    added.push({run_id:h.model,status:'complete',hypothesis:'E24 preregistered fixed teacher/student/GPT2 probability blend',
      config:JSON.stringify(h),split_seed:42,cv:'stratified-5fold-fold-local-teacher-and-student; research model selection',
      oof_auc:h.oof_auc,prediction_keys:h.model+'_oof,'+h.model+'_test'});
  }
  const selected=hypotheses.filter(h=>h.promotable).sort((a,b)=>b.oof_auc-a.oof_auc).slice(0,1);
  candidates=selected.map(h=>({model:h.model,filename:'submission_distillation.csv',oof_auc:h.oof_auc,
    description:`E24 C2 909 features; fold-local EL teacher/XGB students; weights teacher/control/distilled/GPT2 ${h.teacher}/${h.control}/${h.distilled}/0.25; 5fold42 OOF ${h.oof_auc}; GPT2 Masaya Kawamata/Chris Deotte CC BY 4.0 v2`}));
  for(const c of candidates){fs.writeFileSync(`${artifactDir}/${c.filename}`,'id,is_fraud\n'+Array.from(arrays[c.model+'_test'],(p,i)=>`${arrays.test_id[i]},${p.toFixed(10)}`).join('\n')+'\n');
    c.sha256=crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');}
  writePredictionArchive(`${artifactDir}/predictions.npz`,arrays);
  writeExperiments([...readExperiments().filter(r=>!added.some(a=>a.run_id===r.run_id)),...added]);
  const report={frozen_source_verified:true,outer_partitions_verified:true,teacher_replay_max_probability_difference:maxReplayDifference,
    teacher_oof_auc:teacherAuc,control_oof_auc:rocAuc(arrays.target,arrays.r20_residual_control_oof),
    distilled_oof_auc:rocAuc(arrays.target,arrays.r20_distilled_oof),hypotheses,
    distillation_delta_vs_control:rocAuc(arrays.target,arrays.r20_distilled_oof)-rocAuc(arrays.target,arrays.r20_residual_control_oof),
    promoted_candidates:candidates,candidates_locked_before_public_scoring_at:new Date().toISOString(),
    caveat:'All outer predictions exclude the scored rows throughout teacher/student fitting. Model-family selection still reuses research CV; no untouched-holdout claim.'};
  s.distillation_review=report;s.ensemble_review=report;s.candidates=candidates;
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  if(candidates.length)validateSubmissions(arrays);
  console.log(JSON.stringify(report,null,2));
}

function selectStudentWeight(points) {
  const eligible=points.filter(p=>p.promotable);
  if(!eligible.length)return [];
  const maximum=Math.max(...eligible.map(p=>p.oof_auc));
  return eligible.filter(p=>p.oof_auc>=maximum-.00002).sort((a,b)=>a.gpt2_weight-b.gpt2_weight||b.oof_auc-a.oof_auc).slice(0,1);
}
function studentWeightGrid(arrays, champion) {
  const foldRows=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f));
  const baseAuc=rocAuc(arrays.target,champion.r12_gpt2_blend_oof);
  const baseFold=foldRows.map(ids=>rocAuc(arrays.target,champion.r12_gpt2_blend_oof,ids));
  const points=[];
  for(const kind of ['control','distilled']) {
    const source=kind==='control'?'r20_residual_control':'r20_distilled', fixed=`r20_${kind}_gpt2_oof`;
    const fixedAuc=rocAuc(arrays.target,arrays[fixed]);
    const fixedFold=foldRows.map(ids=>rocAuc(arrays.target,arrays[fixed],ids));
    for(const weight of [.30,.40,.50]) {
      const model=`r20_e25_${kind}_w${Math.round(weight*100).toString().padStart(3,'0')}`;
      for(const suffix of ['_oof','_test']) {
        const logits=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`));
        arrays[model+suffix]=Float32Array.from(arrays[source+suffix],(p,i)=>(1-weight)*p+weight/(1+Math.exp(-logits[i])));
      }
      const auc=rocAuc(arrays.target,arrays[model+'_oof']);
      const folds=foldRows.map(ids=>rocAuc(arrays.target,arrays[model+'_oof'],ids));
      const p={model,student:source,gpt2_weight:weight,oof_auc:auc,delta_vs_champion:auc-baseAuc,
        fold_deltas:folds.map((v,f)=>v-baseFold[f]),delta_vs_fixed_student:auc-fixedAuc,
        fold_deltas_vs_fixed_student:folds.map((v,f)=>v-fixedFold[f])};
      p.fold_wins=p.fold_deltas.filter(v=>v>0).length;
      p.fold_wins_vs_fixed_student=p.fold_deltas_vs_fixed_student.filter(v=>v>0).length;
      p.promotable=p.delta_vs_champion>=.00010&&p.fold_wins>=4&&p.delta_vs_fixed_student>=.00002&&p.fold_wins_vs_fixed_student>=3;
      points.push(p);
    }
  }
  return points;
}
function studentWeightAlgorithmHash() {
  return crypto.createHash('sha256').update(studentWeightGrid.toString()+selectStudentWeight.toString()+rocAuc.toString()).digest('hex');
}
function searchStudentBlends() {
  if(round!=='20')throw new Error('E25 requires complete round20 students');
  const summaryPath=`${artifactDir}/summary.json`;
  if(JSON.parse(fs.readFileSync(summaryPath,'utf8')).distillation_weight_review)throw new Error('E25 already recorded; audit instead of repeating selection');
  reviewDistill();
  const s=JSON.parse(fs.readFileSync(summaryPath,'utf8'));
  if(s.distillation_review.promoted_candidates.length)throw new Error('Skip E25 when E24 already qualified');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),champion=readPredictionArchive('artifacts/round12/predictions.npz');
  const points=studentWeightGrid(arrays,champion),selected=selectStudentWeight(points);
  candidates=selected.map(p=>({model:p.model,filename:'submission_student_weight.csv',oof_auc:p.oof_auc,
    description:`E25 C2 909 features; ${p.student} weight ${1-p.gpt2_weight}, GPT2 ${p.gpt2_weight}; stratified5fold42 OOF ${p.oof_auc}; bounded research weight selection; GPT2 Masaya Kawamata/Chris Deotte CC BY4 v2`}));
  for(const c of candidates){fs.writeFileSync(`${artifactDir}/${c.filename}`,'id,is_fraud\n'+Array.from(arrays[c.model+'_test'],(p,i)=>`${arrays.test_id[i]},${p.toFixed(10)}`).join('\n')+'\n');
    c.sha256=crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');}
  writePredictionArchive(`${artifactDir}/predictions.npz`,arrays);
  writeExperiments([...readExperiments(),...points.map(p=>({run_id:p.model,status:'complete',hypothesis:'E25 preregistered conditional student/GPT2 weight grid',
    config:JSON.stringify(p),split_seed:42,cv:'shared-stratified-5fold; reused research CV weight selection',oof_auc:p.oof_auc,prediction_keys:p.model+'_oof,'+p.model+'_test'}))]);
  const report={algorithm_sha256:studentWeightAlgorithmHash(),points,promoted_candidates:candidates,
    candidates_locked_before_public_scoring_at:new Date().toISOString(),
    caveat:'Conditional bounded weight search; research selection on reused CV, not an untouched evaluation. E24 failures remain unchanged.'};
  s.distillation_weight_review=report;s.candidates=candidates;s.ensemble_review=report;
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  if(candidates.length)validateSubmissions(arrays);
  console.log(JSON.stringify(report,null,2));
}
function auditStudentBlends(requireCandidate=false) {
  if(round!=='20')throw new Error('E25 requires round20');
  auditPredictions();auditPublic();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')),r=s.distillation_weight_review;
  if(!r||r.algorithm_sha256!==studentWeightAlgorithmHash()||!s.distillation_review.frozen_source_verified||
    !s.distillation_review.outer_partitions_verified||s.distillation_review.promoted_candidates.length)
    throw new Error('E25 prerequisite review or frozen algorithm changed');
  const launch=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
  const hash=crypto.createHash('sha256').update(launch.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||hash!==s.code_sha256||hash!==launch.pipeline_sha256)throw new Error('E25 frozen training source mismatch');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),expected={...arrays};
  const points=studentWeightGrid(expected,readPredictionArchive('artifacts/round12/predictions.npz'));
  if(JSON.stringify(points)!==JSON.stringify(r.points))throw new Error('E25 curve or gates differ from reconstruction');
  for(const p of points)for(const suffix of ['_oof','_test'])if(arrays[p.model+suffix].some((v,i)=>v!==expected[p.model+suffix][i]))throw new Error('E25 predictions differ from fixed weights');
  const selected=selectStudentWeight(points);
  if(candidates.length!==selected.length||r.promoted_candidates.length!==selected.length||
    (selected.length&&candidates[0].model!==selected[0].model)||(requireCandidate&&!selected.length))throw new Error('E25 selection mismatch or no eligible candidate');
  if(selected.length){const c=candidates[0],lock=r.promoted_candidates[0];
    if(c.model!==lock.model||c.filename!==lock.filename||c.sha256!==lock.sha256||
      crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)throw new Error('E25 locked candidate changed');}
  console.log(JSON.stringify({e25_audit:'passed',points:points.length,promoted_candidates:selected.map(p=>p.model)}));
}
function auditSavedEnsembles() {
  if(round!=='21')throw new Error('Saved ensemble audit requires round21');
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8'));
  const r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||s.code_sha256!==hash||hash!==r.pipeline_sha256||s.names.length!==8||!s.candidates[0].research_only)
    throw new Error('Complete frozen research-only ensemble run required');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),sources={};
  for(const n of [10,11,12,14,20]) {
    sources[n]=readPredictionArchive(`artifacts/round${n}/predictions.npz`);
    const old=JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`,'utf8'));
    if(old.code_sha256!==s.sources[n].code_sha256||JSON.stringify(old.fingerprints)!==JSON.stringify(s.sources[n].fingerprints))throw new Error('Base source provenance differs');
    for(const key of ['train_id','test_id','target','fold'])if(arrays[key].some((v,i)=>v!==sources[n][key][i]))throw new Error('Base source alignment differs');
  }
  for(const [key,expected] of Object.entries(s.public_hashes))if(crypto.createHash('sha256').update(fs.readFileSync(`data/public_gpt2/${key}.npy`)).digest('hex')!==expected)throw new Error('GPT2 source changed');
  const streams=[[12,'r12_elastic_verified'],[20,'r20_teacher_elastic'],[20,'r20_residual_control'],[20,'r20_distilled'],[10,'r10_glm_boost'],[11,'r11_e13_xgb_margin'],[14,'r14_realmlp']];
  let maxError=0, maxScalerError=0;
  for(const suffix of ['_oof','_test']) {
    const pub=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`));
    const cols=streams.map(([n,name])=>sources[n][name+suffix]);cols.push(Float64Array.from(pub,v=>1/(1+Math.exp(-v))));
    const sums=Array.from({length:6},()=>Array.from({length:8},()=>({sum:0,square:0,count:0})));
    for(let i=0;i<cols[0].length;i++) {
      const values=cols.map(c=>c[i]),f=suffix==='_oof'?arrays.fold[i]:null;
      const logits=values.map(v=>Math.log(Math.min(1-1e-6,Math.max(1e-6,v))/(1-Math.min(1-1e-6,Math.max(1e-6,v)))));
      if(f!==null)for(let j=0;j<8;j++)for(const group of [5,f]){const z=sums[group][j];z.sum+=logits[j];z.square+=logits[j]*logits[j];z.count++;}
      for(const name of ['r21_stack_strong','r21_stack_mild']) {
        const config=s.details[name].config,model=f===null?config.full_model:config.fold_models.find(m=>m.fold===f);
        const z=model.intercept+logits.reduce((sum,v,j)=>sum+model.coefficients[j]*(v-model.scaler_mean[j])/model.scaler_scale[j],0);
        maxError=Math.max(maxError,Math.abs(1/(1+Math.exp(-z))-arrays[name+suffix][i]));
      }
      const h=s.details.r21_hill.config,w=f===null?h.final_weights:h.fold_models.find(m=>m.fold===f).weights;
      if(w.some(v=>v<0)||Math.abs(w.reduce((a,b)=>a+b,0)-1)>1e-10)throw new Error('Invalid hill weights');
      maxError=Math.max(maxError,Math.abs(values.reduce((sum,v,j)=>sum+v*w[j],0)-arrays['r21_hill'+suffix][i]));
    }
    if(suffix==='_oof')for(const name of ['r21_stack_strong','r21_stack_mild'])for(const model of s.details[name].config.fold_models) {
      for(let j=0;j<8;j++){
        const total=sums[5][j],held=sums[model.fold][j],count=total.count-held.count;
        if(model.fit_rows!==count)throw new Error('Meta fitting row count differs');
        const mean=(total.sum-held.sum)/count,sd=Math.sqrt((total.square-held.square)/count-mean*mean);
        maxScalerError=Math.max(maxScalerError,Math.abs(mean-model.scaler_mean[j]),Math.abs(sd-model.scaler_scale[j]));
      }
    }
  }
  if(maxError>2e-7||maxScalerError>1e-6)throw new Error('Saved stack/hill/scaler reconstruction failed');
  const first=r.attempts?.find(a=>a.version===1);
  const csvHash=crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/submission_best.csv`)).digest('hex');
  if(first?.submission_sha256&&first.submission_sha256!==csvHash)throw new Error('Logging-only rerun changed selected submission bytes');
  s.saved_ensemble_audit={verified_at:new Date().toISOString(),frozen_source_verified:true,base_sources_aligned:true,
    max_prediction_reconstruction_error:maxError,max_fold_scaler_reconstruction_error:maxScalerError,
    logging_repair_submission_bytes_identical:!!first,sha256:csvHash,research_only:true};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));
  console.log(JSON.stringify(s.saved_ensemble_audit,null,2));
}
function prepareStackSubmissions() {
  if(round!=='21')throw new Error('Prepare stacks from round21');
  auditSavedEnsembles();
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath,'utf8'));
  if(s.stack_submission_review)throw new Error('Stack submission files already locked; use submit/scores without preparing again');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),records=readExperiments();
  candidates=['strong','mild'].map(kind=>{
    const model='r21_stack_'+kind,record=records.find(r=>r.run_id===model&&r.status==='complete');
    if(!record)throw new Error('Missing complete stack');
    const filename=`submission_stack_${kind}.csv`;
    fs.writeFileSync(`${artifactDir}/${filename}`,'id,is_fraud\n'+Array.from(arrays[model+'_test'],(p,i)=>`${arrays.test_id[i]},${p.toFixed(10)}`).join('\n')+'\n');
    return {model,filename,oof_auc:Number(record.oof_auc),research_only:true,submission_authorized:true,
      description:`E26 ${kind} L2 logistic stack C=${kind==='strong'?'.01':'1'}; 8 existing OOF streams; research meta5fold42 AUC ${record.oof_auc}, not nested base CV; GPT2 Masaya Kawamata/Chris Deotte CC BY4 v2`,
      sha256:crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${filename}`)).digest('hex')};
  });
  validateSubmissions(arrays);
  s.stack_submission_review={authorization:'User explicitly requested: submit some of the stacks',
    locked_before_public_scoring_at:new Date().toISOString(),research_meta_cv_only:true,candidates};
  s.candidates=candidates;
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  console.log(JSON.stringify(s.stack_submission_review,null,2));
}
function percentileLogits(values) {
  const order=Array.from({length:values.length},(_,i)=>i).sort((a,b)=>values[a]-values[b]),out=new Float64Array(values.length);
  for(let a=0;a<order.length;){let b=a+1;while(b<order.length&&values[order[a]]===values[order[b]])b++;
    const p=Math.min(1-1e-6,Math.max(1e-6,((a+1+b)/2)/(values.length+1))),z=Math.log(p/(1-p));
    for(let i=a;i<b;i++)out[order[i]]=z;a=b;}
  return out;
}
function auditPublicEnsembles() {
  if(round!=='22')throw new Error('Public diversity audit requires round22');
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
  const sourceAudit=JSON.parse(fs.readFileSync(`${artifactDir}/public_audit.json`,'utf8'));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||s.names.length!==13||hash!==s.code_sha256||hash!==r.pipeline_sha256||s.baseline_oof_auc<.95148)throw new Error('Incomplete frozen public diversity experiment');
  for(const ref of ['goodpjw2008/s6e11-oof-bank','megayak/s6e11-target-first-lm'])if(sourceAudit[ref].metadata.license_name!=='CC0: Public Domain')throw new Error('Public license evidence missing');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),stores={};
  for(const n of [10,11,12,14,20,21]) {
    stores[n]=readPredictionArchive(`artifacts/round${n}/predictions.npz`);
    const base=JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`,'utf8'));
    if(base.code_sha256!==s.sources[n].code_sha256)throw new Error('Internal source version changed');
    for(const key of ['train_id','test_id','target','fold'])if(arrays[key].length!==stores[n][key].length||arrays[key].some((v,i)=>v!==stores[n][key][i]))throw new Error('Internal source alignment changed');
  }
  for(const suffix of ['_oof','_test'])if(arrays['r22_champion'+suffix].some((v,i)=>v!==stores[21]['r21_stack_mild'+suffix][i]))throw new Error('Champion reference changed');
  for(const [key,expected] of Object.entries(s.public_hashes))if(crypto.createHash('sha256').update(fs.readFileSync(`data/public_gpt2/${key}.npy`)).digest('hex')!==expected)throw new Error('GPT2 source changed');
  const streams=[[12,'r12_elastic_verified'],[20,'r20_teacher_elastic'],[20,'r20_residual_control'],[20,'r20_distilled'],[10,'r10_glm_boost'],[11,'r11_e13_xgb_margin'],[14,'r14_realmlp']];
  let maximum=0;
  for(const suffix of ['_oof','_test']) {
    const pub=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`));
    const cols=streams.map(([n,k])=>stores[n][k+suffix]);cols.push(Float64Array.from(pub,v=>1/(1+Math.exp(-v))));
    for(const name of ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']) {
      const v=arrays['external_'+name+suffix],expected=suffix==='_oof'?699960:299984;
      if(!v||v.length!==expected||v.some(p=>!Number.isFinite(p)))throw new Error('Incomplete external raw input');cols.push(v);
    }
    const z=cols.map(percentileLogits);
    for(const view of ['base','expanded'])for(const regularization of ['strong','mild']){
      const name=`r22_rank_${view}_${regularization}`,config=s.details[name].config,width=view==='base'?8:13;
      if(config.inputs.length!==width||config.C!==(regularization==='strong'?.01:1)||config.fold_models.length!==5)throw new Error('Rank stack configuration differs');
      for(let i=0;i<cols[0].length;i++){
        const m=suffix==='_test'?config.full_model:config.fold_models.find(m=>m.fold===arrays.fold[i]);
        if(suffix==='_oof'&&m.fit_rows!==559968)throw new Error('Invalid meta fitting partition size');
        let v=m.intercept;for(let j=0;j<width;j++)v+=m.coefficients[j]*(z[j][i]-m.scaler_mean[j])/m.scaler_scale[j];
        maximum=Math.max(maximum,Math.abs(1/(1+Math.exp(-v))-arrays[name+suffix][i]));
      }
    }
  }
  if(maximum>2e-7)throw new Error('Rank-stack prediction reconstruction failed');
  const checks={verified_at:new Date().toISOString(),frozen_source_verified:true,source_ids_and_folds_verified:true,
    public_licenses_verified:true,max_rank_stack_prediction_error:maximum,research_meta_cv_only:true};
  s.public_ensemble_audit=checks;fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(checks));
}
function preparePublicSubmissions() {
  if(round!=='22')throw new Error('Prepare public diversity submissions from round22');
  auditPublicEnsembles();
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath,'utf8'));
  if(s.public_submission_review)throw new Error('Public diversity submissions already locked; use submit/scores');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),records=readExperiments();
  candidates=['strong','mild'].map(kind=>{
    const model='r22_rank_expanded_'+kind,record=records.find(r=>r.run_id===model&&r.status==='complete');
    if(!record||Number(record.delta_vs_champion)<.00005||Number(record.fold_wins)<4)throw new Error('Public diversity screening threshold failed');
    const filename=`submission_public_${kind}.csv`;
    fs.writeFileSync(`${artifactDir}/${filename}`,'id,is_fraud\n'+Array.from(arrays[model+'_test'],(p,i)=>`${arrays.test_id[i]},${p.toFixed(10)}`).join('\n')+'\n');
    return {model,filename,oof_auc:Number(record.oof_auc),research_only:true,
      description:`E27/E31 13-stream rank-logit L2 stack C=${kind==='strong'?'.01':'1'}; research meta5fold42 ${record.oof_auc}, not nested base CV; public CC0 goodpjw2008+megayak; GPT2 Masaya Kawamata/Chris Deotte CC BY4`,
      sha256:crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${filename}`)).digest('hex')};
  });
  validateSubmissions(arrays);s.public_submission_review={authorization:'User requested diverse models and multiple submissions',
    locked_before_public_scoring_at:new Date().toISOString(),research_meta_cv_only:true,candidates};s.candidates=candidates;
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));console.log(JSON.stringify(s.public_submission_review,null,2));
}
function auditRanking() {
  if(round!=='24')throw new Error('Ranking audit requires round24');
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||hash!==s.code_sha256||hash!==r.pipeline_sha256||s.gradient_check_error>=1e-6||s.pairs_per_fit!==1000000||JSON.stringify(s.penalties)!=='[0.01,0.1]')throw new Error('Ranking source/objective evidence changed');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),bank=readPredictionArchive('artifacts/round22/predictions.npz');
  const anchor=JSON.parse(fs.readFileSync('artifacts/round22/summary.json','utf8')).details.r22_rank_expanded_mild.config;
  if(crypto.createHash('sha256').update(fs.readFileSync('artifacts/round22/predictions.npz')).digest('hex')!==s.sources[22].sha256)throw new Error('Frozen ranking input bank changed');
  const streams=[[12,'r12_elastic_verified'],[20,'r20_teacher_elastic'],[20,'r20_residual_control'],[20,'r20_distilled'],[10,'r10_glm_boost'],[11,'r11_e13_xgb_margin'],[14,'r14_realmlp']];
  const stores={};for(const [n] of streams)if(!stores[n])stores[n]=readPredictionArchive(`artifacts/round${n}/predictions.npz`);
  let maximum=0;
  for(const suffix of ['_oof','_test']) {
    const pub=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`)),cols=streams.map(([n,k])=>stores[n][k+suffix]);
    cols.push(Float64Array.from(pub,v=>1/(1+Math.exp(-v))));
    for(const n of ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm'])cols.push(bank['external_'+n+suffix]);
    const z=cols.map(percentileLogits);
    for(const [kind,penalty] of [['weak',.01],['strong',.1]]) {
      const name='r24_pair_'+kind,c=s.details[name].config;
      if(c.penalty!==penalty||c.fold_models.length!==5||JSON.stringify(c.inputs)!==JSON.stringify(anchor.inputs))throw new Error('Pairwise configuration differs');
      for(const m of [...c.fold_models,c.full_model]) {
        const ref=m.fold==='all'?anchor.full_model:anchor.fold_models.find(a=>a.fold===m.fold);
        if(m.pairs!==1000000||m.seed!==20261110+(m.fold==='all'?9:m.fold)||m.fit_rows!==(m.fold==='all'?699960:559968)||
          m.iterations>100||!(m.max_gradient<1e-4)||m.final_pair_loss>m.initial_pair_loss+1e-10||JSON.stringify(m.scaler_mean)!==JSON.stringify(ref.scaler_mean)||JSON.stringify(m.scaler_scale)!==JSON.stringify(ref.scaler_scale))throw new Error('Pairwise partition/optimizer certificate differs');
      }
      for(let i=0;i<cols[0].length;i++){
        const m=suffix==='_test'?c.full_model:c.fold_models.find(m=>m.fold===arrays.fold[i]);let v=m.intercept;
        for(let j=0;j<13;j++)v+=m.coefficients[j]*(z[j][i]-m.scaler_mean[j])/m.scaler_scale[j];
        maximum=Math.max(maximum,Math.abs(1/(1+Math.exp(-v))-arrays[name+suffix][i]));
      }
    }
  }
  if(maximum>2e-7)throw new Error('Pairwise prediction reconstruction failed');
  s.ranking_audit={verified_at:new Date().toISOString(),frozen_inputs_and_source_verified:true,optimizer_certificates_verified:true,max_prediction_error:maximum,research_meta_cv_only:true};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s.ranking_audit));
}
function predictionArrayHash(values) {
  return crypto.createHash('sha256').update(Buffer.from(values.buffer,values.byteOffset,values.byteLength)).digest('hex');
}
async function reconcileFoundationSources() {
  if(!['25','29','30','32','34','36','39','41','42','45','47','50','51','59'].includes(round))throw new Error('Source reconciliation requires a completed incremental ensemble round');
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath));
  const used=round==='41'?{12:['r12_elastic_verified'],20:['r20_residual_control','r20_distilled']}:{11:['r11_e13_xgb_margin'],12:['r12_elastic_verified'],14:['r14_realmlp'],20:['r20_teacher_elastic','r20_residual_control','r20_distilled']};
  const proofs={};
  for(const [n,names] of Object.entries(used)) {
    const file=`artifacts/round${n}/predictions.npz`,bytes=fs.readFileSync(file),localHash=crypto.createHash('sha256').update(bytes).digest('hex');
    if(localHash===s.sources[n].sha256)continue;
    const r=JSON.parse(fs.readFileSync(`artifacts/round${n}/remote.json`));
    const parts=(r.ref??r.url).replace(/^https?:\/\/[^/]+\//,'').split('/').filter(Boolean).filter(p=>p!=='code').slice(-2);
    const version=r.executionVersion??r.versionNumber;
    const output=await call('list_notebook_session_output',{userName:parts[0],kernelSlug:parts[1],versionLabel:'v'+version,hasVersionLabel:true,pageSize:50,hasPageSize:true});
    const archive=output.files?.find(f=>(f.file_name??f.fileName)==='predictions.npz');
    if(!archive?.url||new URL(archive.url).protocol!=='https:')throw new Error('Pinned remote source archive unavailable');
    const response=await fetch(archive.url,{signal:AbortSignal.timeout(120000)});
    if(!response.ok)throw new Error('Remote source download failed');
    const remoteBytes=Buffer.from(await response.arrayBuffer()),remoteHash=crypto.createHash('sha256').update(remoteBytes).digest('hex');
    if(remoteHash!==s.sources[n].sha256)throw new Error('Remote source is not the exact archive used by the ensemble');
    const a=readPredictionArchive(bytes),b=readPredictionArchive(remoteBytes),keys=['train_id','test_id','target','fold',...names.flatMap(k=>[k+'_oof',k+'_test',...(round==='41'?Array.from({length:5},(_,f)=>k+'_foldtest_f'+f):[])])],hashes={};
    for(const key of keys) {
      if(!a[key]||!b[key]||a[key].constructor.name!==b[key].constructor.name||a[key].length!==b[key].length||predictionArrayHash(a[key])!==predictionArrayHash(b[key]))throw new Error('Actual source model array differs: '+n+'/'+key);
      hashes[key]=predictionArrayHash(a[key]);
    }
    proofs[n]={verified_at:new Date().toISOString(),remote_ref:parts.join('/'),version,remote_archive_sha256:remoteHash,local_augmented_archive_sha256:localHash,exact_array_sha256:hashes};
    console.log(JSON.stringify({source_round:n,remote_archive_hash_verified:true,used_arrays_exactly_equal:keys}));
  }
  if(round==='25')s.foundation_source_reconciliation=proofs;else s.source_reconciliation=proofs;
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));
}
function loadVerifiedEnsembleSources(s,arrays,numbers) {
  const stores={};
  for(const n of numbers) {
    const file=`artifacts/round${n}/predictions.npz`,bytes=fs.readFileSync(file),actual=crypto.createHash('sha256').update(bytes).digest('hex');
    const source=JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`));
    if(source.status!=='complete'||source.code_sha256!==s.sources[n]?.code_sha256)throw new Error('Incremental ensemble source code/status changed');
    stores[n]=readPredictionArchive(bytes);
    if(actual!==s.sources[n].sha256) {
      const proof=(s.source_reconciliation??s.foundation_source_reconciliation)?.[n];
      const names={11:['r11_e13_xgb_margin'],12:['r12_elastic_verified'],14:['r14_realmlp'],20:['r20_teacher_elastic','r20_residual_control','r20_distilled']}[n];
      const required=['train_id','test_id','target','fold',...(names??[]).flatMap(k=>[k+'_oof',k+'_test'])];
      if(!names||!proof||proof.remote_archive_sha256!==s.sources[n].sha256||proof.local_augmented_archive_sha256!==actual||required.some(k=>!stores[n][k]||proof.exact_array_sha256[k]!==predictionArrayHash(stores[n][k])))throw new Error('Incremental source bytes differ without pinned remote vector proof');
    }
    for(const key of ['train_id','test_id','target','fold'])if(arrays[key].length!==stores[n][key].length||arrays[key].some((v,i)=>v!==stores[n][key][i]))throw new Error('Incremental source alignment differs');
  }
  for(const [key,expected] of Object.entries(s.public_hashes))if(crypto.createHash('sha256').update(fs.readFileSync(`data/public_gpt2/${key}.npy`)).digest('hex')!==expected)throw new Error('Pinned GPT2 input changed');
  return stores;
}
function corePredictionColumns(stores,suffix) {
  const streams=[[12,'r12_elastic_verified'],[20,'r20_teacher_elastic'],[20,'r20_residual_control'],[20,'r20_distilled'],[10,'r10_glm_boost'],[11,'r11_e13_xgb_margin'],[14,'r14_realmlp']];
  const cols=streams.map(([n,k])=>stores[n][k+suffix]);
  const pub=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`));cols.push(Float64Array.from(pub,v=>1/(1+Math.exp(-v))));
  for(const name of ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm'])cols.push(stores[22]['external_'+name+suffix]);
  return cols;
}
function auditNeuralEnsembles() {
  if(!['29','32','34','36'].includes(round))throw new Error('Neural incremental audit requires round29');
  const sourceNumber={'29':27,'32':31,'34':33,'36':35}[round],tag={'29':'nn','32':'smooth','34':'cleanlab','36':'negative'}[round];
  const memberKeys={'29':['r27_neural_d10','r27_neural_d30'],'32':['r31_smooth_l2x1','r31_smooth_l2x10'],'34':['r33_cleanlab_weighted','r33_cleanlab_pruned'],'36':['r35_negative_pruned','r35_negative_weighted']}[round];
  const kinds={'29':['d10','d30'],'32':['l2x1','l2x10'],'34':['weighted','pruned'],'36':['pruned','weighted']}[round];
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||hash!==s.code_sha256||hash!==r.pipeline_sha256||s.names.length!==15||JSON.stringify(s.names.slice(-2))!==JSON.stringify(memberKeys))throw new Error('Neural ensemble frozen source/config incomplete');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),stores=loadVerifiedEnsembleSources(s,arrays,[10,11,12,14,20,21,22,sourceNumber]);
  let maximum=0;
  for(const suffix of ['_oof','_test']) {
    const base=stores[22]['r22_rank_expanded_mild'+suffix],a=stores[sourceNumber][memberKeys[0]+suffix],b=stores[sourceNumber][memberKeys[1]+suffix];
    if(arrays[`r${round}_champion${suffix}`].some((v,i)=>v!==base[i])||arrays[`r${round}_${tag}_${kinds[0]}${suffix}`].some((v,i)=>v!==a[i])||arrays[`r${round}_${tag}_${kinds[1]}${suffix}`].some((v,i)=>v!==b[i]))throw new Error('Neural source reference differs');
    const mean=Float32Array.from(a,(v,i)=>Math.fround(v+b[i])/2);
    for(let i=0;i<a.length;i++)maximum=Math.max(maximum,Math.abs(mean[i]-arrays[`r${round}_${tag}_mean${suffix}`][i]));
    for(const w of [.05,.10,.20]) {
      const name=`r${round}_fixed_`+Math.round(w*100).toString().padStart(3,'0');
      if(s.details[name].config[{'29':'neural_weight','32':'smooth_weight','34':'cleanlab_weight','36':'negative_weight'}[round]]!==w)throw new Error('Neural fixed weight differs');
      for(let i=0;i<a.length;i++)maximum=Math.max(maximum,Math.abs((1-w)*base[i]+w*mean[i]-arrays[name+suffix][i]));
      if(round==='36')for(const [kind,key,member] of [['pruned',memberKeys[0],a],['weighted',memberKeys[1],b]]) {
        const model='r36_'+kind+'_'+Math.round(w*100).toString().padStart(3,'0');
        if(s.details[model].config.negative_weight!==w||s.details[model].config.member!==key)throw new Error('Negative-only member weight/source differs');
        for(let i=0;i<a.length;i++)maximum=Math.max(maximum,Math.abs((1-w)*base[i]+w*member[i]-arrays[model+suffix][i]));
      }
    }
    const z=[...corePredictionColumns(stores,suffix),a,b].map(percentileLogits);
    for(const kind of ['strong','mild']) {
      const name=`r${round}_rank_${kind}`,c=s.details[name].config;
      if(c.C!==(kind==='strong'?.01:1)||JSON.stringify(c.inputs)!==JSON.stringify(s.names)||c.fold_models.length!==5||new Set(c.fold_models.map(m=>m.fold)).size!==5)throw new Error('Neural rank model configuration differs');
      for(let i=0;i<a.length;i++) {
        const m=suffix==='_test'?c.full_model:c.fold_models.find(m=>m.fold===arrays.fold[i]);
        if(m.coefficients.length!==15||m.scaler_mean.length!==15||m.scaler_scale.length!==15||m.scaler_scale.some(v=>!(v>0))||(suffix==='_oof'&&m.fit_rows!==559968))throw new Error('Neural meta partition/scaler differs');
        let v=m.intercept;for(let j=0;j<15;j++)v+=m.coefficients[j]*(z[j][i]-m.scaler_mean[j])/m.scaler_scale[j];
        maximum=Math.max(maximum,Math.abs(1/(1+Math.exp(-v))-arrays[name+suffix][i]));
      }
    }
  }
  if(!(maximum<2e-7))throw new Error('Neural ensemble prediction reconstruction failed');
  const ids=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f)),base=arrays[`r${round}_champion_oof`];
  const baseAuc=rocAuc(arrays.target,base),baseFold=ids.map(v=>rocAuc(arrays.target,base,v));
  if(Math.abs(baseAuc-s.baseline_oof_auc)>1e-10)throw new Error('Neural ensemble baseline differs');
  const points=Object.keys(s.details).filter(n=>n!==`r${round}_champion`).map(model=>{
    const oof_auc=rocAuc(arrays.target,arrays[model+'_oof']),fold_deltas=ids.map((v,f)=>rocAuc(arrays.target,arrays[model+'_oof'],v)-baseFold[f]);
    if(fold_deltas.some((v,f)=>Math.abs(v-s.details[model].fold_deltas[f])>1e-10))throw new Error('Neural fold delta differs');
    return {model,oof_auc,gain:oof_auc-baseAuc,fold_deltas,fold_wins:fold_deltas.filter(v=>v>0).length};
  });
  s[{'29':'neural_ensemble_audit','32':'smooth_ensemble_audit','34':'cleanlab_ensemble_audit','36':'negative_cleanlab_ensemble_audit'}[round]]={verified_at:new Date().toISOString(),frozen_inputs_and_source_verified:true,max_prediction_error:maximum,research_meta_cv_only:true,points};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s[{'29':'neural_ensemble_audit','32':'smooth_ensemble_audit','34':'cleanlab_ensemble_audit','36':'negative_cleanlab_ensemble_audit'}[round]]));return s[{'29':'neural_ensemble_audit','32':'smooth_ensemble_audit','34':'cleanlab_ensemble_audit','36':'negative_cleanlab_ensemble_audit'}[round]];
}
function auditColumnEvidenceEnsembles() {
  if(round!=='30')throw new Error('Column-evidence audit requires round30');
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||hash!==s.code_sha256||hash!==r.pipeline_sha256||s.names.length!==16||s.field_names.length!==24)throw new Error('Column-evidence source/config incomplete');
  for(const key of ['round','model','oof_auc','public_auc'])if(s.baseline_reference[key]!==r.baseline_acceptance?.[key])throw new Error('Accepted pre-launch baseline changed');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),stores=loadVerifiedEnsembleSources(s,arrays,[10,11,12,14,20,21,22,27,28,29]);
  const fieldSummary=JSON.parse(fs.readFileSync('artifacts/round28/summary.json'));
  if(JSON.stringify(s.field_names)!==JSON.stringify(fieldSummary.field_names.map(c=>'lm_column_'+c)))throw new Error('Column evidence order/name changed');
  let maximum=0;
  for(const suffix of ['_oof','_test']) {
    const base=stores[s.baseline_reference.round][s.baseline_reference.model+suffix],lm=stores[28]['r28_distillm'+suffix];
    if(arrays['r30_champion'+suffix].some((v,i)=>v!==base[i])||arrays['r30_lm_native'+suffix].some((v,i)=>v!==lm[i]))throw new Error('Column-evidence baseline/LM reference changed');
    for(const w of [.05,.10,.20]) {
      const name='r30_fixed_'+Math.round(w*100).toString().padStart(3,'0');if(s.details[name].config.lm_weight!==w)throw new Error('LM fixed blend weight changed');
      for(let i=0;i<base.length;i++)maximum=Math.max(maximum,Math.abs((1-w)*base[i]+w*lm[i]-arrays[name+suffix][i]));
    }
    const cols=[...corePredictionColumns(stores,suffix),stores[27]['r27_neural_d10'+suffix],stores[27]['r27_neural_d30'+suffix],lm],z=cols.map(percentileLogits);
    const fields=Array.from({length:24},(_,j)=>stores[28][`lm_field_${String(j).padStart(2,'0')}${suffix}`]);
    if(fields.some(v=>!v||v.length!==base.length||v.some(p=>!Number.isFinite(p))))throw new Error('Incomplete raw column likelihood evidence');
    for(const view of ['scalar','fields'])for(const kind of ['strong','mild']) {
      const name=`r30_${view}_${kind}`,c=s.details[name].config,width=view==='fields'?40:16;
      if(c.C!==(kind==='strong'?.01:1)||c.view!==view||JSON.stringify(c.inputs)!==JSON.stringify(view==='fields'?[...s.names,...s.field_names]:s.names)||
        c.fold_models.length!==5||new Set(c.fold_models.map(m=>m.fold)).size!==5||(view==='fields'&&c.field_clip!==50))throw new Error('Column-evidence stack specification changed');
      for(let i=0;i<base.length;i++) {
        const m=suffix==='_test'?c.full_model:c.fold_models.find(m=>m.fold===arrays.fold[i]);
        if(m.coefficients.length!==width||m.scaler_mean.length!==width||m.scaler_scale.length!==width||m.scaler_scale.some(v=>!(v>0))||(suffix==='_oof'&&m.fit_rows!==559968))throw new Error('Column stack partition/scaler dimensions differ');
        let value=m.intercept;
        for(let j=0;j<width;j++) {
          const x=j<16?z[j][i]:Math.max(-50,Math.min(50,fields[j-16][i]));
          value+=m.coefficients[j]*(x-m.scaler_mean[j])/m.scaler_scale[j];
        }
        maximum=Math.max(maximum,Math.abs(1/(1+Math.exp(-value))-arrays[name+suffix][i]));
      }
    }
  }
  if(!(maximum<2e-7))throw new Error('Column-evidence prediction reconstruction failed');
  const ids=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f)),base=arrays.r30_champion_oof;
  const baseAuc=rocAuc(arrays.target,base),baseFold=ids.map(v=>rocAuc(arrays.target,base,v));
  if(Math.abs(baseAuc-s.baseline_oof_auc)>1e-10||Math.abs(baseAuc-s.baseline_reference.oof_auc)>1e-10)throw new Error('Accepted baseline AUC differs');
  const points=Object.keys(s.details).filter(n=>n!=='r30_champion').map(model=>{
    const oof_auc=rocAuc(arrays.target,arrays[model+'_oof']),fold_deltas=ids.map((v,f)=>rocAuc(arrays.target,arrays[model+'_oof'],v)-baseFold[f]);
    if(fold_deltas.some((v,f)=>Math.abs(v-s.details[model].fold_deltas[f])>1e-10))throw new Error('Column stack fold delta differs');
    return {model,oof_auc,gain:oof_auc-baseAuc,fold_deltas,fold_wins:fold_deltas.filter(v=>v>0).length};
  });
  s.column_evidence_audit={verified_at:new Date().toISOString(),frozen_inputs_and_source_verified:true,max_prediction_error:maximum,research_meta_cv_only:true,points};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s.column_evidence_audit));return s.column_evidence_audit;
}
function prepareNewSubmissions() {
  if(!['29','30','32','34','36'].includes(round))throw new Error('New submission review supports incremental rounds29/30');
  const audit=round==='30'?auditColumnEvidenceEnsembles():auditNeuralEnsembles(),summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath));
  if(s.new_submission_review)throw new Error('New submission decision already locked; audit instead');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),eligible=audit.points.filter(p=>p.gain>=.00005&&p.fold_wins>=4).sort((a,b)=>b.oof_auc-a.oof_auc),hashes=new Set();
  candidates=[];
  for(const p of eligible) {
    const filename=`submission_${p.model}.csv`,csv='id,is_fraud\n'+Array.from(arrays[p.model+'_test'],(v,i)=>`${arrays.test_id[i]},${v.toFixed(10)}`).join('\n')+'\n';
    const sha256=crypto.createHash('sha256').update(csv).digest('hex');if(hashes.has(sha256))continue;
    hashes.add(sha256);fs.writeFileSync(`${artifactDir}/${filename}`,csv);
    candidates.push({model:p.model,filename,oof_auc:p.oof_auc,research_only:true,sha256,
      description:`${round==='29'?'E30 frozen C2 elastic + periodic neural correction':round==='30'?'E29 DistilGPT2 Apache2 scalar/column evidence + full neural bank':round==='32'?'E39 cumulative C2 plus joint smooth interactions':round==='36'?'E43 negative-only Cleanlab pruning; every labeled fraud preserved':'E42 nested Cleanlab Apache2 quality weighting/capped pruning'}; ${p.model}; research meta5fold42 ${p.oof_auc}, not nested; all909 C2 features retained; public CC0 goodpjw2008+megayak, GPT2 Masaya Kawamata/Chris Deotte CC BY4`});
    if(candidates.length===2)break;
  }
  if(candidates.length)validateSubmissions(arrays);
  s.new_submission_review={authorization:'User requested next priorities and more submissions',locked_before_public_scoring_at:new Date().toISOString(),minimum_gain:.00005,minimum_fold_wins:4,research_meta_cv_only:true,points:audit.points,candidates};
  s.candidates=candidates;fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));console.log(JSON.stringify(s.new_submission_review));
}
function cleanlabMemberGrid(arrays) {
  const groups=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f));
  const base=arrays.r34_champion_oof,baseAuc=rocAuc(arrays.target,base),baseFolds=groups.map(ids=>rocAuc(arrays.target,base,ids));
  return [.05,.10,.20].map(weight=>{
    const model='r34_weighted_'+Math.round(weight*100).toString().padStart(3,'0');
    for(const suffix of ['_oof','_test'])arrays[model+suffix]=Float32Array.from(arrays['r34_champion'+suffix],(p,i)=>(1-weight)*p+weight*arrays['r34_cleanlab_weighted'+suffix][i]);
    const oof_auc=rocAuc(arrays.target,arrays[model+'_oof']),fold_auc=groups.map(ids=>rocAuc(arrays.target,arrays[model+'_oof'],ids)),fold_deltas=fold_auc.map((v,f)=>v-baseFolds[f]);
    return {model,weight,oof_auc,gain:oof_auc-baseAuc,fold_auc,fold_deltas,fold_wins:fold_deltas.filter(v=>v>0).length};
  });
}
function selectCleanlabMembers(points) {
  return points.filter(p=>p.gain>=.00005&&p.fold_wins>=4).sort((a,b)=>b.oof_auc-a.oof_auc).slice(0,2);
}
function cleanlabLogitGrid(arrays) {
  const groups=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f));
  const baseAuc=rocAuc(arrays.target,arrays.r34_champion_oof),baseFolds=groups.map(ids=>rocAuc(arrays.target,arrays.r34_champion_oof,ids));
  const logits={};for(const suffix of ['_oof','_test'])for(const source of ['r34_champion','r34_cleanlab_weighted'])logits[source+suffix]=Float64Array.from(arrays[source+suffix],p=>{const q=Math.max(1e-6,Math.min(1-1e-6,p));return Math.log(q/(1-q));});
  return [.05,.10,.20].map(weight=>{
    const model='r34_logit_'+Math.round(weight*100).toString().padStart(3,'0');
    for(const suffix of ['_oof','_test'])arrays[model+suffix]=Float32Array.from(logits['r34_champion'+suffix],(z,i)=>1/(1+Math.exp(-((1-weight)*z+weight*logits['r34_cleanlab_weighted'+suffix][i]))));
    const oof_auc=rocAuc(arrays.target,arrays[model+'_oof']),fold_auc=groups.map(ids=>rocAuc(arrays.target,arrays[model+'_oof'],ids)),fold_deltas=fold_auc.map((v,f)=>v-baseFolds[f]);
    return {model,weight,oof_auc,gain:oof_auc-baseAuc,fold_auc,fold_deltas,fold_wins:fold_deltas.filter(v=>v>0).length};
  });
}
function cleanlabMemberAlgorithmHash(method='probability') {
  return crypto.createHash('sha256').update((method==='logit'?cleanlabLogitGrid:cleanlabMemberGrid).toString()+selectCleanlabMembers.toString()+rocAuc.toString()).digest('hex');
}
function searchCleanlabMembers(method='probability') {
  if(round!=='34')throw new Error('Cleanlab member follow-up requires round34');
  auditNeuralEnsembles();
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath));
  const tag=method==='logit'?'cleanlab_logit':'cleanlab_member';
  if(!['probability','logit'].includes(method)||!s.new_submission_review||s.new_submission_review.candidates.length||s[tag+'_preregistration']||fs.existsSync(`${artifactDir}/submissions.json`)||
      (method==='logit'&&(!s.cleanlab_member_review||s.cleanlab_member_review.candidates.length)))throw new Error('Follow-up requires failed preceding screen and no previous follow-up/uploads');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),inputs={};
  for(const key of ['r34_champion_oof','r34_champion_test','r34_cleanlab_weighted_oof','r34_cleanlab_weighted_test','target','fold'])inputs[key]=predictionArrayHash(arrays[key]);
  s[tag+'_preregistration']={registered_at:new Date().toISOString(),algorithm_sha256:cleanlabMemberAlgorithmHash(method),input_sha256:inputs,blend_space:method,
    reason:method==='logit'?'Probability blends miss the gate. Test the distinct log-odds representation at identical three weights; no fine weight search or threshold change.':'Matched-control quality weighting improves; pruned model loses. Initial fixed means dilute the weighted member. Evaluate weighted member alone at the same fixed three weights, without changing original failed screen.',
    weights:[.05,.10,.20],minimum_gain:.00005,minimum_fold_wins:4,maximum_submissions:2,research_meta_cv_only:true};
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));
  const points=(method==='logit'?cleanlabLogitGrid:cleanlabMemberGrid)(arrays),selected=selectCleanlabMembers(points),hashes=new Set();candidates=[];
  for(const p of selected) {
    const filename=`submission_${p.model}.csv`,csv='id,is_fraud\n'+Array.from(arrays[p.model+'_test'],(v,i)=>`${arrays.test_id[i]},${v.toFixed(10)}`).join('\n')+'\n';
    const sha256=crypto.createHash('sha256').update(csv).digest('hex');if(hashes.has(sha256))continue;hashes.add(sha256);
    fs.writeFileSync(`${artifactDir}/${filename}`,csv);candidates.push({model:p.model,filename,oof_auc:p.oof_auc,research_only:true,sha256,
      description:`E42 nested Cleanlab quality weighting; ${p.weight*100}% weighted student plus champion in ${method} space; cumulative909 C2+150 smooth terms; research reused5fold42 AUC ${p.oof_auc}, not nested ensemble CV; public CC0 banks and GPT2 Masaya Kawamata/Chris Deotte CC BY4`});
  }
  writePredictionArchive(`${artifactDir}/predictions.npz`,arrays);
  writeExperiments([...readExperiments(),...points.map(p=>({run_id:p.model,status:'complete',hypothesis:`E42 bounded weighted-member-only champion blends in ${method} space`,
    config:JSON.stringify(p),split_seed:42,cv:'Fixed stratified5fold42; reused research CV, not nested ensemble CV',oof_auc:p.oof_auc,fold_auc:JSON.stringify(p.fold_auc),prediction_keys:p.model+'_oof,'+p.model+'_test',execution:'Local saved-probability arithmetic only'}))]);
  s[tag+'_review']={authorization:'User requested Cleanlab experiments and submissions; continue to finish',locked_before_public_scoring_at:new Date().toISOString(),
    algorithm_sha256:cleanlabMemberAlgorithmHash(method),minimum_gain:.00005,minimum_fold_wins:4,research_meta_cv_only:true,points,candidates};
  s.candidates=candidates;fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));
  if(candidates.length)validateSubmissions(arrays);console.log(JSON.stringify(s[tag+'_review']));
}
function auditCleanlabMembers(requireCandidates=false,method='probability') {
  if(round!=='34')throw new Error('Cleanlab member follow-up requires round34');
  auditNeuralEnsembles();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),tag=method==='logit'?'cleanlab_logit':'cleanlab_member',pre=s[tag+'_preregistration'],review=s[tag+'_review'];
  if(!review||!pre||pre.algorithm_sha256!==cleanlabMemberAlgorithmHash(method)||review.algorithm_sha256!==pre.algorithm_sha256||
      s.new_submission_review.candidates.length||JSON.stringify(pre.weights)!=='[0.05,0.1,0.2]'||pre.minimum_gain!==.00005||pre.minimum_fold_wins!==4||pre.maximum_submissions!==2||
      !(pre.registered_at<review.locked_before_public_scoring_at))throw new Error('Cleanlab follow-up preregistration or original failed decision changed');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),expected={...arrays};
  for(const [key,sha] of Object.entries(pre.input_sha256))if(predictionArrayHash(arrays[key])!==sha)throw new Error('Cleanlab follow-up input changed');
  const points=(method==='logit'?cleanlabLogitGrid:cleanlabMemberGrid)(expected);
  if(JSON.stringify(points)!==JSON.stringify(review.points))throw new Error('Cleanlab follow-up metrics differ');
  for(const p of points)for(const suffix of ['_oof','_test'])if(arrays[p.model+suffix]?.length!==expected[p.model+suffix].length||arrays[p.model+suffix].some((v,i)=>v!==expected[p.model+suffix][i]))throw new Error('Cleanlab follow-up blend reconstruction differs');
  const selected=selectCleanlabMembers(points);
  if(candidates.length!==selected.length||candidates.length!==review.candidates.length||(requireCandidates&&!candidates.length))throw new Error('Cleanlab follow-up selection differs or no qualifier');
  for(const [i,c] of candidates.entries()) {
    const lock=review.candidates[i];if(c.model!==selected[i].model||c.model!==lock.model||c.filename!==lock.filename||c.sha256!==lock.sha256||
        crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)throw new Error('Cleanlab follow-up locked bytes changed');
  }
  s[tag+'_audit']={verified_at:new Date().toISOString(),frozen_inputs_and_source_verified:true,algorithm_sha256:pre.algorithm_sha256,
    exact_blend_reconstruction:true,original_failed_screen_preserved:true,research_meta_cv_only:true,points};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));if(candidates.length)validateSubmissions(arrays);console.log(JSON.stringify(s[tag+'_audit']));return s[tag+'_audit'];
}

function auditCleanlabArtifacts(arrays=null) {
  if(round!=='33')throw new Error('Cleanlab base/probe audit requires round33');
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  const c=s.cleanlab_config,expectedRows=smoke?90000:559968,expectedFolds=smoke?1:5;
  if(s.status!==(smoke?'smoke_complete':'complete')||s.feature_release!=='C2'||s.split_seed!==42||
      s.folds!==(smoke?0:5)||s.code_sha256!==hash||r.pipeline_sha256!==hash||
      s.versions.cleanlab!=='2.9.0'||s.cleanlab_wheels.cleanlab.sha256!=='9a317d9ba547c388dd15fffec71fcf838cda1404ef4034b6865da78be6603f4e'||
      s.source.feature_matches_train!==0||s.source.feature_matches_test!==0||Object.keys(s.c1_progress).length!==expectedFolds||
      c.outer_seed!==42||c.outer_folds!==5||c.inner_folds!==3||c.inner_seed!==20261112||c.teacher_elastic_weight!==.5||
      c.semantic_features!==909||c.smooth_features!==150||c.smooth_l2_multiplier!==10||c.quality_floor!==.25||
      c.adjust_pred_probs!==true||c.frac_noise!==.25||c.prune_cap!==.02||c.no_relabeling!==true)throw new Error('Cleanlab frozen package/source/config contract differs');
  if(!smoke&&r.cleanlab_probe_acceptance?.source_sha256!==hash) {
    const migration=repairCleanlabResumeSource(r.resume_source_migration?.base_source??'',r.pipelineSource);
    if(!migration||migration.repaired_sha256!==hash||migration.probe_source_sha256!==r.cleanlab_probe_acceptance?.source_sha256||
        migration.source!==r.pipelineSource||s.resume_parent_code_sha256!==migration.base_sha256)throw new Error('Cleanlab full/probe memory-repair lineage differs');
  }
  const parent=JSON.parse(fs.readFileSync('artifacts/round20/summary.json'));
  if(Object.entries(parent.fingerprints).some(([k,v])=>s.fingerprints[k]!==v))throw new Error('Cleanlab data identity differs');
  const a=arrays??readPredictionArchive(`${artifactDir}/predictions.npz`);
  if(a.fold.length!==699960||predictionArrayHash(a.fold)!==s.fold_sha256||s.fold_sha256!=='6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04')throw new Error('Cleanlab canonical folds differ');
  for(let f=0;f<expectedFolds;f++) {
    const ids=a[`cleanlab_train_index_f${f}`],inner=a[`cleanlab_inner_fold_f${f}`],teacher=a[`cleanlab_teacher_p_f${f}`],p=s.c1_progress[f];
    if(!ids||ids.length!==expectedRows||new Set(ids).size!==expectedRows||ids.some(i=>i<0n||i>=699960n||a.fold[Number(i)]===f)||
        !inner||inner.length!==expectedRows||inner.some(v=>v<0||v>2)||!teacher||teacher.length!==expectedRows||teacher.some(v=>!Number.isFinite(v)||v<0||v>1)||
        p.features!==909||p.interaction_features!==150||p.fit_rows!==expectedRows||p.device!=='cuda:0'||p.inner_folds.length!==3)throw new Error('Cleanlab outer/inner isolation evidence differs');
    const classes=[0,0],innerCounts=Array.from({length:3},()=>[0,0]);
    for(let i=0;i<ids.length;i++){const y=a.target[Number(ids[i])];classes[y]++;innerCounts[inner[i]][y]++;}
    for(const label of [0,1])if(Math.max(...innerCounts.map(v=>v[label]))-Math.min(...innerCounts.map(v=>v[label]))>1)throw new Error('Cleanlab inner folds are not stratified');
    const queryCounts=innerCounts.map(v=>v[0]+v[1]);
    if(Math.max(...queryCounts)-Math.min(...queryCounts)>1)throw new Error('Cleanlab inner row counts differ');
    function certificate(q,rows,weighted) {
      if(q.rows!==rows||q.backend!=='cupy'||q.weighted!==weighted||q.old_C!==.02||q.old_l1_ratio!==.5||q.new_l2_multiplier!==10||
          q.new_columns!==150||!(q.old_columns>0&&q.old_columns+150<=1536)||!(q.max_kkt_residual<1e-5)||
          Math.abs(q.old_l1-25/rows)>1e-12||Math.abs(q.old_l2-25/rows)>1e-12||Math.abs(q.new_l2-250/rows)>1e-12||
          !(q.final_objective<=q.initial_objective+1e-12)||Math.abs(q.weight_sum-rows)>1e-5||!(q.effective_sample_size>0&&q.effective_sample_size<=rows+1))throw new Error('Cleanlab joint numerical/weight certificate differs');
    }
    for(let j=0;j<3;j++) {
      const q=p.inner_folds[j],nval=innerCounts[j][0]+innerCounts[j][1];
      if(q.inner_fold!==j||q.fit_rows!==expectedRows-nval||q.query_rows!==nval||q.semantic_features!==909||q.extra_features!==150||
          q.baseline_certificate.rows!==expectedRows-nval||!(q.baseline_certificate.max_kkt_residual<1e-5))throw new Error('Cleanlab inner teacher fit boundary differs');
      certificate(q.joint_certificate,expectedRows-nval,false);
    }
    const mask=a[`cleanlab_pruned_f${f}`],raw=a[`cleanlab_raw_issues_f${f}`],quality=a[`cleanlab_quality_f${f}`],weight=a[`cleanlab_weight_f${f}`],restore=a[`cleanlab_restored_weight_f${f}`];
    if([mask,raw,quality,weight,restore].some(v=>!v||v.length!==expectedRows)||mask.some((v,i)=>![0,1].includes(v)||![0,1].includes(raw[i])||v>raw[i])||
        quality.some(v=>!Number.isFinite(v)||v<0||v>1)||weight.some(v=>!Number.isFinite(v)||v<=0))throw new Error('Cleanlab quality/mask contract differs');
    const removed=[0,0];for(let i=0;i<ids.length;i++)if(mask[i])removed[a.target[Number(ids[i])]]++;
    if(removed.some((n,c)=>n>Math.floor(.02*classes[c]))||JSON.stringify(removed)!==JSON.stringify(p.quality_diagnostics.pruned_counts))throw new Error('Cleanlab rare-class pruning cap differs');
    for(const name of ['r33_smooth_control','r33_cleanlab_weighted','r33_cleanlab_pruned']) {
      const q=p.models[name],n=name.endsWith('pruned')?expectedRows-removed[0]-removed[1]:expectedRows;
      certificate(q,n,name!=='r33_smooth_control');
      if(q.preprocessing_fit_rows!==n||q.semantic_features!==909||q.extra_features!==150||q.baseline_certificate.rows!==n||!(q.baseline_certificate.max_kkt_residual<1e-5))throw new Error('Cleanlab student preprocessing includes discarded rows');
      const positive=q.class_weight_sums[1]/q.weight_sum;
      if(Math.abs(positive-classes[1]/expectedRows)>1e-8)throw new Error('Cleanlab class weighting changed observed class proportion');
    }
  }
  const python=path.join(os.tmpdir(),'fraud-python-syntax','python.exe');
  const script=`import os,sys,pathlib,ast,json\nsys.path.insert(0,str(pathlib.Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))\nimport numpy as np,cleanlab\np=pathlib.Path(${JSON.stringify(artifactDir)})\ns=json.loads((p/'summary.json').read_text());r=json.loads((p/'remote.json').read_text())\nassert cleanlab.__version__==s['versions']['cleanlab'] and np.__version__==s['versions']['numpy']\nnode=next(n for n in ast.parse(r['pipelineSource']).body if isinstance(n,ast.FunctionDef) and n.name=='cleanlab_training_policy')\nnamespace=dict(np=np);exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_policy','exec'),namespace)\nwith np.load(p/'predictions.npz',allow_pickle=False) as z:\n target=z['target'];verified=[]\n for f in range(${expectedFolds}):\n  ids=z[f'cleanlab_train_index_f{f}'];policy=namespace['cleanlab_training_policy'](target[ids],z[f'cleanlab_teacher_p_f{f}'])\n  for key in ['quality','weight','restored_weight']:\n   assert np.allclose(policy[key],z[f'cleanlab_{key}_f{f}'],rtol=1e-10,atol=1e-10),key\n  for key in ['pruned','raw_issues']:\n   assert np.array_equal(policy[key],z[f'cleanlab_{key}_f{f}']),key\n  assert policy['metadata']['confident_joint']==s['c1_progress'][str(f)]['quality_diagnostics']['confident_joint']\n  verified.append(dict(fold=f,rows=len(ids),pruned=policy['metadata']['pruned_counts']))\nprint(json.dumps(dict(cleanlab=cleanlab.__version__,numpy=np.__version__,replayed=verified)))\n`;
  const replay=spawnSync(python,['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(replay.status!==0)throw new Error('Cleanlab independent saved-probability replay failed: '+String(replay.stderr||replay.stdout||replay.error).slice(-2000));
  const reproduced=JSON.parse(replay.stdout.trim().split('\n').at(-1));
  if(reproduced.replayed?.length!==expectedFolds||reproduced.replayed.some(v=>v.rows!==expectedRows))throw new Error('Cleanlab replay did not cover every training row');
  if(smoke) {
    const p=s.resource_probe,seconds=s.c1_progress[0].seconds;
    if(!p.gate_passed||!p.cuda_verified||!p.finite_inference_verified||p.fit_rows!==90000||p.inner_folds!==3||
        p.extra_columns!==150||!(p.full_seconds_projection>0&&p.full_seconds_projection<=10800)||
        !(p.full_core_memory_projection>0&&p.full_core_memory_projection<=.8*p.gpu_total_bytes)||
        Math.abs(p.full_seconds_projection-(300+1.5*5*559968/90000*seconds))>1e-6||
        Math.abs(p.full_core_memory_projection-1.3*8*559968*(p.base_columns+p.extra_columns+5))>1)throw new Error('Cleanlab measured resource gate failed');
  }
  const key=smoke?'cleanlab_probe_audit':'cleanlab_model_audit';
  s[key]={verified_at:new Date().toISOString(),source_sha256:hash,all_features_retained:true,
    inner_and_outer_boundaries_verified:true,quality_policy_replayed:reproduced,resource_probe_only:smoke};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s[key]));return s[key];
}

function readDecimalSamples(file, ids, selected, fields) {
  const handle=fs.openSync(file,'r'), buffer=Buffer.alloc(65536), rows=new Map();
  let pending='', columns, index=0;
  try {
    while (rows.size<selected.size) {
      const n=fs.readSync(handle,buffer,0,buffer.length,null);
      if(!n)throw new Error('Missing sampled decimal rows');
      const lines=(pending+buffer.toString('ascii',0,n)).split('\n');
      pending=lines.pop();
      for(const line of lines){
        if(!columns){
          const names=line.trimEnd().split(',');
          columns=['id',...fields].map(name=>names.indexOf(name));
          if(columns.some(i=>i<0))throw new Error('Missing decimal fields');
          continue;
        }
        if(selected.has(index)){
          const values=line.trimEnd().split(',');
          const decimals=columns.slice(1).map(i=>values[i]);
          if(BigInt(values[columns[0]])!==BigInt(ids[index])||
             decimals.some(v=>!/^[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$/.test(v)))
            throw new Error('Decimal sample alignment or spelling differs');
          rows.set(index,decimals);
        }
        index++;
        if(rows.size===selected.size)break;
      }
    }
  } finally { fs.closeSync(handle); }
  return rows;
}

function murmurDecimalToken(text) {
  const bytes=Buffer.from(text,'ascii');
  const rotate=(v,n)=>(v<<n)|(v>>>(32-n));
  const mix=v=>Math.imul(rotate(Math.imul(v,0xcc9e2d51),15),0x1b873593);
  let hash=0, offset=0, tail=0;
  for(;offset+4<=bytes.length;offset+=4)
    hash=(Math.imul(rotate(hash^mix(bytes.readUInt32LE(offset)),13),5)+0xe6546b64)|0;
  for(let i=offset;i<bytes.length;i++)tail|=bytes[i]<<(8*(i-offset));
  hash^=mix(tail)^bytes.length;
  hash=Math.imul(hash^(hash>>>16),0x85ebca6b);
  hash=Math.imul(hash^(hash>>>13),0xc2b2ae35);
  return hash^(hash>>>16);
}

function replayDecimalCorrection(values, coefficient) {
  let tokens=0, correction=0;
  for(let field=0;field<values.length;field++){
    const value=values[field], dot=value.indexOf('.');
    const point=dot<0?value.length:dot;
    for(let start=0;start<value.length-1;start++)
      for(const width of [2,3]){
        if(start+width>value.length)continue;
        const hash=murmurDecimalToken(`${field}:${start-point}:${value.slice(start,start+width)}`);
        correction+=(hash<0?-1:1)*coefficient[Math.abs(hash)%coefficient.length];
        if(++tokens===96)return correction;
      }
  }
  return correction;
}

function auditRefitPolicy() {
  if(round!=='61')throw new Error('Refit policy data belongs to round 61');
  const summary=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8'));
  const manifest=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
  const proof=crypto.createHash('sha256').update(manifest.pipelineSource.replace(/\r\n?/g,'\n')
    .split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  const candidate=readPredictionArchive(`${artifactDir}/predictions.npz`);
  const reference=readPredictionArchive(confirmation
    ? 'artifacts/round53/confirmation/predictions.npz'
    : 'artifacts/round42/predictions.npz');
  if(summary.code_sha256!==proof||manifest.pipeline_sha256!==proof||
     summary.status!==(smoke?'smoke_complete':'complete')||summary.split_seed!==Number(splitSeed)||
     summary.refit_policy.cost_probe!==smoke||
     !summary.distillation_api_probe.device.startsWith('cuda'))
    throw new Error('Refit policy source, status or execution differs');
  for(const key of ['train_id','test_id','fold','target'])
    if(candidate[key].length!==reference[key].length||!candidate[key].every((v,i)=>v===reference[key][i]))
      throw new Error(`Refit policy alignment failed for ${key}`);
  const folds=Array.from({length:5},()=>[]);
  candidate.fold.forEach((f,i)=>folds[f].push(i));
  const progress=summary.c1_progress;
  if(Object.keys(progress).length!==(smoke?2:30))throw new Error('Incomplete refit policy fits');
  const oof={refit:new Float32Array(candidate.target.length),bagged:new Float32Array(candidate.target.length)};
  for(const f of smoke?[0]:[0,1,2,3,4]){
    const ids=folds[f], nfit=candidate.target.length-ids.length;
    const bags=smoke?[0]:[0,1,2,3,4];
    for(const b of [-1,...bags]){
      const key=`${f}_${b}`, p=progress[key], expected=b<0?nfit:nfit-Math.floor(nfit/5)-(b<nfit%5?1:0);
      const inner=candidate[`inner_index_f${key}`], pred=candidate[`r61_distilled_foldval_f${key}`];
      if(p.fit_rows!==expected||p.validation_rows!==ids.length||p.features!==909||p.rounds<1||p.rounds>1500||
         inner.length!==Math.ceil(.15*expected)||new Set(inner).size!==inner.length||
         !inner.every(i=>i>=0&&i<candidate.fold.length&&candidate.fold[Number(i)]!==f)||
         pred.length!==ids.length||!pred.every(v=>Number.isFinite(v)&&v>=0&&v<=1)||
         !['probe','refit'].every(stage=>p.teacher_certificates[stage].max_kkt_residual<1e-6))
        throw new Error(`Refit policy fit proof differs for ${key}`);
    }
    if(!smoke)ids.forEach((id,i)=>{
      oof.refit[id]=candidate[`r61_distilled_foldval_f${f}_-1`][i];
      oof.bagged[id]=bags.reduce((x,b)=>Math.fround(x+candidate[`r61_distilled_foldval_f${f}_${b}`][i]),0)/5;
    });
  }
  const result={source_sha256:proof, split_seed:Number(splitSeed), fits:Object.keys(progress).length};
  if(smoke){
    const projection=summary.resource_probe.projected_seconds;
    const fitting=1.3*5*(progress['0_-1'].seconds+5*progress['0_0'].seconds);
    if(!(fitting>0&&projection>=fitting))throw new Error('Refit cost projection differs');
    result.projected_seconds=projection;
    result.fits_session=projection<42500;
  } else {
    for(const policy of ['refit','bagged']){
      if(!candidate[`r61_${policy}_oof`].every((v,i)=>Math.abs(v-oof[policy][i])<1e-7))
        throw new Error('Refit policy pooled vector differs');
      result[policy]={auc:rocAuc(candidate.target,candidate[`r61_${policy}_oof`]),
        folds:folds.map(ids=>rocAuc(candidate.target,candidate[`r61_${policy}_oof`],ids))};
    }
    result.delta=result.refit.auc-result.bagged.auc;
    result.fold_wins=result.refit.folds.filter((v,i)=>v>result.bagged.folds[i]).length;
  }
  if(!smoke&&!confirmation){
    const config=JSON.parse(fs.readFileSync('artifacts/round42/summary.json','utf8')).details.r42_rank_mild.config;
    const member=config.inputs.indexOf('r20_distilled');
    const previous=readPredictionArchive('artifacts/round20/predictions.npz').r20_distilled_oof;
    const champion=reference.r42_rank_mild_oof;
    const rankLogit=values=>{
      const sorted=values.slice().sort();
      return Float64Array.from(values,v=>{
        const p=Math.max(1e-6,Math.min(1-1e-6,(rankFraction(sorted,v)*values.length+.5)/(values.length+1)));
        return Math.log(p/(1-p));
      });
    };
    if(member<0||config.fold_models.some((m,i)=>m.fold!==i)||
       !champion.every(v=>v>0&&v<1)||previous.length!==champion.length)
      throw new Error('Frozen stack contribution cannot be reconstructed');
    const oldRanks=rankLogit(previous);
    const slopes=config.fold_models.map(m=>m.coefficients[member]*m.feature_multipliers[member]/m.scaler_scale[member]);
    const originalAuc=rocAuc(candidate.target,champion);
    const baseFold=folds.map(ids=>rocAuc(candidate.target,champion,ids));
    result.frozen_stack={baseline_auc:originalAuc};
    for(const policy of ['refit','bagged']){
      const ranks=rankLogit(candidate[`r61_${policy}_oof`]);
      const replacement=Float64Array.from(champion,(v,i)=>
        Math.log(v/(1-v))+slopes[candidate.fold[i]]*(ranks[i]-oldRanks[i]));
      const auc=rocAuc(candidate.target,replacement);
      const foldDeltas=folds.map((ids,f)=>rocAuc(candidate.target,replacement,ids)-baseFold[f]);
      result.frozen_stack[policy]={auc,gain:auc-originalAuc,fold_deltas:foldDeltas,
        fold_wins:foldDeltas.filter(v=>v>0).length};
    }
    const {refit,bagged}=result.frozen_stack;
    result.frozen_stack.primary_pass=result.delta>0&&refit.auc>bagged.auc&&
      refit.gain>=.00005&&refit.fold_wins>=4;
  }
  fs.writeFileSync(`${artifactDir}/policy_audit.json`,JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));
}

function auditNewRecipe() {
  if (!newRecipe) throw new Error('Expected a cumulative recipe round');
  const load = file => JSON.parse(fs.readFileSync(file, 'utf8'));
  const summary = load(`${artifactDir}/summary.json`);
  const manifest = load(`${artifactDir}/remote.json`);
  const canonical = load('artifacts/round52/summary.json');
  const sha = crypto.createHash('sha256').update(manifest.pipelineSource.replace(/\r\n?/g, '\n')
    .split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if (sha !== manifest.pipeline_sha256 || sha !== summary.code_sha256 ||
      JSON.stringify(summary.fingerprints) !== JSON.stringify(canonical.fingerprints) ||
      summary.round !== Number(round) || summary.split_seed !== Number(splitSeed))
    throw new Error('New recipe source, dataset, or split differs');
  const names = countTree ? ['excess_risk','raw_tree','count_tree'] : replayE58 ? ['excess_risk',recipeKind] : pairedRecipe ? ['interaction_te', recipeKind] : densityRecipe ? ['density_diagonal', recipeKind] : [recipeKind];
  if (densityRecipe) {
    const c=summary.density_config;
    if(c.projection_width!==64||c.raw_basis_width!==13||c.projection_seed!==20261103||c.shrinkage!==.9||
       c.diagonal_control!==1||c.variance_floor!==1e-6||c.semantic_features!==909||c.blend_weight!==.1||c.threads!==4)
      throw new Error('Gaussian density recipe differs');
  }
  const extraColumns = kind => 458 + (kind==='excess_risk' ? 8 : kind==='source_frequency' ? 6 : 0);
  let ratioWidths;
  if (frequencyRecipe) {
    const c=summary.interaction_target_config;
    if (c.source_frequency_columns!==6 || c.group_columns.join()!=='merchant_category,channel' ||
        c.amount_edges.join()!=='10,25,50,100,250' || c.distance_edges.join()!=='1,5,20,100' ||
        c.source_min!==20 || c.synthetic_min!==100 || c.prior_count!==50 || c.clip!==2)
      throw new Error('Source frequency recipe differs from the plan');
    if(cpuFrequency&&(c.solver_backend!=='cpu'||c.solver_threads!==4))
      throw new Error('CPU source frequency solver differs');
    const groups=summary.source_frequency_categories;
    if (groups.length!==2 || groups.some(a=>!a.length||a.length!==new Set(a).size))
      throw new Error('Missing source categories');
    ratioWidths=[6,6,5,5,4,4].map((w,i)=>w*(groups[i%2].length+1));
  }
  if (round === '53' && summary.interaction_target_config?.residual_columns !== 8 ||
      round === '54' && summary.digit_config?.cumulative_columns !== 1527)
    throw new Error('Wrong cumulative feature configuration');
  if (round==='54' && smoke && manifest.superseded_preflight &&
      (summary.digit_config.cached_query_base!==true || summary.digit_config.bounded_training_matrix!==true ||
       summary.digit_query_equivalence?.rows!==32 || summary.digit_query_equivalence?.maps!==5 ||
       summary.digit_query_equivalence?.exact!==true))
    throw new Error('Optimized digit query failed exact feature replay');
  const z = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const base = readPredictionArchive('artifacts/round42/predictions.npz');
  for (const k of ['train_id', 'test_id', 'target', ...(splitSeed === '42' ? ['fold'] : [])])
    if (!z[k] || z[k].length !== base[k].length || !z[k].every((v,i)=>v===base[k][i]))
      throw new Error(`New recipe alignment failed on ${k}`);
  const hash = crypto.createHash('sha256').update(Buffer.from(z.fold)).digest('hex');
  if (hash !== summary.fold_sha256) throw new Error('Fold fingerprint differs');
  const finite = (a,n) => a?.length===n && a.every(v=>Number.isFinite(v)&&v>=0&&v<=1);
  const parentPath = `artifacts/round53${confirmation?'/confirmation':''}/predictions.npz`;
  const parent = replayE58 ? readPredictionArchive(parentPath) : null;
  if (replayE58 && (summary.interaction_target_config.parent_archive_sha256 !==
      crypto.createHash('sha256').update(fs.readFileSync(parentPath)).digest('hex') ||
      !z.fold.every((f,i)=>f===parent.fold[i]))) throw new Error('E64 parent identity differs');
  const points = {};
  if (summary.status !== (smoke?'smoke_complete':'complete') ||
      Object.keys(summary.c1_progress).length !== (smoke?1:5)) throw new Error('Incomplete experiment');
  const folds = Array.from({length:5},()=>[]);
  z.fold.forEach((f,i)=>folds[f].push(i));
  const activeFolds=smoke?(replayE58&&summary.source_device_replay?[1]:[0]):[0,1,2,3,4];
  const sparseReplay = sparseDigits ? (() => {
    const fields=['amount_usd','account_balance_usd','hours_since_last_txn','distance_from_home_km',
                  'velocity_score','merchant_risk_score'];
    const config=summary.interaction_target_config;
    if(config.fields.join()!==fields.join()||config.hash_bins!==2**17||config.ridge!==.001||
       config.token_cap!==96||config.gram_sizes.join()!=='2,3')throw new Error('E64 hashing policy differs');
    const p=summary.source_pca_replay;
    if(p.anchor_rows!==32||p.heldout_rows!==160||
       !(p.archived_axis_error<=5e-4&&p.maximum_standardized_error<=2e-6))
      throw new Error('E64 source PCA replay certificate differs');
    const trainRows=new Set(activeFolds.flatMap(f=>folds[f].slice(0,32)));
    const testRows=new Set(Array.from({length:32},(_,i)=>i));
    return {foldval:readDecimalSamples('data/train.csv',z.train_id,trainRows,fields),
            foldtest:readDecimalSamples('data/test.csv',z.test_id,testRows,fields)};
  })() : null;
  let maximumCorrectionReplayError=0;
  for (const kind of names) {
    const name = `r${round}_${kind}`;
    for (const f of activeFolds) {
      const progress=summary.c1_progress[f];
      const fitRows=smoke&&!replayE58?90000:z.target.length-folds[f].length;
      if (progress.fit_rows!==fitRows||progress.device!==((densityRecipe||cpuFrequency||replayE58)?'cpu':'cuda:0')) throw new Error('Incorrect fit partition');
      if (replayE58) {
        const correction=z[`r${round}_correction_f${f}`];
        const device=summary.source_device_replay?.[f];
        if(summary.source_device_replay&&(!device||device.features!==8||device.devices!==8||
           device.recovered_from_fit_mean!=='Smart Watch'||device.anchor_rows!==32||
           device.heldout_rows!==32||!(device.maximum_standardized_error<=2e-6)))
          throw new Error('E64 device summary replay certificate differs');
        if (countTree) {
          for (const [tree,columns] of [['raw_tree',24],['count_tree',37]]) {
            const fit=progress.models[tree];
            if(fit?.columns!==columns || fit.iterations!==500 || !(fit.max_leaves>=1 && fit.max_leaves<=4))
              throw new Error('E74 shallow tree fit differs');
          }
        } else if(progress.models[recipeKind].gradient_max>=1e-6||correction.length!==(denseCorrectionWidth || 2**17)||
           !correction.every(Number.isFinite)) throw new Error('E64 correction certificate differs');
      } else if (pairedRecipe) {
        const m=progress.models[kind];
        if (m.backend!==(cpuFrequency?'cpu':'cupy')||m.old_columns!==1069||m.new_columns!==extraColumns(kind)||!(m.max_kkt_residual<1e-5))
          throw new Error('Unexpected paired model fit');
      } else if (densityRecipe) {
        if(progress.features!==909||progress.columns<14||progress.columns>77||
           progress.labels.length!==2||progress.labels.some(v=>!Number.isInteger(v)||v<=0)||
           progress.labels[0]+progress.labels[1]!==fitRows)
          throw new Error('Wrong Gaussian density design or training partition');
        if(!smoke && progress.labels[1]!==z.target.reduce((n,label,i)=>n+(z.fold[i]!==f?label:0),0))
          throw new Error('Wrong Gaussian class counts');
      } else if (progress.inner_fit_rows+progress.inner_stop_rows!==fitRows||
        progress.inner_stop_rows!==Math.ceil(.15*fitRows)||
        progress.inner_auc.length!==(smoke?2:12)||progress.inner_auc.some(v=>!Number.isFinite(v))||
        progress.chosen_epochs!==progress.inner_auc.indexOf(Math.max(...progress.inner_auc))+1) {
        throw new Error('Digit CNN epoch or inner partition differs');
      }
      for (const [label,n] of [['foldval',folds[f].length],['foldtest',z.test_id.length]]) {
        const p=z[`${name}_${label}_f${f}`];
        if (!finite(p,smoke?5000:n)) throw new Error('Invalid fold probabilities');
        if (replayE58) {
          const r=parent[`r53_excess_risk_${label}_f${f}`];
          const delta=countTree ? (kind==='excess_risk'?new Float64Array(32):z[`r${round}_delta_f${f}_${label}_${kind}`]) : z[`r${round}_delta_f${f}_${label}`];
          const key=`r53_state_f${f}_excess_risk_`;
          const coef=parent[key+'coef'], bias=parent[key+'bias'][0];
          const replay=new Float64Array(32);
          if(kind===recipeKind && !countTree){
            const correction=z[`r${round}_correction_f${f}`];
            const design=denseCorrectionWidth?z[`r${round}_extra_f${f}_${label}`]:null;
            if(denseCorrectionWidth && (design?.length!==32*denseCorrectionWidth || !design.every(Number.isFinite)))throw new Error('Atypicality replay block differs');
            for(let i=0;i<32;i++){
              const index=label==='foldval'?folds[f][i]:i;
              const expected=denseCorrectionWidth ? correction.reduce((v,c,j)=>v+c*design[denseCorrectionWidth*i+j],0) :
                replayDecimalCorrection(sparseReplay[label].get(index),correction);
              maximumCorrectionReplayError=Math.max(maximumCorrectionReplayError,Math.abs(delta[i]-expected));
            }
            if(!(maximumCorrectionReplayError<=1e-10))throw new Error('E64 raw decimal correction replay differs');
          }
          for(let m=0;m<5;m++) {
            const matrix=z[`r${round}_audit_f${f}_${label}_${kind}_map${m}`];
            if(matrix.length!==32*coef.length)throw new Error('E64 sample shape differs');
            for(let i=0;i<32;i++){
              let margin=bias+(countTree||kind===recipeKind?delta[i]:0);
              for(let c=0;c<coef.length;c++)margin+=matrix[i*coef.length+c]*coef[c];
              replay[i]+=.2*sigmoid(margin);
            }
          }
          if(delta.length!==32||!delta.every(Number.isFinite)||replay.some((v,i)=>Math.abs(v-p[i])>1e-6)||
             (kind==='excess_risk' && (!p.every((v,i)=>v===r[i])||!(progress.queries[label].control_error<=1e-6))))
            throw new Error('E64 probability replay differs');
        }
        if (densityRecipe) {
          const d=progress.columns, stride=d+d*d+1;
          const state=z[`${name}_state_f${f}`], x=z[`r56_audit_f${f}_${label}`];
          const prior=Math.log(progress.labels[1]/progress.labels[0]);
          if(state.length!==2*stride+1||!state.every(Number.isFinite)||x.length!==32*d||!x.every(Number.isFinite)||
             Math.abs(state[2*stride]-prior)>1e-12)
            throw new Error('Wrong projected audit state');
          for(let i=0;i<32;i++){
            let score=prior;
            for(let labelIndex=0;labelIndex<2;labelIndex++){
              const offset=labelIndex*stride;
              let q=0;
              for(let j=0;j<d;j++){
                const a=x[i*d+j]-state[offset+j];
                for(let k=0;k<d;k++){
                  const value=state[offset+d+j*d+k];
                  if(kind==='density_diagonal' && j!==k && Math.abs(value)>1e-12)
                    throw new Error('Diagonal Gaussian precision contains covariance');
                  q+=a*value*(x[i*d+k]-state[offset+k]);
                }
              }
              score+=(labelIndex===0?.5:-.5)*(q+state[offset+stride-1]);
            }
            if(Math.abs(sigmoid(score)-p[i])>1e-6)throw new Error('Gaussian probability replay differs');
          }
        }
        if (pairedRecipe) {
          const coef=z[`r${round}_state_f${f}_${kind}_coef`], bias=z[`r${round}_state_f${f}_${kind}_bias`][0];
          if (coef.length!==1069+extraColumns(kind)||!coef.every(Number.isFinite)) throw new Error('Invalid GLM coefficients');
          const replay = new Float64Array(32);
          for(let j=0;j<5;j++) {
            const matrix=z[`r${round}_audit_f${f}_${label}_${kind}_map${j}`];
            if(matrix.length!==32*coef.length)throw new Error('Invalid audit matrix');
            if (kind==='source_frequency') {
              const keys=z[`r${round}_audit_f${f}_${label}_ratio_keys`], flat=z[`r${round}_state_f${f}_ratio_maps`];
              const mean=z[`r${round}_state_f${f}_ratio_mean`], scale=z[`r${round}_state_f${f}_ratio_scale`];
              const perMap=ratioWidths.reduce((sum,width)=>sum+width,0);
              if(keys.length!==192||flat.length!==5*perMap||mean.length!==6||scale.length!==6||
                 !flat.every(v=>Number.isFinite(v)&&Math.abs(v)<=2)||!mean.every(Number.isFinite)||
                 !scale.every(v=>Number.isFinite(v)&&v>0)) throw new Error('Source frequency map shape or value differs');
              for(let i=0;i<32;i++){
                let offset=j*perMap;
                for(let c=0;c<6;c++) {
                  const k=Number(keys[i*6+c]);
                  if(k<0||k>=ratioWidths[c])throw new Error('Source frequency key outside table');
                  const actual=matrix[(i+1)*coef.length-6+c];
                  if(Math.abs(actual-(Math.fround(flat[offset+k])-mean[c])/scale[c])>1e-5)
                    throw new Error('Source frequency map replay differs');
                  offset+=ratioWidths[c];
                }
              }
            }
            for(let i=0;i<32;i++) {
              let margin=bias;
              for(let c=0;c<coef.length;c++) margin+=matrix[i*coef.length+c]*coef[c];
              replay[i]+=.2*sigmoid(margin);
            }
          }
          if(replay.some((v,i)=>!Number.isFinite(v)||Math.abs(v-p[i])>1e-6))throw new Error('Coefficient replay mismatch');
        }
      }
    }
    if (!smoke) {
      const p=z[name+'_oof'], t=z[name+'_test'];
      if (!finite(p,z.target.length)||!finite(t,z.test_id.length)) throw new Error('Invalid final probabilities');
      for (let f=0; f<5; f++)
        if (!z[`${name}_foldval_f${f}`].every((v,i)=>v===p[folds[f][i]])) throw new Error('OOF assembly differs');
      const testParts=folds.map((_,f)=>z[`${name}_foldtest_f${f}`]);
      if (!t.every((v,i)=>Math.abs(v-testParts.reduce((sum,part)=>sum+part[i]/5,0))<2e-7))
        throw new Error('Test fold average differs');
      points[kind]={auc:rocAuc(z.target,p),folds:folds.map(ids=>rocAuc(z.target,p,ids))};
    }
  }
  const blend=(x,y)=>Float32Array.from(x,(v,i)=>Math.fround(Math.fround(Math.fround(.9)*v)+Math.fround(Math.fround(.1)*y[i])));
  if (!smoke&&splitSeed==='42') {
    const name=`r${round}_${names.at(-1)}`;
    const candidate=blend(base.r42_rank_mild_oof,z[name+'_oof']);
    const d=folds.map(ids=>rocAuc(z.target,candidate,ids)-rocAuc(z.target,base.r42_rank_mild_oof,ids));
    const auc=rocAuc(z.target,candidate);
    const gain=auc-rocAuc(z.target,base.r42_rank_mild_oof);
    points.blend={auc,gain,fold_deltas:d,fold_wins:d.filter(v=>v>0).length,primary_pass:gain>=.00005&&d.filter(v=>v>0).length>=4};
    if(denseCorrectionWidth || countTree) {
      const champion=base.r42_rank_mild_oof;
      const sorted=champion.slice().sort();
      const threshold=sorted[Math.floor(.9*sorted.length)];
      const negBase=[],negCandidate=[];
      for(let i=0;i<z.target.length;i++)if(!z.target[i]){
        negBase.push(champion[i]);negCandidate.push(candidate[i]);
      }
      const nb=Float32Array.from(negBase).sort(), nc=Float32Array.from(negCandidate).sort();
      let allDelta=0, sliceDelta=0, positives=0, sliceRows=0;
      for(let i=0;i<z.target.length;i++)if(z.target[i]){
        const delta=rankFraction(nc,candidate[i])-rankFraction(nb,champion[i]);
        allDelta+=delta;positives++;
        if(champion[i]<threshold){sliceDelta+=delta;sliceRows++;}
      }
      if(Math.abs(allDelta/positives-gain)>1e-10)throw new Error('Atypicality rank diagnostic differs');
      points.blend.missed_fraud_slice={threshold,positives:sliceRows,positive_total:positives,
        mean_pair_win_delta:sliceDelta/sliceRows,pooled_auc_contribution:sliceDelta/positives};
    }
    if(replayE58){
      const matched=blend(base.r42_rank_mild_oof,parent.r53_excess_risk_oof);
      points.blend.gain_vs_e58=auc-rocAuc(z.target,matched);
      if(denseCorrectionWidth || countTree){
        const slice=points.blend.missed_fraud_slice;
        const positive=[],negative=[];
        z.target.forEach((label,i)=>(label?positive:negative).push(i));
        const before=Float32Array.from(negative,i=>matched[i]).sort();
        const after=Float32Array.from(negative,i=>candidate[i]).sort();
        let total=0, missed=0;
        for(const i of positive){
          const delta=rankFraction(after,candidate[i])-rankFraction(before,matched[i]);
          total+=delta;
          if(base.r42_rank_mild_oof[i]<slice.threshold)missed+=delta;
        }
        if(Math.abs(total/positive.length-points.blend.gain_vs_e58)>1e-10)
          throw new Error('Matched atypicality rank diagnostic differs');
        points.blend.missed_fraud_vs_e58={reference:'Matched 10% E58 blend',frauds:slice.positives,
          total_frauds:positive.length,mean_pair_win_delta:missed/slice.positives,
          pooled_auc_contribution:missed/positive.length,
          remaining_fraud_contribution:(total-missed)/positive.length,global_gain:total/positive.length};
        if (fourier || countTree) {
          const againstChampion = pairedAucPlacement(base.r42_rank_mild_oof, candidate, positive, negative);
          const againstE58 = pairedAucPlacement(matched, candidate, positive, negative);
          if (Math.abs(againstChampion.delta-gain)>1e-10 ||
              Math.abs(againstE58.delta-points.blend.gain_vs_e58)>1e-10)
            throw new Error('Independent Fourier paired AUC delta differs');
          points.blend.paired_fixed_prediction_ci95 = againstChampion.interval;
          points.blend.paired_fixed_prediction_ci95_vs_e58 = againstE58.interval;
        }
      }
      points.blend.primary_pass &&= points.blend.gain_vs_e58>0 && points[recipeKind].auc>points.excess_risk.auc;
      if(countTree) {
        const rawTree=blend(base.r42_rank_mild_oof,z.r63_raw_tree_oof);
        points.blend.gain_vs_raw_tree=auc-rocAuc(z.target,rawTree);
        points.blend.primary_pass &&= points.blend.gain_vs_raw_tree>0 && points.count_tree.auc>points.raw_tree.auc;
      }
    }
    if(densityRecipe){
      points.blend.gain_vs_diagonal=auc-rocAuc(z.target,blend(base.r42_rank_mild_oof,z.r56_density_diagonal_oof));
      points.blend.primary_pass &&= points.blend.gain_vs_diagonal>0;
    }
    if(pairedRecipe){
      const r52=readPredictionArchive('artifacts/round52/predictions.npz');
      points[recipeKind].control_replay_auc_delta=points.interaction_te.auc-rocAuc(z.target,r52.r52_interaction_te_oof);
      if(Math.abs(points[recipeKind].control_replay_auc_delta)>1e-6)throw new Error('Archived E56 control replay differs');
      points.blend.gain_vs_e56=auc-rocAuc(z.target,blend(base.r42_rank_mild_oof,r52.r52_interaction_te_oof));
      if(frequencyRecipe) points.blend.primary_pass &&= points.blend.gain_vs_e56>0 &&
        points.source_frequency.auc>points.interaction_te.auc;
    }
  }
  if (frequencyRecipe && smoke) {
    const p=summary.resource_probe, f=summary.c1_progress[0];
    const width=1069+extraColumns(recipeKind);
    const fitRows=z.target.length-folds[0].length;
    const queryRows=folds[0].length+z.test_id.length;
    const seconds=(cpuFrequency?p.setup_seconds:0)+300+1.5*5*(f.fit_seconds*fitRows/90000+f.query_seconds*queryRows/10000);
    const host=p.baseline_rss+1.3*Math.max(0,p.peak_rss-p.baseline_rss)*fitRows/90000;
    const core=1.3*8*fitRows*(width+5);
    const deviceMeasurements = cpuFrequency ? p.setup_seconds>=0 :
      p.gpu_total_bytes>0 && Math.abs(p.gpu_core_projection-core)<1e-5;
    const devicePass = cpuFrequency || core<=.8*p.gpu_total_bytes;
    if (p.fit_rows!==90000||p.query_rows!==10000||!(f.fit_seconds>0&&f.query_seconds>0)||
        ![[p.full_seconds_projection,seconds],[p.host_projection,host]]
          .every(([reported,expected])=>expected>0&&Math.abs(reported-expected)<1e-5)||
        !(p.baseline_rss>0&&p.peak_rss>=p.baseline_rss&&p.host_limit>0&&deviceMeasurements)||
        p.gate_passed!==(seconds<=10800&&host<=.8*p.host_limit&&devicePass))
      throw new Error('E61 resource replay differs');
  }
  if (densityRecipe && smoke) {
    const p=summary.resource_probe, f=summary.c1_progress[0];
    const n=z.target.length-folds[0].length, queryRows=folds[0].length+z.test_id.length;
    const projected=p.setup_seconds+300+1.3*5*(f.fit_seconds*n/90000+f.query_seconds*queryRows/10000);
    const host=p.baseline_rss+1.3*Math.max(0,p.peak_rss-p.baseline_rss)*n/90000;
    if(!(p.setup_seconds>=0&&f.fit_seconds>0&&f.query_seconds>0&&p.host_limit>0&&p.peak_rss>=p.baseline_rss)||
       Math.abs(projected-p.full_seconds_projection)>1e-6||Math.abs(host-p.host_projection)>1e-5||
       p.gate_passed!==(projected<=3600&&host<=.8*p.host_limit))
      throw new Error('Gaussian CPU resource calculation differs');
  }
  if(replayE58&&smoke){
    const p=summary.resource_probe,f=summary.c1_progress[activeFolds[0]];
    const seconds=p.setup_seconds+300+1.3*5*(f.fit_seconds+f.query_seconds*439976/10000);
    if (p.fit_rows!==559968||p.query_rows!==10000||Math.abs(seconds-p.full_seconds_projection)>1e-6||
        p.host_projection!==p.peak_rss||p.gate_passed!==(seconds<=10800&&p.peak_rss<=.8*p.host_limit))
      throw new Error('E64 resource projection differs');
  }
  const audit={round,seed:Number(splitSeed),source_sha256:sha,points,resource_probe:summary.resource_probe,
    ...(replayE58?{sampled_correction_replay_max_error:maximumCorrectionReplayError}:{})};
  fs.writeFileSync(`${artifactDir}/recipe_audit.json`,JSON.stringify(audit,null,2));
  console.log(JSON.stringify(audit));
  return audit;
}

function auditTarget(prepare=false) {
  if(round!=='52'||prepare&&smoke)throw new Error('Target-encoding review requires round52');
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='audit_target_artifacts')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_target','exec'),ns)\nns['audit_target_artifacts']("+(smoke?'True':'False')+","+(prepare?'True':'False')+")\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Target-encoding audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);candidates=fs.existsSync(`${artifactDir}/candidates.json`)?JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`)):[];
  return JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).target_audit;
}

function auditTailArtifacts(review=false,prepare=false) {
  if(!['44','48'].includes(round)||(smoke||round==='48')&&review)throw new Error('Token-tail audit requires round44/48; existing blend review applies only to full44');
  const script="import ast,pathlib\nnames=['audit_token_tail_artifacts','review_token_tail_candidates']\nnodes=[n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None) in names]\nns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'audit_token_tail','exec'),ns)\n"+(review?"ns['review_token_tail_candidates']("+(prepare?'True':'False')+")\n":"ns['audit_token_tail_artifacts']("+(smoke?'True':'False')+","+round+")\n");
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Token-tail audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);
  if(fs.existsSync(`${artifactDir}/candidates.json`))candidates=JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`));
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));return review?s.token_tail_ensemble_audit:s.token_tail_audit;
}

function auditMultisource(prepare=false) {
  if(!['42','47','50','51','59'].includes(round)||smoke)throw new Error('Multisource audit requires full round42 or47');
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));
  loadVerifiedEnsembleSources(s,readPredictionArchive(`${artifactDir}/predictions.npz`),[10,11,12,14,20,21,22,37,...(['47','50','51','59'].includes(round)?[42]:[]),...(['50','51'].includes(round)?[47]:[]),...(round==='51'?[48,50]:[])]);
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='audit_multisource_artifacts')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_multisource','exec'),ns)\nns['audit_multisource_artifacts']("+(prepare?'True':'False')+","+round+")\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Multisource audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);candidates=JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`));
  const report=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).multisource_audit;
  return {...report,points:report.points};
}

function auditTan() {
  if(round!=='49')throw new Error('TAN audit requires49');
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='audit_categorical_tan')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_tan','exec'),ns)\nns['audit_categorical_tan']("+(smoke?'True':'False')+")\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('TAN independent audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);return JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).tan_audit;
}

function prepareCountInputs() {
  if(round!=='51')throw new Error('Count-matched ensemble inputs require round51');
  const source=spawnSync(process.execPath,['kaggle.mjs','audit-tail','--round=48'],{encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024});
  if(source.status!==0)throw new Error('Complete independently audited five-fold48 required: '+String(source.stderr||source.stdout).slice(-1200));
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='prepare_countmatched_inputs')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'prepare_countmatched','exec'),ns)\nns['prepare_countmatched_inputs']()\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Count-matched input preparation failed: '+String(result.stderr||result.stdout).slice(-2000));
  console.log(result.stdout);
}

function auditSupportComparison(prepare=false) {
  if(round!=='39'||smoke)throw new Error('Support comparison audit requires full round39');
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));
  loadVerifiedEnsembleSources(s,readPredictionArchive(`${artifactDir}/predictions.npz`),[10,11,12,14,20,21,22,37,38]);
  const prior=spawnSync(process.execPath,['kaggle.mjs','audit-support','--round=38'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:2*1024*1024});
  if(prior.status!==0)throw new Error('Support parent audit failed: '+String(prior.stderr||prior.stdout).slice(-1500));
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='audit_support_comparison')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_support_comparison','exec'),ns)\nns['audit_support_comparison']("+(prepare?'True':'False')+")\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Support comparison audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);candidates=JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`));
  return JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).support_comparison_audit;
}

function auditSupport() {
  if(round!=='38'||smoke)throw new Error('Support audit requires full round38');
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text(encoding='utf8')).body if getattr(n,'name',None)=='audit_support_artifacts')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_support','exec'),ns)\nns['audit_support_artifacts']()\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Support audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);return JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).support_model_audit;
}

function auditExpansion(prepare=false) {
  if(round!=='37')throw new Error('Expansion audit requires round37');
  const script="import ast,pathlib\nf=next(n for n in ast.parse(pathlib.Path('model.py').read_text()).body if getattr(n,'name',None)=='audit_expansion_artifacts')\nns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'audit_expansion','exec'),ns)\nns['audit_expansion_artifacts']("+(prepare?'True':'False')+")\n";
  const result=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(result.status!==0)throw new Error('Expansion audit failed: '+String(result.stderr||result.stdout).slice(-2500));
  console.log(result.stdout);
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));candidates=JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`));return s.expansion_audit;
}

function auditNegativeCleanlab() {
  if(round!=='35'||smoke)throw new Error('Negative-only Cleanlab audit requires full35');
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('\"\"\"Kaggle cumulative modeling:').slice(1).join('\"\"\"Kaggle cumulative modeling:')).digest('hex');
  const c=s.negative_cleanlab_config,parent=JSON.parse(fs.readFileSync('artifacts/round33/summary.json'));
  if(s.status!=='complete'||s.code_sha256!==hash||r.pipeline_sha256!==hash||s.feature_release!=='C2'||s.split_seed!==42||s.folds!==5||Object.keys(s.c1_progress).length!==5||
      !c?.positive_rows_preserved||c.negative_prune_cap!==.02||c.quality_floor!==.25||c.semantic_features!==909||c.smooth_features!==150||c.smooth_l2_multiplier!==10||
      !c.teachers_reused_without_refitting||c.target_relabeling!==false||c.parent_round!==33||c.parent_code_sha256!==parent.code_sha256||
      c.parent_archive_sha256!==crypto.createHash('sha256').update(fs.readFileSync('artifacts/round33/predictions.npz')).digest('hex')||
      c.parent_archive_sha256!==r.negative_cleanlab_parent?.archive_sha256||!parent.cleanlab_model_audit?.inner_and_outer_boundaries_verified||
      JSON.stringify(s.fingerprints)!==JSON.stringify(parent.fingerprints)||s.versions.cleanlab!=='2.9.0')throw new Error('Negative-only Cleanlab source/parent/config differs');
  for(let f=0;f<5;f++) {
    const p=s.c1_progress[f],d=p.quality_diagnostics;
    if(p.features!==909||p.interaction_features!==150||p.outer_training_rows!==559968||p.fit_rows!==d.kept_rows||p.device!=='cuda:0'||
        d.removed_positive!==0||d.removed_negative>Math.floor(.02*d.original_class_counts[0])||p.fit_rows!==559968-d.removed_negative)throw new Error('Negative-only Cleanlab boundary differs');
    for(const name of ['r35_negative_pruned','r35_negative_weighted']) {
      const q=p.models[name];if(q.rows!==p.fit_rows||q.preprocessing_fit_rows!==p.fit_rows||q.semantic_features!==909||q.extra_features!==150||q.new_columns!==150||
          q.backend!=='cupy'||q.weighted!==true||q.old_C!==.02||q.old_l1_ratio!==.5||q.new_l2_multiplier!==10||q.max_kkt_residual>=1e-5||
          q.final_objective>q.initial_objective+1e-12||q.baseline_certificate.rows!==p.fit_rows||q.baseline_certificate.max_kkt_residual>=1e-5||
          Math.abs(q.old_l1-25/q.rows)>1e-12||Math.abs(q.new_l2-250/q.rows)>1e-12||Math.abs(q.weight_sum-q.rows)>1e-5||
          Math.abs(q.class_weight_sums[1]/q.weight_sum-d.original_class_counts[1]/559968)>1e-8)throw new Error('Negative-only Cleanlab numerical/class-weight certificate differs');
    }
  }
  const script=`import os,sys,pathlib,json,ast\nsys.path.insert(0,str(pathlib.Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))\nimport numpy as np\np=pathlib.Path(${JSON.stringify(artifactDir)});r=json.loads((p/'remote.json').read_text());s=json.loads((p/'summary.json').read_text())\nf=next(n for n in ast.parse(r['pipelineSource']).body if getattr(n,'name',None)=='negative_cleanlab_policy');ns=dict(np=np);exec(compile(ast.Module(body=[f],type_ignores=[]),'frozen_policy','exec'),ns)\nwith np.load('artifacts/round33/predictions.npz',allow_pickle=False) as parent,np.load(p/'predictions.npz',allow_pickle=False) as child:\n for key in ['train_id','test_id','target','fold']:assert np.array_equal(parent[key],child[key])\n checked=[]\n for f in range(5):\n  ids=parent[f'cleanlab_train_index_f{f}'];assert np.all(parent['fold'][ids]!=f)\n  policy=ns['negative_cleanlab_policy'](parent['target'][ids],parent[f'cleanlab_quality_f{f}'],parent[f'cleanlab_pruned_f{f}'])\n  for key in ['removed','restored','weighted']:\n   assert np.allclose(policy[key],child[f'negative_cleanlab_{key}_f{f}'],atol=1e-10,rtol=1e-10),key\n  assert np.all(policy['keep'][parent['target'][ids]==1])\n  assert policy['metadata']==s['c1_progress'][str(f)]['quality_diagnostics']\n  checked.append(dict(fold=f,kept=int(policy['keep'].sum()),removed_negative=int(policy['removed'].sum()),removed_positive=0))\nprint(json.dumps(dict(replayed=checked)))\n`;
  const replay=spawnSync(path.join(os.tmpdir(),'fraud-python-syntax','python.exe'),['-'],{input:script,encoding:'utf8',windowsHide:true,timeout:120000,maxBuffer:1024*1024,env:{...process.env,OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2',MKL_NUM_THREADS:'2'}});
  if(replay.status!==0)throw new Error('Negative-only Cleanlab replay failed: '+String(replay.stderr||replay.stdout).slice(-2000));
  const reproduced=JSON.parse(replay.stdout.trim());
  if(reproduced.replayed?.length!==5||reproduced.replayed.some((p,f)=>p.fold!==f||p.removed_positive!==0||p.kept!==s.c1_progress[f].fit_rows||p.removed_negative!==s.c1_progress[f].quality_diagnostics.removed_negative))throw new Error('Negative-only replay coverage differs');
  s.negative_cleanlab_audit={verified_at:new Date().toISOString(),source_sha256:hash,parent_sha256:c.parent_archive_sha256,outer_isolation_verified:true,
    every_observed_positive_preserved:true,all_features_retained:true,quality_policy_replayed:reproduced};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s.negative_cleanlab_audit));return s.negative_cleanlab_audit;
}

function auditSmoothProbe() {
  if(round!=='31'||!smoke)throw new Error('Audit the E39 resource probe only');
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  const p=s.resource_probe,c=s.smooth_config,m=s.smooth_feature_metadata;
  const pairs=[['amount_usd','account_balance_usd'],['velocity_score','txn_count_last_24h'],
    ['velocity_score','hours_since_last_txn'],['merchant_risk_score','amount_usd'],['customer_age','card_age_months']];
  if(s.status!=='smoke_complete'||s.feature_release!=='C2'||s.folds!==0||s.reference_folds!==5||s.split_seed!==42||
      hash!==s.code_sha256||hash!==r.pipeline_sha256||s.source.feature_matches_train!==0||s.source.feature_matches_test!==0||
      c.semantic_features!==909||c.old_C!==.02||c.old_l1_ratio!==.5||JSON.stringify(c.l2_multipliers)!=='[1,10]'||
      c.full_time_gate_seconds!==19800||c.full_memory_fraction!==.8||c.probe_rows!==170000||c.max_probe_seconds!==1800||
      c.auth_risk!==true||c.quantile_knots!==4||c.degree!==3||JSON.stringify(c.pairs)!==JSON.stringify(pairs)||
      JSON.stringify(m.pairs)!==JSON.stringify(pairs))throw new Error('E39 source/configuration identity differs');
  for(const [name,expected] of Object.entries(s.fingerprints)) {
    const file=name==='source'?'data/original/credit_card_fraud_2026.csv':`data/${name}.csv`;
    if(crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')!==expected)throw new Error('E39 local dataset fingerprint differs');
  }
  if(!p.gate_passed||!p.cuda_verified||!p.finite_inference_verified||p.fit_rows!==170000||p.semantic_features!==909||
      !(p.base_columns>0&&p.extra_columns>0&&p.extra_columns<=256&&p.base_columns+p.extra_columns<=1536)||
      !(p.probe_seconds>0&&p.probe_seconds<1800)||!(p.full_seconds_projection>0&&p.full_seconds_projection<=19800)||
      !(p.gpu_total_bytes>0&&p.full_core_memory_projection>0&&p.full_core_memory_projection<=.8*p.gpu_total_bytes)||
      p.baseline_certificate.rows!==170000||!(p.baseline_certificate.max_kkt_residual<1e-5)||
      p.joint_fits.length!==2||s.smooth_backend_equivalence.length!==2||m.fit_rows!==170000||m.output_columns!==p.extra_columns||
      m.feature_names.length!==p.extra_columns||new Set(m.feature_names).size!==p.extra_columns)throw new Error('E39 measured resource/numerical gate failed');
  const expectedMemory=1.3*8*559968*(p.base_columns+p.extra_columns+4);
  const expectedTime=300+1.5*5*559968/170000*(2*p.feature_seconds+p.baseline_seconds+p.joint_fits.reduce((sum,f)=>sum+f.seconds,0));
  if(Math.abs(p.full_core_memory_projection-expectedMemory)>1||Math.abs(p.full_seconds_projection-expectedTime)>1e-6)throw new Error('E39 resource projection did not reconstruct');
  for(let i=0;i<2;i++) {
    const factor=i===0?1:10,f=p.joint_fits[i],e=s.smooth_backend_equivalence[i];
    if(f.rows!==170000||f.backend!=='cupy'||f.old_columns!==p.base_columns||f.new_columns!==p.extra_columns||
        f.old_C!==.02||f.old_l1_ratio!==.5||f.new_l2_multiplier!==factor||!(f.max_kkt_residual<1e-5)||
        !(f.final_objective<=f.initial_objective+1e-12)||!(f.seconds>0)||
        Math.abs(f.old_l1-25/170000)>1e-12||Math.abs(f.old_l2-25/170000)>1e-12||Math.abs(f.new_l2-factor*25/170000)>1e-12||
        e.multiplier!==factor||!(e.max_logit_error<1e-4)||!(e.cuda_certificate<1e-5))throw new Error('E39 joint objective/CUDA equivalence failed');
  }
  const a=readPredictionArchive(`${artifactDir}/predictions.npz`),ids=a.smooth_probe_fit_index;
  if(s.fold_sha256!=='6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04'||
      a.fold?.length!==699960||predictionArrayHash(a.fold)!==s.fold_sha256||
      !ids||ids.length!==170000||new Set(ids).size!==170000||ids.some(i=>i<0n||i>=699960n||a.fold[Number(i)]===0)||
      Object.keys(a).some(k=>/_oof$|_test$/.test(k)))throw new Error('E39 probe IDs or no-CV contract differs');
  s.smooth_probe_audit={verified_at:new Date().toISOString(),source_sha256:hash,full_c2_retained:true,
    cuda_objective_verified:true,resource_projection_verified:true,no_auc_selection:true,
    limitation:'Resource probe only; full E39 CV is not launched or qualified by this audit.'};
  fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));console.log(JSON.stringify(s.smooth_probe_audit));
}

async function diagnoseEnsemble() {
  if(!['29','30','32','34','36'].includes(round))throw new Error('Diagnose a completed incremental ensemble round');
  const summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath));
  const points=(s.neural_ensemble_audit??s.column_evidence_audit??s.smooth_ensemble_audit??s.cleanlab_ensemble_audit)?.points;
  if(s.status!=='complete'||!points?.length)throw new Error('Completed audited ensemble required');
  const selected=argument?points.find(p=>p.model===argument):[...points].sort((a,b)=>b.oof_auc-a.oof_auc)[0];
  if(!selected)throw new Error('Unknown diagnostic candidate');
  const a=readPredictionArchive(`${artifactDir}/predictions.npz`),base=a[`r${round}_champion_oof`],candidate=a[selected.model+'_oof'];
  const pos=[],neg=[];for(let i=0;i<a.target.length;i++)(a.target[i]?pos:neg).push(i);
  const {dp,delta,se,interval} = pairedAucPlacement(base,candidate,pos,neg);
  if(Math.abs(delta-selected.gain)>1e-10)throw new Error('Independent pairwise AUC delta failed');
  const byRow=new Float64Array(a.target.length);for(let k=0;k<pos.length;k++)byRow[pos[k]]=dp[k];
  const edges=[0,.001,.01,.05,.2,.5,1.000001],bands=edges.slice(0,-1).map((v,i)=>({lower:v,upper:edges[i+1],positives:0,pair_delta_sum:0}));
  for(const i of pos){const b=bands.find(b=>base[i]>=b.lower&&base[i]<b.upper);b.positives++;b.pair_delta_sum+=byRow[i];}
  function correlation(x,y) {
    let sx=0,sy=0,sxx=0,syy=0,sxy=0;
    for(let i=0;i<x.length;i++){sx+=x[i];sy+=y[i];sxx+=x[i]*x[i];syy+=y[i]*y[i];sxy+=x[i]*y[i];}
    return (sxy-sx*sy/x.length)/Math.sqrt((sxx-sx*sx/x.length)*(syy-sy*sy/x.length));
  }
  const correlations={candidate_with_champion:correlation(base,candidate)};
  if(round==='29') {
    const teacher=readPredictionArchive('artifacts/round20/predictions.npz').r20_teacher_elastic_oof;
    correlations.neural_mean_with_elastic_teacher=correlation(a.r29_nn_mean_oof,teacher);
    correlations.neural_mean_with_champion=correlation(a.r29_nn_mean_oof,base);
  }
  function csvFields(line) {
    const fields=[];let value='',quoted=false;
    for(let i=0;i<line.length;i++) {
      const c=line[i];if(c==='"'){if(quoted&&line[i+1]==='"'){value+='"';i++;}else quoted=!quoted;}
      else if(c===','&&!quoted){fields.push(value);value='';}else value+=c;
    }
    if(quoted)throw new Error('Unexpected multiline CSV field');fields.push(value);return fields;
  }
  const rawColumns=['merchant_category','card_type','auth_method','channel','device_type'],groups=Object.fromEntries(rawColumns.map(c=>[c,new Map()]));
  const readline=await import('node:readline');let header,rows=0;
  for await(const line of readline.createInterface({input:fs.createReadStream('data/train.csv'),crlfDelay:Infinity})) {
    if(!line)continue;const fields=csvFields(line);
    if(!header){header=fields;continue;}
    if(fields.length!==header.length||Number(fields[header.indexOf('id')])!==rows||Number(fields[header.indexOf('is_fraud')])!==a.target[rows])throw new Error('Raw category/target alignment differs');
    for(const name of rawColumns) {
      const value=fields[header.indexOf(name)],bucket=groups[name].get(value)??{value,rows:0,positives:0,pair_delta_sum:0};
      bucket.rows++;bucket.positives+=a.target[rows];bucket.pair_delta_sum+=byRow[rows];groups[name].set(value,bucket);
    }
    rows++;
  }
  if(rows!==a.target.length)throw new Error('Raw CSV row coverage differs');
  const hash=crypto.createHash('sha256');for await(const chunk of fs.createReadStream('data/train.csv'))hash.update(chunk);
  if(hash.digest('hex')!==s.sources[20].fingerprints.train)throw new Error('Diagnostic raw training fingerprint differs');
  const summarize=b=>({...(b.value!==undefined?{value:b.value,rows:b.rows}:{lower:b.lower,upper:b.upper}),positives:b.positives,
    pooled_auc_delta_contribution:b.pair_delta_sum/pos.length,mean_pair_win_delta:b.positives?b.pair_delta_sum/b.positives:null});
  const report={verified_at:new Date().toISOString(),model:selected.model,positives:pos.length,negatives:neg.length,
    paired_auc_delta:delta,conditional_delong_se:se,conditional_normal_95_interval:interval,correlations,
    risk_bands:bands.map(summarize),categories:Object.fromEntries(rawColumns.map(c=>[c,[...groups[c].values()].map(summarize)])),
    method:'Tie-aware positive/negative placement differences. Group contributions attribute each positive against all negatives; they are not within-group AUCs.',
    limitation:'Conditional fixed-prediction IID-row approximation; excludes fitting, repeated-CV and model-selection uncertainty. OOF fitting dependencies prevent an unbiased significance claim.'};
  s.error_diagnostics=report;fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));
  console.log(JSON.stringify({...report,categories:Object.fromEntries(rawColumns.map(c=>[c,report.categories[c].length]))}));
}
function auditFoundationEnsembles() {
  if(round!=='25')throw new Error('Foundation ensemble audit requires round25');
  auditPredictions();
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if(s.status!=='complete'||s.names.length!==14||s.names[13]!=='r23_tabicl'||hash!==s.code_sha256||hash!==r.pipeline_sha256)throw new Error('Foundation ensemble frozen source incomplete');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`),stores={};
  for(const n of [10,11,12,14,20,21,22,23]) {
    const file=`artifacts/round${n}/predictions.npz`,source=JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`));
    const actual=crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
    if(source.code_sha256!==s.sources[n].code_sha256)throw new Error('Foundation ensemble source code changed');
    stores[n]=readPredictionArchive(file);
    if(actual!==s.sources[n].sha256) {
      const proof=s.foundation_source_reconciliation?.[n];
      const names={11:['r11_e13_xgb_margin'],12:['r12_elastic_verified'],14:['r14_realmlp'],20:['r20_teacher_elastic','r20_residual_control','r20_distilled']}[n];
      const required=['train_id','test_id','target','fold',...(names??[]).flatMap(k=>[k+'_oof',k+'_test'])];
      if(!names||!proof||proof.remote_archive_sha256!==s.sources[n].sha256||proof.local_augmented_archive_sha256!==actual||required.some(k=>!stores[n][k]||proof.exact_array_sha256[k]!==predictionArrayHash(stores[n][k])))throw new Error('Foundation ensemble input source changed without exact remote-array reconciliation');
    }
    for(const key of ['train_id','test_id','target','fold'])if(arrays[key].length!==stores[n][key].length||arrays[key].some((v,i)=>v!==stores[n][key][i]))throw new Error('Foundation ensemble alignment changed');
  }
  const f=JSON.parse(fs.readFileSync('artifacts/round23/summary.json'));
  if(f.status!=='complete'||f.feature_release!=='C2'||Object.keys(f.c1_progress).length!==5)throw new Error('Incomplete foundation source');
  for(let k=0;k<5;k++) {
    const p=f.c1_progress[k],ids=stores[23][`tabicl_context_index_f${k}`];
    if(p.features!==909||p.model_features!==92||p.fit_rows!==559968||p.teacher_certificate.rows!==559968||!(p.teacher_certificate.max_kkt_residual<1e-5)||!p.device.startsWith('cuda')||
      !ids||ids.length!==20000||new Set(ids).size!==20000||ids.some(i=>i<0n||i>=699960n||arrays.fold[Number(i)]===k))throw new Error('Foundation outer partition evidence differs');
  }
  for(const [key,expected] of Object.entries(s.public_hashes))if(crypto.createHash('sha256').update(fs.readFileSync(`data/public_gpt2/${key}.npy`)).digest('hex')!==expected)throw new Error('GPT2 frozen input changed');
  const streams=[[12,'r12_elastic_verified'],[20,'r20_teacher_elastic'],[20,'r20_residual_control'],[20,'r20_distilled'],[10,'r10_glm_boost'],[11,'r11_e13_xgb_margin'],[14,'r14_realmlp']];
  let maximum=0;
  for(const suffix of ['_oof','_test']) {
    const baseline=stores[22]['r22_rank_expanded_mild'+suffix],foundation=stores[23]['r23_tabicl'+suffix];
    if(arrays['r25_champion'+suffix].some((v,i)=>v!==baseline[i])||arrays['r25_tabicl'+suffix].some((v,i)=>v!==foundation[i]))throw new Error('Foundation reference prediction changed');
    for(const w of [.05,.10,.20]) {
      const name='r25_fixed_'+Math.round(w*100).toString().padStart(3,'0');
      if(s.details[name].config.tabicl_weight!==w)throw new Error('Foundation fixed blend configuration changed');
      for(let i=0;i<baseline.length;i++)maximum=Math.max(maximum,Math.abs(Math.fround((1-w)*baseline[i]+w*foundation[i])-arrays[name+suffix][i]));
    }
    const pub=readNpy(fs.readFileSync(`data/public_gpt2/${suffix==='_oof'?'oof':'test'}.npy`)),cols=streams.map(([n,k])=>stores[n][k+suffix]);
    cols.push(Float64Array.from(pub,v=>1/(1+Math.exp(-v))));
    for(const n of ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm'])cols.push(stores[22]['external_'+n+suffix]);
    cols.push(foundation);const z=cols.map(percentileLogits);
    for(const kind of ['strong','mild']) {
      const name='r25_rank_'+kind,c=s.details[name].config;
      if(c.C!==(kind==='strong'?.01:1)||JSON.stringify(c.inputs)!==JSON.stringify(s.names)||c.fold_models.length!==5||new Set(c.fold_models.map(m=>m.fold)).size!==5)throw new Error('Foundation rank configuration differs');
      for(const m of [...c.fold_models,c.full_model])if(m.coefficients.length!==14||m.scaler_mean.length!==14||m.scaler_scale.length!==14||m.scaler_scale.some(v=>!(v>0))||!Number.isFinite(m.intercept))throw new Error('Invalid foundation meta coefficients');
      for(let i=0;i<baseline.length;i++) {
        const m=suffix==='_test'?c.full_model:c.fold_models.find(m=>m.fold===arrays.fold[i]);
        if(suffix==='_oof'&&m.fit_rows!==559968)throw new Error('Foundation meta fit row count differs');
        let v=m.intercept;for(let j=0;j<14;j++)v+=m.coefficients[j]*(z[j][i]-m.scaler_mean[j])/m.scaler_scale[j];
        maximum=Math.max(maximum,Math.abs(1/(1+Math.exp(-v))-arrays[name+suffix][i]));
      }
    }
  }
  if(!(maximum<2e-7))throw new Error('Foundation ensemble prediction reconstruction failed');
  const foldRows=Array.from({length:5},(_,f)=>Array.from(arrays.fold.keys()).filter(i=>arrays.fold[i]===f));
  const baseline=arrays.r25_champion_oof,base=rocAuc(arrays.target,baseline),baseFold=foldRows.map(ids=>rocAuc(arrays.target,baseline,ids));
  if(Math.abs(base-s.baseline_oof_auc)>1e-10)throw new Error('Foundation baseline AUC changed');
  const points=Object.keys(s.details).filter(n=>n!=='r25_champion').map(model=>{
    const oof_auc=rocAuc(arrays.target,arrays[model+'_oof']),fold_deltas=foldRows.map((ids,k)=>rocAuc(arrays.target,arrays[model+'_oof'],ids)-baseFold[k]);
    if(fold_deltas.some((v,k)=>Math.abs(v-s.details[model].fold_deltas[k])>1e-10))throw new Error('Foundation fold delta did not reconstruct');
    return {model,oof_auc,gain:oof_auc-base,fold_deltas,fold_wins:fold_deltas.filter(v=>v>0).length};
  });
  s.foundation_ensemble_audit={verified_at:new Date().toISOString(),frozen_inputs_and_source_verified:true,max_prediction_error:maximum,research_meta_cv_only:true,points};
  fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s.foundation_ensemble_audit));
  return s.foundation_ensemble_audit;
}
function prepareFoundationSubmissions() {
  const audit=auditFoundationEnsembles(),summaryPath=`${artifactDir}/summary.json`,s=JSON.parse(fs.readFileSync(summaryPath));
  if(s.foundation_submission_review)throw new Error('Foundation decisions already locked; use audit or submit');
  const arrays=readPredictionArchive(`${artifactDir}/predictions.npz`);
  const selected=audit.points.filter(p=>p.gain>=.00005&&p.fold_wins>=4).sort((a,b)=>b.oof_auc-a.oof_auc).slice(0,2);
  candidates=selected.map(p=>{
    const filename=`submission_foundation_${p.model.slice(4)}.csv`;
    fs.writeFileSync(`${artifactDir}/${filename}`,'id,is_fraud\n'+Array.from(arrays[p.model+'_test'],(v,i)=>`${arrays.test_id[i]},${v.toFixed(10)}`).join('\n')+'\n');
    return {model:p.model,filename,oof_auc:p.oof_auc,research_only:true,description:`TabICLv2 incremental ${p.model}; full C2 909 features through projection; research meta5fold42 ${p.oof_auc}, not nested; public CC0 goodpjw2008+megayak and GPT2 Masaya Kawamata/Chris Deotte CC BY4`,sha256:crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${filename}`)).digest('hex')};
  });
  if(new Set(candidates.map(c=>c.sha256)).size!==candidates.length)throw new Error('Duplicate foundation submission bytes');
  if(candidates.length)validateSubmissions(arrays);
  s.foundation_submission_review={authorization:'User requested diverse models and multiple submissions',locked_before_public_scoring_at:new Date().toISOString(),minimum_gain:.00005,minimum_fold_wins:4,research_meta_cv_only:true,points:audit.points,candidates};
  s.candidates=candidates;fs.writeFileSync(summaryPath,JSON.stringify(s,null,2));fs.writeFileSync(`${artifactDir}/candidates.json`,JSON.stringify(candidates,null,2));console.log(JSON.stringify(s.foundation_submission_review));
}
function auditDomain() {
  if (round !== '19') throw new Error('Domain diagnostic is in round 19');
  const s = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
  const launch = JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`, 'utf8'));
  const hash = crypto.createHash('sha256').update(launch.pipelineSource.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if (s.status !== 'complete' || s.prediction_kind !== 'domain_shift_diagnostic_not_fraud' || hash !== s.code_sha256 ||
      s.domain_features.length !== 24 || new Set(s.domain_features).size !== 24 ||
      s.domain_features.some(c => ['id', 'is_fraud'].includes(c)) ||
      s.domain_params.n_estimators !== 300 || s.domain_params.n_jobs !== 2)
    throw new Error('Domain source, feature or fixed-configuration contract failed');
  const reference = JSON.parse(fs.readFileSync('artifacts/round15/summary.json', 'utf8'));
  for (const key of ['train', 'test']) if (s.fingerprints[key] !== reference.fingerprints[key])
    throw new Error('Domain diagnostic uses a different competition dataset');
  const a = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const {sample_id: ids, domain_target: target, domain_fold: fold, r19_domain_oof: oof} = a;
  if ([ids, target, fold, oof].some(v => !v || v.length !== 100000) || new Set(ids).size !== 100000 ||
      target.some((y, i) => ![0, 1].includes(y) || (ids[i] < 699960n ? y !== 0 : y !== 1)) ||
      oof.some(p => !Number.isFinite(p) || p < 0 || p > 1) || fold.some(f => f < 0 || f > 4))
    throw new Error('Invalid sampled domain targets, coverage or predictions');
  const pooled = rocAuc(target, oof);
  const scores = Array.from({length: 5}, (_, f) => {
    const rows = Array.from(fold.keys()).filter(i => fold[i] === f);
    if (rows.length !== 20000 || rows.reduce((sum, i) => sum + target[i], 0) !== 10000)
      throw new Error('Domain stratified-fold counts changed');
    return rocAuc(target, oof, rows);
  });
  if (Math.abs(pooled - s.domain_auc) > 1e-12 || scores.some((v, i) => Math.abs(v - s.domain_fold_auc[i]) > 1e-12))
    throw new Error('Independent domain AUC reconstruction failed');
  const detected = pooled >= .55 && scores.filter(v => v > .53).length >= 4;
  if (detected !== s.strong_shift_detected) throw new Error('Domain threshold was changed after evaluation');
  s.domain_audit = {frozen_source_verified: true, sampled_ids_verified: true,
    membership_auc: pooled, fold_auc: scores, strong_shift_detected: detected,
    note: 'Dataset-membership AUC, not fraud AUC; this model never generates a competition candidate'};
  fs.writeFileSync(`${artifactDir}/summary.json`, JSON.stringify(s, null, 2));
  console.log(JSON.stringify(s.domain_audit, null, 2));
}

function requireTabiclProbe(sourceOverride) {
  if(round!=='23'||smoke)throw new Error('Full TabICL launch gate requires round23 without --smoke');
  const probeDir='artifacts/round23/preflight';
  const s=JSON.parse(fs.readFileSync(`${probeDir}/summary.json`,'utf8'));
  const r=JSON.parse(fs.readFileSync(`${probeDir}/remote.json`,'utf8'));
  const frozen=r.pipelineSource.replace(/\r\n?/g,'\n'),current=(sourceOverride??fs.readFileSync('model.py','utf8')).replace(/\r\n?/g,'\n');
  const hash=crypto.createHash('sha256').update(frozen.split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  const p=s.resource_probe,c=s.tabicl_config;
  if(s.status!=='smoke_complete'||s.split_seed!==42||s.feature_release!=='C2'||s.code_sha256!==hash||r.pipeline_sha256!==hash||current!==frozen)
    throw new Error('Complete matching frozen C2 TabICL probe required');
  if(!p?.cuda_verified||!p.device?.startsWith('cuda')||p.context_rows!==20000||p.query_rows!==4096||p.semantic_features!==909||p.model_features!==92||
    !(p.gpu_total_bytes>0)||!(p.gpu_peak_reserved>0)||p.gpu_peak_reserved>.8*p.gpu_total_bytes||
    !(p.cache_seconds>0)||!(p.query_seconds>0)||!(p.full_fivefold_inference_seconds_projection>0)||p.full_fivefold_inference_seconds_projection>5400)
    throw new Error('TabICL memory/CUDA/time preflight gate failed');
  if(c.context_rows!==20000||c.components!==64||c.estimators!==2||c.query_chunk!==4096||s.versions.tabicl!=='2.2.0'||
    c.checkpoint_revision!=='4dcd344ece2c00be9e831fdd35bed57b5ad83e19'||c.checkpoint_sha256!=='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0')
    throw new Error('Pinned foundation model or representation changed');
  const cert=s.solver_checks.findLast(v=>v.elastic&&v.rows===20000);
  if(!cert||!(cert.max_kkt_residual<1e-5)||s.source.feature_matches_train!==0||s.source.feature_matches_test!==0)throw new Error('TabICL teacher/source certificate failed');
  const parent=JSON.parse(fs.readFileSync('artifacts/round20/summary.json','utf8'));
  for(const key of ['train','test','source'])if(s.fingerprints[key]!==parent.fingerprints[key])throw new Error('TabICL data fingerprint changed');
  return {verified_at:new Date().toISOString(),source_sha256:hash,probe_version:r.executionVersion??r.versionNumber,resource_probe:p};
}
function requireComparableSourceRecipe() {
  const s = JSON.parse(fs.readFileSync('artifacts/round15/summary.json', 'utf8'));
  const h = JSON.parse(fs.readFileSync('artifacts/round16/summary.json', 'utf8'));
  const r = s.source_review;
  if (s.status !== 'complete' || h.status !== 'complete' || !r?.frozen_source_verified ||
      !r.original_only_teachers_verified || s.code_sha256 !== h.code_sha256 ||
      [r.internal, r.historical, r.blended].some(v => !Number.isFinite(v?.delta) || v.delta < -.00010))
    throw new Error('Complete comparable paired C2 recipe CV required before final refit');
  if (r.gates_passed) throw new Error('The E19 candidate qualifies; submit it before another full-data experiment');
  return s;
}

function prepareRefit(write = true) {
  if (round !== '17') throw new Error('Prepare the test-only full-data refit in round 17');
  const reference = requireComparableSourceRecipe();
  auditPublic();
  const summaryPath = `${artifactDir}/summary.json`;
  const s = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  const launch = JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`, 'utf8'));
  const parent = JSON.parse(fs.readFileSync('artifacts/round15/remote.json', 'utf8'));
  const hash = source => crypto.createHash('sha256').update(source.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if (hash(launch.pipelineSource) !== s.code_sha256 || hash(parent.pipelineSource) !== reference.code_sha256)
    throw new Error('Final-refit frozen source differs from its runtime or CV parent');
  const slice = (source, first, last) => {
    source = source.replace(/\r\n?/g, '\n').replaceAll('(15, 16, 17, 20)', '(15, 16)').replaceAll('(15, 16, 17)', '(15, 16)');
    const a = source.indexOf(first), b = source.indexOf(last, a + first.length);
    if (a < 0 || b < a) throw new Error('Cannot verify full-refit recipe component');
    return source.slice(a, b);
  };
  const components = [['source_continuous =', "summary['feature_packs'] = ALL_PACKS"],
    ['def run_c1_batch():', '    if ROUND == 14:\n']];
  for (const [a, b] of components)
    if (slice(launch.pipelineSource, a, b) !== slice(parent.pipelineSource, a, b))
      throw new Error('Final refit changed a feature, teacher or solver component');
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const cv = readPredictionArchive('artifacts/round15/predictions.npz');
  for (const key of ['train_id', 'test_id', 'target', 'fold'])
    if (arrays[key].length !== cv[key].length || arrays[key].some((v, i) => v !== cv[key][i]))
      throw new Error('Final-refit dataset/ID/fold reference differs from evaluated C2');
  for (const key of ['train', 'test', 'source'])
    if (s.fingerprints[key] !== reference.fingerprints[key]) throw new Error('Final-refit data changed');
  const stripTime = ({seconds, ...rest}) => rest;
  const certificate = s.solver_checks?.at(-1);
  if (s.status !== 'complete' || s.prediction_kind !== 'full_data_refit_test_only' ||
      s.folds !== 0 || s.reference_folds !== 5 ||
      s.full_fit_rows !== 699960 || s.full_fit_rows !== arrays.target.length || s.feature_count !== 909 ||
      certificate?.rows !== s.full_fit_rows || !(certificate.max_kkt_residual < 1e-5) ||
      certificate.columns !== s.design_columns || JSON.stringify(s.c1_configs) !== JSON.stringify(reference.c1_configs) ||
      JSON.stringify(s.versions) !== JSON.stringify(reference.versions) || s.encoding_seed !== reference.encoding_seed ||
      JSON.stringify(s.feature_packs) !== JSON.stringify(reference.feature_packs) ||
      JSON.stringify(stripTime(s.source_teachers)) !== JSON.stringify(stripTime(reference.source_teachers)) ||
      Object.keys(arrays).some(k => /_oof$/.test(k)))
    throw new Error('Full-row, feature, numerical, teacher or no-new-OOF requirement failed');
  const full = arrays.r17_elastic_full_refit_test, base = cv.r15_elastic_source_teachers_test;
  if (!full || full.length !== base.length || full.some(v => !Number.isFinite(v) || v < 0 || v > 1))
    throw new Error('Invalid final-refit test predictions');
  let sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
  for (let i = 0; i < full.length; i++) {const x = full[i], y = base[i]; sx += x; sy += y; xx += x*x; yy += y*y; xy += x*y;}
  const n = full.length, correlation = (xy - sx*sy/n) / Math.sqrt((xx - sx*sx/n)*(yy - sy*sy/n)), ratio = sx/sy;
  if (!(correlation >= .98) || !(ratio >= .8 && ratio <= 1.25))
    throw new Error('Full-refit prediction consistency needs investigation');
  const name = 'r17_full_refit_gpt2', logits = readNpy(fs.readFileSync('data/public_gpt2/test.npy'));
  arrays[name + '_test'] = Float32Array.from(full, (p, i) => .75*p + .25/(1 + Math.exp(-logits[i])));
  const report = {frozen_source_verified: true, parent_components_verified: true,
    test_only_no_new_oof_claim: true, reference_recipe_oof_auc: reference.source_review.blended.oof_auc,
    full_fit_rows: s.full_fit_rows, feature_count: 909, correlation_vs_cv_test_mean: correlation,
    probability_mean_ratio: ratio, weights: {full_refit_elastic: .75, public_gpt2: .25},
    caveat: 'No new full-refit OOF score. CV is the evaluated C2 recipe reference; additional-training-data benefit is unmeasured until scoring.'};
  if (write) {
    candidates = [{model: name, filename: 'submission_full_refit.csv', reference_oof_auc: report.reference_recipe_oof_auc,
      description: `C2 full-data fit 699960 rows/909 features; 75% elastic +25% GPT2; recipe 5fold CV reference ${report.reference_recipe_oof_auc}, no new full-fit OOF; GPT2 Masaya Kawamata/Chris Deotte, CC BY 4.0 v2`}];
    const c = candidates[0];
    fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' + Array.from(arrays[name + '_test'], (p, i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
    c.sha256 = crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');
    report.promoted_candidates = candidates; report.candidates_locked_before_public_scoring_at = new Date().toISOString();
    writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
    writeExperiments([...readExperiments().filter(r => r.run_id !== name), {run_id: name, status: 'complete',
      hypothesis: 'E21 fixed final-refit/GPT2 75/25 probability blend; reference CV only',
      cv: 'No new full-refit OOF; C2 recipe reference only', reference_oof_auc: report.reference_recipe_oof_auc,
      config: JSON.stringify(report.weights), prediction_keys: name + '_test'}]);
    s.full_refit_review = report; s.ensemble_review = report; s.candidates = candidates;
    fs.writeFileSync(summaryPath, JSON.stringify(s, null, 2));
    fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  }
  validateSubmissions(arrays);
  console.log(JSON.stringify(report, null, 2));
}

function reviewSource() {
  if (round !== '15') throw new Error('Review the paired C2 results in round 15');
  auditPredictions();
  auditPublic();
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const historical = readPredictionArchive('artifacts/round16/predictions.npz');
  const baseline = readPredictionArchive('artifacts/round12/predictions.npz');
  const oldBaseline = readPredictionArchive('artifacts/round13/predictions.npz');
  const summaryPath = `${artifactDir}/summary.json`;
  const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  const confirmation = JSON.parse(fs.readFileSync('artifacts/round16/summary.json', 'utf8'));
  for (const [which, s] of [['15', summary], ['16', confirmation]]) {
    const launch = JSON.parse(fs.readFileSync(`artifacts/round${which}/remote.json`, 'utf8'));
    const hash = crypto.createHash('sha256').update(launch.pipelineSource.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
    if (s.status !== 'complete' || s.feature_release !== 'C2' || hash !== s.code_sha256 || hash !== launch.pipeline_sha256 ||
        Object.keys(s.c1_progress).length !== 5 || Object.values(s.c1_progress).some(f => f.features !== 909 || !(f.max_kkt_residual < 1e-5)) ||
        s.source_teachers.rows !== 20000 || s.source_teachers.raw_basis_columns.length !== 13 ||
        s.source_teachers.training_data !== 'Independent original rows only' ||
        s.source.feature_matches_train !== 0 || s.source.feature_matches_test !== 0 ||
        s.c1_configs.C !== .02 || s.c1_configs.l1_ratio !== .5)
      throw new Error('C2 full-fold, numerical, source-only or frozen-source evidence failed');
    for (const key of ['train', 'test', 'source'])
      if (s.fingerprints[key] !== JSON.parse(fs.readFileSync('artifacts/round12/summary.json', 'utf8')).fingerprints[key])
        throw new Error('C2 dataset fingerprint changed');
  }
  if (summary.code_sha256 !== confirmation.code_sha256 || summary.split_seed !== 42 || confirmation.split_seed !== 20261104)
    throw new Error('Identical frozen C2 recipe on both validation regimes required');
  for (const [a, b] of [[arrays, baseline], [historical, oldBaseline]])
    for (const key of ['train_id', 'test_id', 'target', 'fold'])
      if (a[key].length !== b[key].length || a[key].some((v, i) => v !== b[key][i]))
        throw new Error('C2 comparison alignment changed: ' + key);
  const compare = (a, fresh, b, old, minimumGain) => {
    const auc = rocAuc(a.target, a[fresh]);
    const base = rocAuc(a.target, b[old]);
    const deltas = Array.from({length: 5}, (_, f) => {
      const ids = Array.from(a.fold.keys()).filter(i => a.fold[i] === f);
      return rocAuc(a.target, a[fresh], ids) - rocAuc(a.target, b[old], ids);
    });
    return {oof_auc: auc, baseline_oof_auc: base, delta: auc - base, fold_deltas: deltas,
      fold_wins: deltas.filter(d => d > 0).length,
      passed: auc - base >= minimumGain && deltas.filter(d => d > 0).length >= 4};
  };
  const internal = compare(arrays, 'r15_elastic_source_teachers_oof', baseline, 'r12_elastic_verified_oof', .00015);
  const historicalResult = compare(historical, 'r16_elastic_source_confirmation_oof', oldBaseline, 'r13_elastic_confirmation_oof', .00015);
  const publicAudit = JSON.parse(fs.readFileSync('data/public_gpt2/audit.json', 'utf8'));
  if (!publicAudit.eligible_for_fixed_blend) throw new Error('Audited public component required');
  const name = 'r15_source_gpt2_blend';
  for (const suffix of ['_oof', '_test']) {
    const logits = readNpy(fs.readFileSync(`data/public_gpt2/${suffix === '_oof' ? 'oof' : 'test'}.npy`));
    arrays[name + suffix] = Float32Array.from(arrays['r15_elastic_source_teachers' + suffix], (p, i) => .75 * p + .25 / (1 + Math.exp(-logits[i])));
  }
  const blended = compare(arrays, name + '_oof', baseline, 'r12_gpt2_blend_oof', .00010);
  const passed = internal.passed && historicalResult.passed && blended.passed;
  const review = {internal, historical: historicalResult, blended, gates_passed: passed,
    frozen_source_verified: true, original_only_teachers_verified: true,
    candidates_locked_before_public_scoring_at: new Date().toISOString(),
    caveat: 'Research-selected cumulative bundle; historical folds reuse the labeled rows and are not an untouched holdout.'};
  writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
  writeExperiments([...readExperiments().filter(r => r.run_id !== name), {run_id: name, status: 'complete',
    hypothesis: 'Predeclared C2 elastic-net / audited GPT2 fixed 75/25 probability blend',
    oof_auc: blended.oof_auc, split_seed: 42, config: JSON.stringify({weights: [.75, .25], attribution: publicAudit}),
    cv: 'matched-stratified-5fold-fixed-weights', prediction_keys: name + '_oof,' + name + '_test'}]);
  candidates = passed ? [{model: name, filename: 'submission_source_blend.csv', oof_auc: blended.oof_auc,
    description: `C2 909 features; 75% verified elastic-net +25% GPT2; strat5fold42 and historical confirmation; OOF ${blended.oof_auc}; GPT2 Masaya Kawamata/Chris Deotte, CC BY 4.0 v2`}] : [];
  for (const c of candidates) {
    fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' + Array.from(arrays[name + '_test'], (p, i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
    c.sha256 = crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');
  }
  review.promoted_candidates = candidates;
  summary.source_review = review; summary.ensemble_review = review; summary.candidates = candidates;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  if (candidates.length) validateSubmissions(arrays);
  console.log(JSON.stringify(review, null, 2));
}

function repairCleanlabResumeSource(original,candidate=null) {
  const hash=s=>crypto.createHash('sha256').update(s.replace(/\r\n?/g,'\n').split('\"\"\"Kaggle cumulative modeling:').slice(1).join('\"\"\"Kaggle cumulative modeling:')??'').digest('hex');
  const source=(candidate??fs.readFileSync('model.py','utf8')).replace(/\r\n?/g,'\n');
  if(hash(original)!=='c4995dfe2b6dc26b69778725451b2270e8c701cdefd77775fd81b77dc949d5d8'||
      hash(source)!=='773c68c7701b016ea3b64aacaceb4092ce62ca5909e3089f7eaf1a88d48e329d')throw new Error('Unreviewed Cleanlab pinned-memory repair source');
  return {source,base_source:original,base_sha256:hash(original),repaired_sha256:hash(source),
    probe_source_sha256:'cfd56a2c41e5a7aa9fb52ad6281a5d4654d4d73e24869fb413a33856e035cd36',
    reason:'Version4 retained pinned staging buffers and exhausted host memory during second outer pruned preprocessing. Release pinned pool at every memory cleanup; cast transferred designs on GPU to avoid double host copies; resume verified saved student predictions. Same policy, objective, features, float64 precision, validation and strict KKT.'};
}

function verifyCleanlabCheckpoint() {
  const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
  if(round!=='33'||smoke||r.executionVersion!==4||s.code_sha256!==r.pipeline_sha256||s.code_sha256!=='c4995dfe2b6dc26b69778725451b2270e8c701cdefd77775fd81b77dc949d5d8'||
      Object.keys(s.c1_progress??{}).length!==1||s.cleanlab_inner_progress?.['0']?.length!==3||s.cleanlab_inner_progress?.['1']?.length!==3||s.cleanlab_student_progress?.fold!==1||!/Killed/.test(fs.readFileSync(`${artifactDir}/model.log`,'utf8'))||
      r.cleanlab_probe_acceptance?.source_sha256!=='cfd56a2c41e5a7aa9fb52ad6281a5d4654d4d73e24869fb413a33856e035cd36')throw new Error('Cleanlab recovery requires exact failed v4 checkpoint');
  const a=readPredictionArchive(`${artifactDir}/predictions.npz`),p=readPredictionArchive('artifacts/round20/predictions.npz');
  for(const key of ['train_id','test_id','target','fold'])if(a[key].length!==p[key].length||a[key].some((v,i)=>v!==p[key][i]))throw new Error('Cleanlab recovery dataset alignment differs');
  for(const f of [0,1]) {
    const ids=a[`cleanlab_train_index_f${f}`],inner=a[`cleanlab_inner_fold_f${f}`],teacher=a[`cleanlab_teacher_p_f${f}`],count=3;
    if(ids?.length!==559968||new Set(ids).size!==559968||ids.some(i=>i<0n||i>=699960n||a.fold[Number(i)]===f)||inner?.length!==559968||inner.some(v=>v < -1||v>=count)||teacher?.length!==559968||teacher.some((v,i)=>inner[i]<0?!Number.isNaN(v):!Number.isFinite(v)||v<0||v>1))throw new Error('Cleanlab recovery incomplete or contaminated teachers');
    for(const [j,q] of s.cleanlab_inner_progress[f].entries())if(q.inner_fold!==j||q.fit_rows!==373312||q.query_rows!==186656||q.semantic_features!==909||q.extra_features!==150||q.joint_certificate.backend!=='cupy'||q.joint_certificate.max_kkt_residual>=1e-5||q.baseline_certificate.max_kkt_residual>=1e-5||inner.filter(v=>v===j).length!==186656)throw new Error('Cleanlab recovery teacher certificate differs');
  }
  for(const name of ['r33_smooth_control','r33_cleanlab_weighted','r33_cleanlab_pruned'])for(const kind of ['foldval','foldtest']){
    const v=a[`${name}_${kind}_f0`];if(v?.length!==(kind==='foldval'?139992:299984)||v.some(p=>!Number.isFinite(p)||p<0||p>1)||s.c1_progress['0'].models[name].max_kkt_residual>=1e-5)throw new Error('Saved completed Cleanlab fold differs');
  }
  for(const name of ['r33_smooth_control','r33_cleanlab_weighted'])for(const kind of ['foldval','foldtest']){
    const v=a[`${name}_${kind}_f1`],q=s.cleanlab_student_progress.models[name];
    if(v?.length!==(kind==='foldval'?139992:299984)||v.some(p=>!Number.isFinite(p)||p<0||p>1)||q?.max_kkt_residual>=1e-5||q?.rows!==559968)throw new Error('Saved partial Cleanlab students differ');
  }
  const sha=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  return {verified_at:new Date().toISOString(),version:4,checkpoint_sha256:sha(`${artifactDir}/predictions.npz`),summary_sha256:sha(`${artifactDir}/summary.json`),completed_inner_teachers:6,completed_outer_folds:1,completed_partial_students:2};
}

function repairNeuralResumeSource(frozen) {
  const original = frozen.replace(/\r\n?/g, '\n');
  if (original.includes("if ROUND == 14 and os.environ.get('FRAUD_RESUME_DIR'):")) return null;
  const guard = "            assert old[key] == summary[key], 'Resume mismatch: ' + key";
  const gpu = "    versions.update(cuml=cuml.__version__, cupy=cp.__version__, transformers=transformers.__version__)";
  if (original.split(guard).length !== 2 || original.split(gpu).length !== 2)
    throw new Error('Frozen source does not match the reviewed neural resume defect');
  const source = original.replace(guard,
    "            expected = os.environ.get('FRAUD_RESUME_PARENT_CODE_SHA256', summary[key]) if key == 'code_sha256' else summary[key]\n" +
    "            assert old[key] == expected, 'Resume mismatch: ' + key\n" +
    "        if os.environ.get('FRAUD_RESUME_PARENT_CODE_SHA256'):\n" +
    "            summary['resume_parent_code_sha256'] = os.environ['FRAUD_RESUME_PARENT_CODE_SHA256']")
    .replace(gpu, gpu + "\n    if ROUND == 14 and os.environ.get('FRAUD_RESUME_DIR'):\n" +
      "        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',\n" +
      "                        'pytabkit==1.8.0'], check=True, timeout=180)\n" +
      "        versions.update({p: importlib.metadata.version(p) for p in\n" +
      "                         ['pytabkit', 'pytorch-lightning', 'torchmetrics']})");
  const hash = s => crypto.createHash('sha256').update(s.split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  return {source, base_source: original, base_sha256: hash(original), repaired_sha256: hash(source),
    reason: 'Register pinned neural libraries before strict resume comparison; preserve predictive code and every data/fold/library guard.'};
}

function reviewE15() {
  if (round !== '14' || smoke) throw new Error('Use review-e15 --round=14 after full CV');
  auditPredictions();
  auditPublic();
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const baseline = readPredictionArchive('artifacts/round12/predictions.npz');
  const summaryPath = `${artifactDir}/summary.json`;
  const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  if (summary.status !== 'complete' || summary.feature_release !== 'C1' || summary.realmlp_config.n_ens !== 4 ||
      Object.keys(summary.c1_progress).length !== 5 || Object.values(summary.c1_progress).some(f => f.features !== 893 || f.epochs < 1 || f.epochs > 64))
    throw new Error('Complete cumulative-feature RealMLP CV required');
  for (const key of ['train_id', 'test_id', 'target', 'fold'])
    if (arrays[key].length !== baseline[key].length || arrays[key].some((v, i) => v !== baseline[key][i]))
      throw new Error('RealMLP/champion alignment differs: ' + key);
  const launch = JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`, 'utf8'));
  const sourceHash = crypto.createHash('sha256').update(launch.pipelineSource.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
  if (sourceHash !== summary.code_sha256) throw new Error('RealMLP runtime differs from frozen source');
  if (launch.resume_source_migration) {
    const migration = launch.resume_source_migration;
    const verified = repairNeuralResumeSource(migration.base_source);
    if (!verified || verified.base_sha256 !== migration.base_sha256 || verified.repaired_sha256 !== sourceHash ||
        verified.source !== launch.pipelineSource.replace(/\r\n?/g, '\n'))
      throw new Error('Resume source migration contains an unreviewed change');
  }
  const publicAudit = JSON.parse(fs.readFileSync('data/public_gpt2/audit.json', 'utf8'));
  if (!publicAudit.eligible_for_fixed_blend) throw new Error('Public GPT-2 artifact is not eligible');
  const foldRows = Array.from({length: 5}, (_, f) => Array.from(arrays.fold.keys()).filter(i => arrays.fold[i] === f));
  for (let f = 0; f < 5; f++) {
    const ids = arrays[`inner_index_f${f}`];
    const expected = Math.ceil((arrays.target.length - foldRows[f].length) * .15);
    if (!ids || ids.length !== expected || new Set(ids).size !== ids.length ||
        ids.some(i => i < 0n || i >= BigInt(arrays.target.length) || arrays.fold[Number(i)] === f))
      throw new Error('Invalid stopping-row coverage or overlap with the scored outer fold');
    const positives = Array.from(ids, i => arrays.target[Number(i)]).reduce((a, b) => a + b, 0);
    if (positives === 0 || positives === ids.length) throw new Error('Stopping split is missing a target class');
  }
  const baseAuc = rocAuc(arrays.target, baseline.r12_gpt2_blend_oof);
  const hypotheses = [
    {model: 'r14_neural_gpt2_blend', weights: {elastic: .65, realmlp: .10, gpt2: .25}, minimum_gain: .00010},
    {model: 'r14_realmlp_gpt2_blend', weights: {elastic: 0, realmlp: .75, gpt2: .25}, minimum_gain: .00020},
  ];
  const added = [];
  for (const h of hypotheses) {
    for (const suffix of ['_oof', '_test']) {
      const publicLogits = readNpy(fs.readFileSync(`data/public_gpt2/${suffix === '_oof' ? 'oof' : 'test'}.npy`));
      arrays[h.model + suffix] = Float32Array.from(arrays['r14_realmlp' + suffix], (p, i) =>
        h.weights.elastic * baseline['r12_elastic_verified' + suffix][i] + h.weights.realmlp * p +
        h.weights.gpt2 / (1 + Math.exp(-publicLogits[i])));
    }
    const auc = rocAuc(arrays.target, arrays[h.model + '_oof']);
    const foldAuc = foldRows.map(ids => rocAuc(arrays.target, arrays[h.model + '_oof'], ids));
    const deltas = foldAuc.map((v, f) => v - rocAuc(arrays.target, baseline.r12_gpt2_blend_oof, foldRows[f]));
    h.oof_auc = auc; h.delta_vs_champion = auc - baseAuc; h.fold_deltas = deltas;
    h.fold_wins = deltas.filter(d => d > 0).length;
    h.promotable = h.delta_vs_champion >= h.minimum_gain && h.fold_wins >= 4;
    added.push({run_id: h.model, status: 'complete', hypothesis: 'Predeclared E15 probability blend; no weight search',
      config: JSON.stringify({weights: h.weights, attribution: publicAudit}), split_seed: 42,
      cv: 'matched-stratified-5fold-fixed-weights', oof_auc: auc, fold_auc: JSON.stringify(foldAuc),
      prediction_keys: h.model + '_oof,' + h.model + '_test'});
  }
  writePredictionArchive(`${artifactDir}/predictions.npz`, arrays);
  writeExperiments([...readExperiments().filter(r => !added.some(a => a.run_id === r.run_id)), ...added]);
  const selected = hypotheses.filter(h => h.promotable).sort((a, b) => b.oof_auc - a.oof_auc).slice(0, 1);
  candidates = selected.map(h => ({model: h.model, filename: 'submission_neural_blend.csv', oof_auc: h.oof_auc,
    weights: h.weights, description: `E15 C1 RealMLP; EL/NN/GPT2 weights ${h.weights.elastic}/${h.weights.realmlp}/${h.weights.gpt2}; 5fold seed42 OOF ${h.oof_auc}; GPT2 Masaya Kawamata, Chris Deotte method, CC BY 4.0 v2`}));
  for (const c of candidates) {
    fs.writeFileSync(`${artifactDir}/${c.filename}`, 'id,is_fraud\n' +
      Array.from(arrays[c.model + '_test'], (p, i) => `${arrays.test_id[i]},${p.toFixed(10)}`).join('\n') + '\n');
    c.sha256 = crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex');
  }
  fs.writeFileSync(`${artifactDir}/candidates.json`, JSON.stringify(candidates, null, 2));
  summary.e15_review = {baseline_oof_auc: baseAuc, standalone_oof_auc: rocAuc(arrays.target, arrays.r14_realmlp_oof),
    hypotheses, frozen_source_verified: true, stopped_outer_folds_isolated: true,
    candidates_locked_before_public_scoring_at: new Date().toISOString(), promoted_candidates: candidates,
    caveat: 'Research-selected model family; no untouched holdout or learned global-OOF stack claim.'};
  summary.ensemble_review = summary.e15_review; summary.candidates = candidates;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
  if (candidates.length) validateSubmissions(arrays);
  console.log(JSON.stringify(summary.e15_review, null, 2));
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
function rankFraction(sorted,value) {
  let lo=0,hi=sorted.length;
  while(lo<hi){const m=(lo+hi)>>>1;if(sorted[m]<value)lo=m+1;else hi=m;}
  const lower=lo;hi=sorted.length;
  while(lo<hi){const m=(lo+hi)>>>1;if(sorted[m]<=value)lo=m+1;else hi=m;}
  return (lower+lo)/(2*sorted.length);
}

function pairedAucPlacement(base, candidate, pos, neg) {
  const pb=Float64Array.from(pos,i=>base[i]).sort(),pc=Float64Array.from(pos,i=>candidate[i]).sort();
  const nb=Float64Array.from(neg,i=>base[i]).sort(),nc=Float64Array.from(neg,i=>candidate[i]).sort();
  const dp=Float64Array.from(pos,i=>rankFraction(nc,candidate[i])-rankFraction(nb,base[i]));
  const dn=Float64Array.from(neg,i=>rankFraction(pb,base[i])-rankFraction(pc,candidate[i]));
  const mean=v=>v.reduce((x,y)=>x+y,0)/v.length;
  const variance=v=>{const m=mean(v);return v.reduce((sum,x)=>sum+(x-m)**2,0)/(v.length-1);};
  const delta=mean(dp),se=Math.sqrt(variance(dp)/pos.length+variance(dn)/neg.length);
  if(Math.abs(mean(dn)-delta)>1e-10)throw new Error('Independent pairwise AUC placements differ');
  return {dp,delta,se,interval:[delta-1.96*se,delta+1.96*se]};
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
  if (['11', '12', '13', '14', '15', '16', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '48', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round)) {
    const control = readPredictionArchive(splitSeed === '42' ? 'artifacts/round10/predictions.npz' : 'artifacts/round2/predictions.npz');
    if (fold.some((v, i) => v !== control.fold[i])) throw new Error('C1/control folds differ');
    for (const name of (round === '35' ? ['r35_negative_pruned','r35_negative_weighted'] : round === '33' ? ['r33_smooth_control','r33_cleanlab_weighted','r33_cleanlab_pruned'] : round === '31' ? ['r31_elastic_control','r31_smooth_l2x1','r31_smooth_l2x10'] : round === '27' ? ['r27_neural_d10','r27_neural_d30'] : round === '28' ? ['r28_distillm'] : round === '12' ? ['r12_elastic_verified'] : round === '13' ? ['r13_elastic_confirmation'] : round === '14' ? ['r14_realmlp'] : round === '15' ? ['r15_elastic_source_teachers'] : round === '16' ? ['r16_elastic_source_confirmation'] : round === '20' ? ['r20_teacher_elastic', 'r20_residual_control', 'r20_distilled'] : round === '23' ? ['r23_tabicl'] : ['r11_e11_glm_boost', 'r11_e12_elastic', 'r11_e13_xgb_margin'])) {
      const averaged = new Float64Array(test_id.length);
      for (let f = 0; f < 5; f++) {
        const vp = arrays[`${name}_foldval_f${f}`], tp = arrays[`${name}_foldtest_f${f}`];
        const ids = Array.from(fold.keys()).filter(i => fold[i] === f);
        if (!vp || !tp || vp.length !== ids.length || tp.length !== test_id.length ||
            [vp, tp].some(a => a.some(v => !Number.isFinite(v) || v < 0 || v > 1)) ||
            ids.some((i, j) => vp[j] !== arrays[name + '_oof'][i])) throw new Error('C1 fold coverage/reconstruction failed');
        // NumPy mean(axis=0) used float32 accumulation and division in this batch.
        for (let i = 0; i < tp.length; i++) averaged[i] = Math.fround(averaged[i] + tp[i]);
      }
      if (averaged.some((p, i) => Math.fround(p / 5) !== arrays[name + '_test'][i])) throw new Error('C1 test fold mean failed');
    }
  }
  if(round==='33')auditCleanlabArtifacts(arrays);
  if(round==='35')auditNegativeCleanlab();
  if(round==='31') {
    const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
    const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
    const probe=JSON.parse(fs.readFileSync('artifacts/round31/preflight/remote.json'));
    if(s.status!=='complete'||s.feature_release!=='C2'||s.code_sha256!==hash||r.pipeline_sha256!==hash||
        r.smooth_probe_acceptance?.source_sha256!==hash||probe.pipeline_sha256!==hash||
        Object.keys(s.c1_progress).length!==5||s.source.feature_matches_train!==0||s.source.feature_matches_test!==0||
        JSON.stringify(s.smooth_config.l2_multipliers)!=='[1,10]')throw new Error('Smooth frozen source/probe/full-fold contract incomplete');
    const parent=JSON.parse(fs.readFileSync('artifacts/round20/summary.json'));
    if(JSON.stringify(s.fingerprints)!==JSON.stringify(parent.fingerprints))throw new Error('Smooth data identity differs');
    for(let f=0;f<5;f++) {
      const p=s.c1_progress[f],m=p.interaction_metadata,b=p.baseline_certificate;
      if(p.features!==909||p.fit_rows!==559968||p.device!=='cuda:0'||m.fit_rows!==559968||
          m.output_columns!==p.interaction_features||!(m.output_columns>0&&m.output_columns<=256)||
          b.rows!==559968||!b.elastic||!(b.max_kkt_residual<1e-5))throw new Error('Smooth actual-fit encoder/anchor evidence differs');
      for(const [key,factor] of [['r31_smooth_l2x1',1],['r31_smooth_l2x10',10]]) {
        const q=p.models[key];
        if(q.rows!==559968||q.backend!=='cupy'||q.old_columns!==b.columns||q.new_columns!==m.output_columns||
            q.old_C!==.02||q.old_l1_ratio!==.5||q.new_l2_multiplier!==factor||!(q.max_kkt_residual<1e-5)||
            !(q.final_objective<=q.initial_objective+1e-12)||Math.abs(q.old_l1-25/559968)>1e-12||
            Math.abs(q.old_l2-25/559968)>1e-12||Math.abs(q.new_l2-factor*25/559968)>1e-12||
            !/^[a-f0-9]{64}$/.test(q.coefficient_sha256))throw new Error('Smooth joint objective or numerical certificate differs');
      }
    }
    for(const suffix of ['_oof','_test']) {
      const cols=['r31_elastic_control','r31_smooth_l2x1','r31_smooth_l2x10'].map(k=>arrays[k+suffix]),v=arrays['r31_fixed_blend'+suffix];
      if(!v||v.some((x,i)=>x!==Math.fround(Math.fround(Math.fround(cols[0][i]+cols[1][i])+cols[2][i])/3)))throw new Error('Smooth fixed mean does not reconstruct');
    }
    s.smooth_model_audit={verified_at:new Date().toISOString(),source_sha256:hash,all_909_features_retained:true,
      full_folds_and_test_means_verified:true,joint_objectives_verified:true};
    fs.writeFileSync(`${artifactDir}/summary.json`,JSON.stringify(s,null,2));console.log(JSON.stringify(s.smooth_model_audit));
  }
  if(['27','28'].includes(round)) {
    const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`));
    const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
    const proof=round==='27'?r.neural_probe_acceptance:r.lm_probe_acceptance;
    if(s.status!=='complete'||hash!==s.code_sha256||hash!==r.pipeline_sha256||hash!==proof?.source_sha256||Object.keys(s.c1_progress).length!==5)throw new Error('New neural/LM frozen source or full-fold evidence incomplete');
    for(let f=0;f<5;f++) {
      const p=s.c1_progress[f];if(p.fit_rows!==559968||p.device!=='cuda:0')throw new Error('New model fitting partition or CUDA guard differs');
      if(round==='27') {
        const ids=arrays[`inner_index_f${f}`];
        if(p.features!==909||!ids||ids.length!==Math.ceil(.15*559968)||p.inner_fit_rows!==559968-ids.length||new Set(ids).size!==ids.length||ids.some(i=>i<0n||i>=699960n||fold[Number(i)]===f))throw new Error('Neural inner split or full feature bank differs');
        for(const [stage,rows] of [['probe',p.inner_fit_rows],['refit',559968]])if(p.teacher_certificates[stage].rows!==rows||!p.teacher_certificates[stage].elastic||!(p.teacher_certificates[stage].max_kkt_residual<1e-5))throw new Error('Neural actual-fit teacher certificate failed');
        for(const key of ['d10','d30'])if(p.rounds[key]<1||p.rounds[key]>64||p.models[key].refit.epochs_run!==p.rounds[key]||!p.models[key].refit.zero_initialized_head)throw new Error('Neural fixed-duration refit differs');
      } else if(p.field_count!==24||p.score_orders!==2||p.epochs!==2||!p.original_only_pretraining)throw new Error('LM field/order/training boundaries differ');
    }
    if(round==='28') {
      if(s.lm_config.model_file_sha256!=='e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b'||s.source.feature_matches_train!==0||s.source.feature_matches_test!==0)throw new Error('LM checkpoint/source overlap proof changed');
      if(s.original_pretraining?.fit_rows!==20000||s.original_pretraining.epochs!==20||s.original_pretraining.rows!==400000||!s.replica_state_sha256)throw new Error('LM independent-original pretraining incomplete');
      for(let j=0;j<24;j++) {
        const stem='lm_field_'+String(j).padStart(2,'0'),mean=new Float32Array(test_id.length);
        if(!arrays[stem+'_oof']||arrays[stem+'_oof'].length!==target.length||arrays[stem+'_oof'].some(v=>!Number.isFinite(v)))throw new Error('Incomplete column OOF evidence');
        for(let f=0;f<5;f++) {
          const vp=arrays[`${stem}_foldval_f${f}`],tp=arrays[`${stem}_foldtest_f${f}`],ids=Array.from(fold.keys()).filter(i=>fold[i]===f);
          if(!vp||!tp||vp.length!==ids.length||tp.length!==test_id.length||ids.some((i,k)=>vp[k]!==arrays[stem+'_oof'][i])||tp.some(v=>!Number.isFinite(v)))throw new Error('Column fold alignment differs');
          for(let i=0;i<tp.length;i++)mean[i]=Math.fround(mean[i]+tp[i]);
        }
        if(!arrays[stem+'_test']||mean.some((v,i)=>Math.fround(v/5)!==arrays[stem+'_test'][i]))throw new Error('Column test mean differs');
      }
      for(let f=0;f<5;f++)for(const kind of ['foldval','foldtest']) {
        const pred=arrays[`r28_distillm_${kind}_f${f}`],prior=s.c1_progress[f].prior;
        for(let i=0;i<pred.length;i++) {
          let z=Math.log(prior/(1-prior));for(let j=0;j<24;j++)z+=arrays[`lm_field_${String(j).padStart(2,'0')}_${kind}_f${f}`][i];
          if(Math.abs(1/(1+Math.exp(-z))-pred[i])>1e-7)throw new Error('LM column sum does not reproduce scalar probabilities');
        }
      }
    }
    console.log(JSON.stringify({new_model_full_folds_and_source_verified:true,round:Number(round),research_meta_cv_not_yet_run:true}));
  }
  if(round==='23') {
    const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')),r=JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`,'utf8'));
    const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex');
    if(s.status!=='complete'||s.feature_release!=='C2'||Object.keys(s.c1_progress).length!==5||s.code_sha256!==hash||r.pipeline_sha256!==hash||
      r.tabicl_probe_acceptance?.source_sha256!==hash||s.versions.tabicl!=='2.2.0'||s.tabicl_config.context_rows!==20000||
      s.tabicl_config.checkpoint_sha256!=='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0')throw new Error('Foundation frozen/probe/model evidence incomplete');
    for(let f=0;f<5;f++){
      const p=s.c1_progress[String(f)],ids=arrays[`tabicl_context_index_f${f}`];
      if(p.features!==909||p.model_features!==92||p.context_rows!==20000||p.fit_rows!==559968||!p.device.startsWith('cuda')||
        p.teacher_certificate.rows!==559968||!(p.teacher_certificate.max_kkt_residual<1e-5)||!p.teacher_certificate.elastic||
        !ids||ids.length!==20000||new Set(ids).size!==20000||ids.some(i=>i<0n||i>=699960n||fold[Number(i)]===f))throw new Error('Foundation context or actual-fit partition/numerical guard failed');
      const positives=Array.from(ids,i=>target[Number(i)]).reduce((a,b)=>a+b,0);
      if(positives<330||positives>338)throw new Error('Foundation context stratification differs');
    }
    console.log(JSON.stringify({foundation_full_folds_verified:true,all_909_features_retained:true,context_rows_per_fold:20000,outer_labels_excluded:true}));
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
  if(candidates.length) validateSubmissions(arrays);
}
function unpack(result) {
  if (result.isError) throw new Error(JSON.stringify(result));
  const text = result.content?.filter(c => c.type === 'text').map(c => c.text).join('\n');
  let parsed;
  try { parsed = JSON.parse(text); } catch { return text ?? result; }
  if (parsed?.isError || Number(parsed?.code) >= 400) throw new Error(JSON.stringify(parsed));
  return parsed;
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
} else if (command === 'review-e15') {
  reviewE15();
} else if (command === 'review-source') {
  reviewSource();
} else if (command === 'prepare-refit') {
  prepareRefit();
} else if (command === 'audit-domain') {
  auditDomain();
} else if (command === 'search-blends') {
  searchBlends();
} else if (command === 'review-distill') {
  reviewDistill();
} else if (command === 'search-student-blends') {
  searchStudentBlends();
} else if (command === 'audit-student-blends') {
  auditStudentBlends();
} else if (command === 'audit-saved-ensembles') {
  auditSavedEnsembles();
} else if (command === 'prepare-stack-submissions') {
  prepareStackSubmissions();
} else if (command === 'audit-public-ensembles') {
  auditPublicEnsembles();
} else if (command === 'prepare-public-submissions') {
  preparePublicSubmissions();
} else if (command === 'audit-ranking') {
  auditRanking();
} else if (command === 'audit-foundation-ensembles') {
  auditFoundationEnsembles();
} else if (command === 'reconcile-foundation-sources' || command === 'reconcile-ensemble-sources') {
  await reconcileFoundationSources();
} else if (command === 'audit-neural-ensembles') {
  auditNeuralEnsembles();
} else if (command === 'audit-column-ensembles') {
  auditColumnEvidenceEnsembles();
} else if (command === 'prepare-expansion-submissions') {
  auditExpansion(true);
} else if (command === 'audit-expansion') {
  auditExpansion();
} else if (command === 'audit-support') {
  auditSupport();
} else if (command === 'audit-tail' || command === 'audit-tail-probe') {
  auditTailArtifacts();
} else if (command === 'audit-tail-ensembles') {
  auditTailArtifacts(true);
} else if (command === 'prepare-tail-submissions') {
  auditTailArtifacts(true,true);
} else if (command === 'prepare-count-inputs') {
  prepareCountInputs();
} else if (command === 'audit-tan' || command === 'audit-tan-probe') {
  auditTan();
} else if (command === 'audit-multisource') {
  auditMultisource();
} else if (command === 'prepare-multisource-submissions') {
  auditMultisource(true);
} else if (command === 'audit-support-comparison') {
  auditSupportComparison();
} else if (command === 'prepare-support-submissions') {
  auditSupportComparison(true);
} else if (command === 'prepare-new-submissions') {
  prepareNewSubmissions();
} else if (command === 'audit-cleanlab-probe') {
  auditCleanlabArtifacts();
} else if (command === 'audit-smooth-probe') {
  auditSmoothProbe();
} else if (command === 'diagnose-ensemble') {
  await diagnoseEnsemble();
} else if (command === 'prepare-foundation-submissions') {
  prepareFoundationSubmissions();
} else if (command === 'review-logit') {
  if (round !== '12') throw new Error('Use the verified seed-42 source: review-logit --round=12');
  auditPredictions();
  auditPublic();
  const arrays = readPredictionArchive(`${artifactDir}/predictions.npz`);
  const publicLogits = readNpy(fs.readFileSync('data/public_gpt2/oof.npy'));
  const oof = Float32Array.from(arrays.r12_elastic_verified_oof, (p, i) => {
    const clipped = Math.min(1 - 1e-6, Math.max(1e-6, p));
    return 1 / (1 + Math.exp(-(.75 * Math.log(clipped / (1 - clipped)) + .25 * publicLogits[i])));
  });
  const baseline = rocAuc(arrays.target, arrays.r12_gpt2_blend_oof);
  const auc = rocAuc(arrays.target, oof);
  const deltas = Array.from({length: 5}, (_, f) => {
    const ids = Array.from(arrays.fold.keys()).filter(i => arrays.fold[i] === f);
    return rocAuc(arrays.target, oof, ids) - rocAuc(arrays.target, arrays.r12_gpt2_blend_oof, ids);
  });
  console.log(JSON.stringify({experiment: 'E18', model: 'fixed_75_25_logit_blend', oof_auc: auc,
    baseline_oof_auc: baseline, delta: auc - baseline, fold_deltas: deltas,
    promotable: auc - baseline >= .00010 && deltas.filter(d => d > 0).length >= 4}, null, 2));
} else if (command === 'prepare-final') {
  prepareFinal();
} else if (command === 'search-cleanlab-members') {
  searchCleanlabMembers();
} else if (command === 'audit-cleanlab-members') {
  auditCleanlabMembers();
} else if (command === 'search-cleanlab-logit') {
  searchCleanlabMembers('logit');
} else if (command === 'audit-cleanlab-logit') {
  auditCleanlabMembers(false,'logit');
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
  if (!['12', '13', '14', '15', '16', '17', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round) && !(round === '11' && smoke)) throw new Error('Launch only the current verified experiment rounds');
  if (frequencyRecipe) {
    const audit=JSON.parse(fs.readFileSync('artifacts/e60_frequency_audit.json','utf8'));
    const canonical=JSON.parse(fs.readFileSync('artifacts/round52/summary.json','utf8'));
    const passed=audit.tables.filter(t=>t.folds.length===5 &&
      t.folds.every(f=>f.coverage>=.8) && t.folds.filter(f=>f.shifted_share>=.1).length>=4);
    if(audit.status!=='complete'||!audit.passes||passed.length<2||audit.tables.length!==6||
       audit.fold_sha256!==canonical.fold_sha256||
       JSON.stringify(audit.fingerprints)!==JSON.stringify(canonical.fingerprints))
      throw new Error('E60 data and coverage gate required for E61');
  }
  if (round === '17') requireComparableSourceRecipe();
  const tabiclFrozenSource=round==='23'&&!smoke&&!resume?JSON.parse(fs.readFileSync('artifacts/round23/preflight/remote.json','utf8')).pipelineSource:null;
  const tabiclProbe=round==='23'&&!smoke?requireTabiclProbe(tabiclFrozenSource??remote?.pipelineSource):null;
  let metaBaseline=null,metaEnvironment='',multisourceRetry=null;
  if(round==='30') {
    const ns=JSON.parse(fs.readFileSync('artifacts/round29/summary.json')),decision=ns.new_submission_review;
    if(ns.status!=='complete'||!decision?.authorization)throw new Error('Reviewed neural incremental result required before LM comparison');
    const base=JSON.parse(fs.readFileSync('artifacts/round22/summary.json')).submission_acceptance;
    metaBaseline={round:22,model:'r22_rank_expanded_mild',oof_auc:.951774631202291,public_auc:base.new_best_public_auc,
      ref:base.new_best_ref,sha256:'701208999deff41b8464463726d44706ce37c5c9bddb145051e896c58f35026c'};
    if(decision.candidates.length) {
      const ledger=JSON.parse(fs.readFileSync('artifacts/round29/submissions.json'));
      for(const c of decision.candidates) {
        const entry=ledger.find(e=>e.model===c.model),score=Number(entry?.scoring?.public_score);
        if(entry?.scoring?.status!=='COMPLETE'||!entry.result?.ref||!Number.isFinite(score)||entry.sha256!==c.sha256||
          crypto.createHash('sha256').update(fs.readFileSync(`artifacts/round29/${c.filename}`)).digest('hex')!==c.sha256)throw new Error('Every locked neural candidate must be actually scored before fixing the LM baseline');
        if(score>metaBaseline.public_auc)metaBaseline={round:29,model:c.model,oof_auc:c.oof_auc,public_auc:score,ref:entry.result.ref,sha256:c.sha256};
      }
    }
    for(const n of [27,28]) {
      if(!fs.existsSync(`artifacts/round${n}/summary.json`)||JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`)).status!=='complete')throw new Error('Complete neural and column LM archives required before LM comparison');
      const check=spawnSync(process.execPath,['kaggle.mjs','audit',`--round=${n}`],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
      if(check.status!==0)throw new Error('New base source audit failed: '+String(check.stderr||check.stdout).slice(-1500));
    }
    metaEnvironment=Object.entries({FRAUD_META_BASELINE_ROUND:metaBaseline.round,FRAUD_META_BASELINE_MODEL:metaBaseline.model,
      FRAUD_META_BASELINE_AUC:metaBaseline.oof_auc,FRAUD_META_BASELINE_PUBLIC_AUC:metaBaseline.public_auc})
      .map(([k,v])=>`os.environ[${JSON.stringify(k)}] = ${JSON.stringify(String(v))}`).join('\n')+'\n';
  }
  if(round==='37') {
    if(fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Expanded bank already recorded; inspect existing job');
    const spec=JSON.parse(fs.readFileSync('artifacts/round37/input_sources.json'));
    metaEnvironment+=`os.environ['FRAUD_EXPANSION_SOURCES'] = ${JSON.stringify(JSON.stringify(spec))}\n`;
  }
  if(['42','47','50','51','59'].includes(round)) {
    if(fs.existsSync(`${artifactDir}/remote.json`)) {
      const state=await call('get_notebook_session_status',notebook);
      const log=fs.existsSync(`${artifactDir}/model.log`)?fs.readFileSync(`${artifactDir}/model.log`,'utf8'):'';
      const serialization=round==='51'&&state.status==='ERROR'&&log.includes('Object of type bool is not JSON serializable')&&log.includes('ENSEMBLE_COMPLETE r51_tail_count_20')&&fs.existsSync(`${artifactDir}/failed_serialization.json`);
      if(!serialization&&(['47','50','51','59'].includes(round)||state.status!=='ERROR'||!['Pinned GPT2 file missing or ambiguous: fold_ids','Pinned multisource file unavailable: fold_ids.npy','CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH'].some(message=>log.includes(message))))throw new Error('Inspect existing multisource run; no verified duplicate-file setup failure');
      multisourceRetry=serialization?{version:remote.executionVersion??remote.versionNumber,status:'failed_after_predictions_before_summary',serialization:true,reason:'Serialize numpy.bool_ as Python bool; same frozen model source, inputs, folds, objective and policy',code_sha256:remote.pipeline_sha256,completed_folds:5}:{version:remote.executionVersion??remote.versionNumber,status:'failed_before_model_fitting',reason:log.includes('CONVERGENCE: RELATIVE REDUCTION')?'Nonnegative optimizer stopped on function tolerance before strict KKT. Add constrained Newton/NNLS polish without changing objective, features or tolerance.':'Two byte-identical canonical fold files rejected by a path-count guard; allow identical hash-verified copies.',code_sha256:remote.pipeline_sha256,completed_folds:0};
      if(serialization)metaEnvironment+=`import json as _json, numpy as _np, functools as _functools\ndef _serialize_numpy_bool(value):\n    if isinstance(value, _np.bool_): return bool(value)\n    raise TypeError(type(value).__name__ + ' is not JSON serializable')\n_json.dumps = _functools.partial(_json.dumps, default=_serialize_numpy_bool)\n`;
    }
    if(round==='51')prepareCountInputs();
    const spec=JSON.parse(fs.readFileSync(`${artifactDir}/input_sources.json`)),proof=JSON.parse(fs.readFileSync(`${artifactDir}/input_audit.json`));
    if(round==='59'&&proof.status==='complete_no_eligible_members')
      throw new Error('E63 source audit closed: neither published pair qualifies for five-fold evaluation');
    if(spec.phase!=='input_audit_complete_before_stack_scores'||!proof.all_file_hashes_verified||spec.retained_models.length>(round==='51'?13:12)||JSON.stringify(spec.retained_models)!==JSON.stringify(proof.retained))throw new Error('Frozen multisource input audit required');
    if(crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/external_inputs.npz`)).digest('hex')!==proof.archive_sha256)throw new Error('Consolidated inputs changed');
    if(round==='47'&&(!proof.stopping_and_inference_review_complete||spec.retained_models.length!==10||spec.retained_models.slice(-2).join(',')!=='gpt2_seed2026,tabpfn100k'))throw new Error('E53 frozen two-family boundary audit required');
    if(round==='50'&&(!proof.tan_parent_audited||spec.retained_models.length!==11||spec.retained_models.at(-1)!=='categorical_tan'))throw new Error('E55 frozen full-source/incremental input audit required');
    if(round==='51'&&(!proof.count_parent_audited||spec.retained_models.length!==13||spec.retained_models.slice(-2).join(',')!=='count_control,count_tail'))throw new Error('E54 frozen full-source/incremental input audit required');
    if(round==='59'){
      const parent=JSON.parse(fs.readFileSync('artifacts/round42/summary.json'));
      const rootSpec=JSON.parse(fs.readFileSync('artifacts/round42/input_sources.json'));
      if(parent.status!=='complete'||parent.names.length!==30||!parent.multisource_audit||
         !proof.fold_assembly_verified||!proof.near_copy_passed||
         JSON.stringify(spec.retained_models.slice(0,8))!==JSON.stringify(rootSpec.retained_models))
        throw new Error('E63 parent or source audit differs');
    } else {
      const check=spawnSync(process.execPath,['kaggle.mjs',['47','50','51','59'].includes(round)?'audit-multisource':'audit-expansion',`--round=${round==='51'?50:round==='50'?47:round==='47'?42:37}`],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:2*1024*1024});
      if(check.status!==0)throw new Error('Accepted parent audit failed: '+String(check.stderr||check.stdout).slice(-1000));
    }
    metaEnvironment+=`os.environ['FRAUD_MULTISOURCE_INPUTS'] = ${JSON.stringify(JSON.stringify(spec))}\n`;
  }
  if(round==='39') {
    if(fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Support comparison already recorded; inspect the existing run');
    for(const [n,cmd] of [[38,'audit-support'],[37,'audit-expansion']]) {
      const check=spawnSync(process.execPath,['kaggle.mjs',cmd,`--round=${n}`],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:2*1024*1024});
      if(check.status!==0)throw new Error('Support comparison parent audit failed: '+String(check.stderr||check.stdout).slice(-1600));
    }
    const codes=Object.fromEntries([10,11,12,14,20,21,22,37,38].map(n=>[String(n),JSON.parse(fs.readFileSync(`artifacts/round${n}/summary.json`)).code_sha256]));
    metaEnvironment+=`os.environ['FRAUD_SUPPORT_PARENT_CODES'] = ${JSON.stringify(JSON.stringify(codes))}\n`;
  }
  let tailFrozenSource=null,tailProof=null;
  let tanFrozenSource=null,tanProof=null;
  if(round==='49'&&!smoke) {
    if(fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Inspect existing E55 run instead of relaunching');
    const p=JSON.parse(fs.readFileSync('artifacts/round49/preflight/summary.json')),r=JSON.parse(fs.readFileSync('artifacts/round49/preflight/remote.json'));
    const proof=spawnSync(process.execPath,['kaggle.mjs','audit-tan-probe','--round=49','--smoke'],{encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024});
    if(proof.status!==0||!p.resource_probe?.gate_passed||p.config.nodes!==30||p.config.smoothing!==50||p.config.numeric_bins!==16)throw new Error('E55 independent resource/source/count-table probe gate failed');
    tanFrozenSource=r.pipelineSource;tanProof={code_sha256:r.pipeline_sha256,resource_probe:p.resource_probe};
  }
  if(['44','48'].includes(round)&&!smoke) {
    if(resume||fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Inspect existing token-tail run before relaunch');
    const p=JSON.parse(fs.readFileSync(`artifacts/round${round}/preflight/summary.json`)),r=JSON.parse(fs.readFileSync(`artifacts/round${round}/preflight/remote.json`));
    const frozen=r.pipelineSource.replace(/\r\n?/g,'\n'),marker='"""Kaggle cumulative modeling:',hash=crypto.createHash('sha256').update(frozen.slice(frozen.indexOf(marker)+marker.length)).digest('hex');
    const q=p.resource_probe,m=p.c1_progress?.['0'];
    if(p.status!=='smoke_complete'||p.split_seed!==42||p.code_sha256!==hash||r.pipeline_sha256!==hash||p.token_tail_config.new_columns!==6||!q.gate_passed||q.fit_rows!==90000||m.models.control.new_columns!==398||m.models.tail.new_columns!==404||m.models.tail.max_kkt_residual>=1e-5||m.models.control.max_kkt_residual>=1e-5||m.baseline_certificate.max_kkt_residual>=1e-5)throw new Error('Token-tail source/interface/numerical probe gate failed');
    const seconds=300+1.5*5*(m.fit_seconds*559968/90000+m.query_seconds*439976/10000),host=q.baseline_rss+1.3*Math.max(0,q.peak_rss-q.baseline_rss)*559968/90000,core=1.3*8*559968*(m.models.tail.old_columns+m.models.tail.new_columns+5);
    if(Math.abs(seconds-q.full_seconds_projection)>1e-5||seconds>10800||Math.abs(host-q.host_projection)>1||host>.8*q.host_limit||Math.abs(core-q.gpu_core_projection)>1||core>.8*q.gpu_total_bytes)throw new Error('Token-tail independently recomputed resource gate failed');
    const accepted=JSON.parse(fs.readFileSync('artifacts/round42/summary.json')).submission_acceptance?.accepted_champion;
    const ledger=JSON.parse(fs.readFileSync('artifacts/round42/submissions.json'));
    if(!accepted||accepted.round!==42||accepted.model!=='r42_rank_mild'||!ledger.some(e=>e.result?.ref===accepted.ref&&e.scoring?.status==='COMPLETE'&&Number(e.scoring.public_score)===accepted.public_auc)||crypto.createHash('sha256').update(fs.readFileSync('artifacts/round42/'+accepted.filename)).digest('hex')!==accepted.sha256)throw new Error('Verified scored42 baseline required before tail full CV');
    const reviewPolicy=round==='44'?JSON.parse(fs.readFileSync('artifacts/round44/preflight/review_policy.json')):p.count_matching_config;
    if(round==='44'&&(reviewPolicy.baseline_sha256!==accepted.sha256||JSON.stringify(reviewPolicy.weights)!==JSON.stringify([.05,.10,.20])))throw new Error('Frozen tail comparison policy differs');
    if(round==='48') {
      const proof=spawnSync(process.execPath,['kaggle.mjs','audit-tail-probe','--round=48','--smoke'],{encoding:'utf8',windowsHide:true,timeout:240000,maxBuffer:2*1024*1024});
      if(proof.status!==0||!p.count_matching_config?.scale_both_successes_and_counts)throw new Error('E54 independent compact-state/count-scaling probe audit failed');
    }
    tailFrozenSource=r.pipelineSource;tailProof={code_sha256:hash,resource_probe:q,baseline_acceptance:accepted,review_policy:reviewPolicy};
  }
  let supportFrozenSource=null,supportProof=null;
  if(round==='38'&&!smoke) {
    if(resume||fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Inspect existing support run instead of relaunching');
    const probe=JSON.parse(fs.readFileSync('artifacts/round38/preflight/summary.json')),r=JSON.parse(fs.readFileSync('artifacts/round38/preflight/remote.json'));
    const m=probe.c1_progress?.['0'],p=probe.resource_probe,c=probe.response_support_config;
    const hash=crypto.createHash('sha256').update(r.pipelineSource.replace(/\r\n?/g,'\n').split('\"\"\"Kaggle cumulative modeling:').slice(1).join('\"\"\"Kaggle cumulative modeling:')).digest('hex');
    if(probe.status!=='smoke_complete'||probe.code_sha256!==hash||r.pipeline_sha256!==hash||probe.split_seed!==42||probe.folds!==0||
        !p?.gate_passed||!p.cuda_verified||!p.all_query_paths_finite||p.fit_rows!==90000||p.query_rows!==10000||c.keys!==124||c.support_columns!==248||c.semantic_features!==909||c.smooth_columns!==150||
        m.fit_rows!==90000||m.response_maps.length!==5||m.response_maps.some(x=>x.keys!==124||x.training_rows!==72000)||m.baseline_certificate.max_kkt_residual>=1e-5||
        m.models.support.max_kkt_residual>=1e-5||m.models.control.max_kkt_residual>=1e-5||m.models.support.new_columns!==398||m.models.control.new_columns!==150||
        !(p.full_seconds_projection>0&&p.full_seconds_projection<=10800)||Math.abs(p.full_seconds_projection-(300+1.5*5*(m.fit_seconds*559968/90000+m.query_seconds*439976/10000)))>1e-5||
        p.full_core_memory_projection>.8*p.gpu_total_bytes||Math.abs(p.full_core_memory_projection-1.3*8*559968*(m.models.support.old_columns+403))>1||
        p.host_projection>.8*p.host_limit||Math.abs(p.host_projection-(p.baseline_rss+1.3*Math.max(0,p.peak_rss-p.baseline_rss)*559968/90000))>1)throw new Error('Response support resource/source/numerical gate did not pass');
    supportFrozenSource=r.pipelineSource;supportProof={code_sha256:r.pipeline_sha256,resource_probe:probe.resource_probe};
  }
  let negativeCleanlabParent=null;
  if(round==='35') {
    if(fs.existsSync(`${artifactDir}/remote.json`))throw new Error('Negative-only Cleanlab already recorded; inspect existing session');
    const previous=JSON.parse(fs.readFileSync('artifacts/round34/summary.json'));
    if(!previous.cleanlab_logit_review||previous.cleanlab_logit_review.candidates.length||previous.cleanlab_member_review.candidates.length||previous.new_submission_review.candidates.length)throw new Error('Review failed original Cleanlab blend families before negative-only follow-up');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=33'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Parent nested Cleanlab audit failed: '+String(check.stderr||check.stdout).slice(-1500));
    const p=JSON.parse(fs.readFileSync('artifacts/round33/remote.json'));
    negativeCleanlabParent={round:33,version:p.executionVersion,code_sha256:p.pipeline_sha256,archive_sha256:crypto.createHash('sha256').update(fs.readFileSync('artifacts/round33/predictions.npz')).digest('hex')};
    metaEnvironment+=`os.environ['FRAUD_CLEANLAB_PARENT_ARCHIVE_SHA256'] = '${negativeCleanlabParent.archive_sha256}'\n`;
  }
  if(round==='36') {
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=35'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Negative-only Cleanlab source audit failed: '+String(check.stderr||check.stdout).slice(-1500));
  }
  let cleanlabFrozenSource=null,cleanlabProbe=null;
  if(round==='33'&&!smoke) {
    if(!resume&&fs.existsSync('artifacts/round33/remote.json'))throw new Error('Cleanlab full run already recorded; inspect its existing session');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit-cleanlab-probe','--round=33','--smoke'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Cleanlab probe audit failed: '+String(check.stderr||check.stdout).slice(-1500));
    const probe=JSON.parse(fs.readFileSync('artifacts/round33/preflight/summary.json')),launch=JSON.parse(fs.readFileSync('artifacts/round33/preflight/remote.json'));
    cleanlabFrozenSource=launch.pipelineSource;
    cleanlabProbe={source_sha256:probe.code_sha256,probe_version:launch.executionVersion??launch.versionNumber,resource_probe:probe.resource_probe,verified_at:new Date().toISOString()};
  }
  let smoothFrozenSource=null,smoothProbe=null;
  if(round==='31'&&!smoke) {
    if(fs.existsSync('artifacts/round31/remote.json'))throw new Error('Full smooth run already recorded; inspect its existing session');
    const review=JSON.parse(fs.readFileSync('artifacts/round30/summary.json'));
    if(review.status!=='complete'||!review.column_evidence_audit?.frozen_inputs_and_source_verified||!review.new_submission_review?.authorization||review.new_submission_review.candidates.length)throw new Error('Review the completed non-promoted LM comparison first');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit-smooth-probe','--round=31','--smoke'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Smooth resource probe audit failed: '+String(check.stderr||check.stdout).slice(-1500));
    const probe=JSON.parse(fs.readFileSync('artifacts/round31/preflight/summary.json')),launch=JSON.parse(fs.readFileSync('artifacts/round31/preflight/remote.json'));
    smoothFrozenSource=launch.pipelineSource;
    if(!smoothFrozenSource.includes("if ROUND == 31 and os.environ.get('FRAUD_SMOKE') != '1':"))throw new Error('Repeat the resource probe with the full-CV source before launch');
    smoothProbe={source_sha256:probe.code_sha256,probe_version:launch.executionVersion??launch.versionNumber,resource_probe:probe.resource_probe,verified_at:new Date().toISOString()};
  }
  let neuralFrozenSource=null,neuralProbe=null;
  if(round==='27'&&!smoke) {
    const probe=JSON.parse(fs.readFileSync('artifacts/round27/preflight/summary.json'));
    const launch=JSON.parse(fs.readFileSync('artifacts/round27/preflight/remote.json'));
    neuralFrozenSource=resume?remote.pipelineSource:launch.pipelineSource;
    const hash=crypto.createHash('sha256').update(neuralFrozenSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex'),p=probe.resource_probe;
    if(probe.status!=='smoke_complete'||probe.feature_release!=='C2'||hash!==probe.code_sha256||hash!==launch.pipeline_sha256||
      !p?.cuda_verified||!p.zero_initialized_head||!p.refit_interface_passed||p.fit_rows!==170000||p.semantic_features!==909||
      !(p.seconds>0)||!(p.full_epoch_seconds_projection>0&&p.full_epoch_seconds_projection<=30)||!(p.full_memory_projection>0&&p.full_memory_projection<=.8*p.gpu_total_bytes)||
      p.teacher_certificate.rows!==170000||!(p.teacher_certificate.max_kkt_residual<1e-5))throw new Error('Neural resource/source/certificate preflight gate failed');
    neuralProbe={verified_at:new Date().toISOString(),source_sha256:hash,probe_version:launch.executionVersion??launch.versionNumber,resource_probe:p};
  }
  let lmFrozenSource=null,lmProbe=null;
  if(round==='28'&&!smoke) {
    const probe=JSON.parse(fs.readFileSync('artifacts/round28/preflight/summary.json')),launch=JSON.parse(fs.readFileSync('artifacts/round28/preflight/remote.json'));
    lmFrozenSource=resume?remote.pipelineSource:launch.pipelineSource;
    const hash=crypto.createHash('sha256').update(lmFrozenSource.replace(/\r\n?/g,'\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex'),p=probe.resource_probe;
    if(probe.status!=='smoke_complete'||hash!==probe.code_sha256||hash!==launch.pipeline_sha256||!p?.cuda_verified||!p.batching_checks_passed||p.score_orders!==2||p.column_count!==24||
      !(p.total_seconds_projection>0&&p.total_seconds_projection<=28800)||!(p.peak_reserved_bytes>0&&p.peak_reserved_bytes<=.8*p.gpu_total_bytes)||
      p.model_file_sha256!=='e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b'||probe.source.feature_matches_train!==0||probe.source.feature_matches_test!==0)
      throw new Error('LM resource/source/checkpoint/row-format gate failed');
    lmProbe={verified_at:new Date().toISOString(),source_sha256:hash,probe_version:launch.executionVersion??launch.versionNumber,resource_probe:p};
  }
  if(round==='25') {
    if(!fs.existsSync('artifacts/round23/summary.json')||JSON.parse(fs.readFileSync('artifacts/round23/summary.json','utf8')).status!=='complete')
      throw new Error('Complete five-fold TabICL predictions are required before incremental stacking');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=23'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Foundation source audit failed before ensemble launch: '+String(check.stderr||check.stdout).slice(-1500));
  }
  if(round==='34') {
    const base=JSON.parse(fs.readFileSync('artifacts/round33/summary.json'));
    if(base.status!=='complete')throw new Error('Complete nested Cleanlab CV required');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=33'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Cleanlab source audit failed: '+String(check.stderr||check.stdout).slice(-1500));
  }
  if(round==='32') {
    const base=JSON.parse(fs.readFileSync('artifacts/round31/summary.json'));
    if(base.status!=='complete')throw new Error('Complete smooth five-fold predictions required');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=31'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Smooth source audit failed before comparison: '+String(check.stderr||check.stdout).slice(-1500));
  }
  if(round==='29') {
    if(!fs.existsSync('artifacts/round27/summary.json')||JSON.parse(fs.readFileSync('artifacts/round27/summary.json')).status!=='complete')throw new Error('Complete neural five-fold archive required before incremental comparison');
    const check=spawnSync(process.execPath,['kaggle.mjs','audit','--round=27'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:1024*1024});
    if(check.status!==0)throw new Error('Neural source audit failed before ensemble launch: '+String(check.stderr||check.stdout).slice(-1500));
  }
  if (fs.existsSync(`${artifactDir}/remote.json`)) {
    const status = await call('get_notebook_session_status', notebook);
    if (['RUNNING', 'QUEUED'].includes(status.status) && !supersedePreflight)
      throw new Error('Notebook already active; inspect progress before relaunching');
    if (supersedePreflight) {
      const changed = remote.pipelineSource.replace(/\r\n?/g, '\n') !== fs.readFileSync('model.py','utf8').replace(/\r\n?/g, '\n');
      let eligible = ['QUEUED','ERROR','CANCEL_ACKNOWLEDGED'].includes(status.status);
      if (round==='54') {
        const audit=JSON.parse(fs.readFileSync(`${artifactDir}/recipe_audit.json`,'utf8'));
        eligible = status.status==='COMPLETE' && audit.round==='54' && audit.seed===42 &&
          audit.source_sha256===remote.pipeline_sha256 && audit.resource_probe?.gate_passed===false &&
          !fs.existsSync('artifacts/round54/remote.json');
      }
      if (!eligible || !changed || remote.superseded_preflight)
        throw new Error('Superseding requires an eligible prior preflight and a changed source');
    }
  }
  const titles = {'63':'Credit Fraud Count Tree CV','62':'Credit Fraud Fourier Correction CV','61':'Credit Fraud Refit Policy CV','60':'Credit Fraud Atypicality CV','58':'Credit Fraud Sparse Digits CV','57':'Credit Fraud Source Frequency CPU CV','56':'Credit Fraud Gaussian Density CV','55':'Credit Fraud Source Frequency CV','54':'Credit Fraud Digit CNN CV','53':'Credit Fraud Excess Risk CV','52':'Credit Fraud Interaction TE CV','20': 'Credit Fraud C2 Fold Local Distillation', '19': 'Credit Fraud Train Test Shift Probe', '17': 'Credit Fraud C2 Full Data Refit', '15': 'Credit Fraud C2 Source Teachers', '16': 'Credit Fraud C2 Source Confirmation', '14': 'Credit Fraud RealMLP C1 Five Fold', '12': 'Credit Fraud Elastic Solver Verification', '13': 'Credit Fraud Elastic Historical Confirmation', '10': 'Credit Fraud Seed42 Control', '11': 'Credit Fraud C1 Model Bank', '7': 'Credit Fraud Encoding Seed A', '8': 'Credit Fraud TabM Five Fold', '9': 'Credit Fraud Encoding Seed B'};
  titles['21']='Credit Fraud Saved OOF Ensembles';
  titles['22']='Credit Fraud Public Diversity Rank Stacks';
  titles['23']='Credit Fraud TabICL C2 Five Fold';
  titles['24']='Credit Fraud Pairwise Ranking Stack';
  titles['25']='Credit Fraud Foundation Incremental Stacks';
  titles['26']='Credit Fraud Conditional Stack Residuals';
  titles['27']='Credit Fraud C2 Periodic Neural Residuals';
  titles['28']='Credit Fraud Column Likelihood DistilGPT2';
  titles['29']='Credit Fraud Neural Incremental Stacks';
  titles['30']='Credit Fraud Column Evidence Stacks';
  titles['31']='Credit Fraud C2 Smooth Interactions';
  titles['32']='Credit Fraud Smooth Incremental Stacks';
  titles['33']='Credit Fraud Nested Cleanlab CV';
  titles['34']='Credit Fraud Cleanlab Incremental Stacks';
  titles['35']='Credit Fraud Cleanlab Negative Only';
  titles['36']='Credit Fraud Cleanlab Negative Stacks';
  titles['37']='Credit Fraud Expanded Bank LM7';
  titles['38']='Credit Fraud Response Support CV';
  titles['39']='Credit Fraud Support Incremental Stacks';
  titles['41']='Credit Fraud Fold Inference Diagnostic';
  titles['42']='Credit Fraud Multisource Stability Stacks';
  titles['43']='Credit Fraud Numeric Token Partition Audit';
  titles['44']='Credit Fraud Token Tail CV';
  titles['45']='Credit Fraud Secondary Meta Validation';
  titles['59']='Credit Fraud New Foundation Pairs';
  titles['47']='Credit Fraud Missing Family Stack';
  titles['48']='Credit Fraud Count Matched CV';
  titles['49']='Credit Fraud TAN CV';
  titles['50']='Credit Fraud TAN Incremental Stack';
  titles['51']='Credit Fraud Count Matched Stacks';
  if (resume && (!remote?.versionNumber || !fs.existsSync(`${artifactDir}/summary.json`)))
    throw new Error('Resume requires downloaded checkpoints and the original notebook version');
  let targetFrozenSource=null;
  if (frequencyRecipe && !smoke && !confirmation) {
    const lease='artifacts/e61-full-launch.lock';
    const sibling=round==='55'?'57':'55';
    let fd;
    try { fd=fs.openSync(lease,'wx'); }
    catch(error) {
      if(error.code==='EEXIST')throw new Error('The other E61 backend is taking the full-CV launch slot');
      throw error;
    }
    process.once('exit',()=>{fs.closeSync(fd);fs.unlinkSync(lease);});
    fs.writeFileSync(fd,String(process.pid));
    if (fs.existsSync(`artifacts/round${sibling}/remote.json`))
      throw new Error('E61 full CV already launched on the other backend');
  }
  if(newRecipe&&!smoke) {
    const check=spawnSync(process.execPath,['kaggle.mjs','audit-new-recipe',`--round=${round}`,'--smoke'],
      {encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:2*1024*1024});
    if(check.status!==0)throw new Error('Resource audit failed: '+String(check.stderr||check.stdout).slice(-2000));
    const folder=`artifacts/round${round}/preflight`;
    const audited=JSON.parse(fs.readFileSync(folder+'/recipe_audit.json'));
    if(!audited.resource_probe?.gate_passed||!(audited.resource_probe.full_seconds_projection<=10800))
      throw new Error('Full recipe exceeds the measured resource budget');
    targetFrozenSource=JSON.parse(fs.readFileSync(folder+'/remote.json')).pipelineSource;
  }
  if(round==='52'&&!smoke) {
    const check=spawnSync(process.execPath,['kaggle.mjs','audit-target','--round=52','--smoke'],{encoding:'utf8',windowsHide:true,timeout:300000,maxBuffer:2*1024*1024});
    if(check.status!==0)throw new Error('Target resource audit failed: '+String(check.stderr||check.stdout).slice(-2000));
    const p=JSON.parse(fs.readFileSync('artifacts/round52/preflight/summary.json')),r=JSON.parse(fs.readFileSync('artifacts/round52/preflight/remote.json'));
    if(!p.target_audit||!p.resource_probe.gate_passed)throw new Error('Target resource gate failed');
    targetFrozenSource=r.pipelineSource;
  }
  if(round==='61'&&!smoke){
    const p=JSON.parse(fs.readFileSync('artifacts/round61/preflight/summary.json','utf8'));
    const r=JSON.parse(fs.readFileSync('artifacts/round61/preflight/remote.json','utf8'));
    if(p.status!=='smoke_complete'||p.code_sha256!==r.pipeline_sha256||
       p.c1_progress?.['0_-1']?.fit_rows!==559968||p.c1_progress?.['0_0']?.fit_rows!==447974||
       !(p.resource_probe?.projected_seconds>0&&p.resource_probe.projected_seconds<42500))
      throw new Error('E68 measured comparison cost does not fit a Kaggle session');
    if(confirmation){
      const primary=JSON.parse(fs.readFileSync('artifacts/round61/policy_audit.json','utf8'));
      if(primary.source_sha256!==r.pipeline_sha256||primary.split_seed!==42||!primary.frozen_stack?.primary_pass)
        throw new Error('E68 confirmation requires a passing audited primary comparison');
    }
    targetFrozenSource=r.pipelineSource;
  }
  const correctionFrozenSource = (fourier || countTree) && !smoke
    ? JSON.parse(fs.readFileSync(`artifacts/round${round}/preflight/remote.json`, 'utf8')).pipelineSource
    : null;
  if (correctionFrozenSource) {
    const probeAudit = JSON.parse(fs.readFileSync(`artifacts/round${round}/preflight/recipe_audit.json`, 'utf8'));
    const sourceHash = crypto.createHash('sha256')
      .update(correctionFrozenSource.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:'))
      .digest('hex');
    if (!probeAudit.resource_probe?.gate_passed || probeAudit.source_sha256 !== sourceHash)
      throw new Error('Correction CV requires the verified source and a passing runtime probe');
  }
  let pipelineSource = resume||multisourceRetry?.serialization ? remote.pipelineSource : correctionFrozenSource??targetFrozenSource??tanFrozenSource??tailFrozenSource??supportFrozenSource??cleanlabFrozenSource??smoothFrozenSource??lmFrozenSource??neuralFrozenSource??tabiclFrozenSource??fs.readFileSync('model.py', 'utf8');
  if (!pipelineSource) throw new Error('No frozen pipeline source available for strict resume');
  const migration = round === '14' && resume ? repairNeuralResumeSource(pipelineSource) : round==='33'&&resume ? repairCleanlabResumeSource(pipelineSource) : null;
  const cleanlabCheckpoint=round==='33'&&resume?verifyCleanlabCheckpoint():null;
  if (migration) {
    const checkpoint = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
    if (checkpoint.code_sha256 !== migration.base_sha256 || remote.pipeline_sha256 !== migration.base_sha256)
      throw new Error('Checkpoint does not match the exact frozen source eligible for repair');
    pipelineSource = migration.source;
  }
  let cleanlabResumeBootstrap='';
  if(cleanlabCheckpoint) {
    const output=await call('list_notebook_session_output',{...notebook,pageSize:30,hasPageSize:true});
    const files=[];
    for(const name of ['summary.json','predictions.npz']) {
      const file=output.files?.find(f=>(f.file_name??f.fileName)===name);
      if(!file?.url||new URL(file.url).protocol!=='https:')throw new Error('Cleanlab saved checkpoint URL missing');
      let bytes=fs.readFileSync(`${artifactDir}/${name}`);
      if(name==='summary.json') {
        const response=await fetch(file.url,{signal:AbortSignal.timeout(60000)});
        if(!response.ok)throw new Error('Remote recovery summary unavailable');
        bytes=Buffer.from(await response.arrayBuffer());
        const official=JSON.parse(bytes.toString('utf8')),local=JSON.parse(fs.readFileSync(`${artifactDir}/${name}`));
        delete local.failed_attempts;
        if(JSON.stringify(official)!==JSON.stringify(local))throw new Error('Official recovery summary differs beyond local attempt ledger');
      }
      files.push({name,url:file.url,sha256:crypto.createHash('sha256').update(bytes).digest('hex')});
    }
    // Failed notebook versions cannot be attached as kernel sources. Fetch their
    // own temporary signed outputs privately, checking exact checkpoint bytes.
    cleanlabResumeBootstrap=`\nimport pathlib,urllib.request,hashlib\n_resume_path=pathlib.Path('/tmp/cleanlab-resume');_resume_path.mkdir(exist_ok=True)\nfor _entry in ${JSON.stringify(files)}:\n    _file=_resume_path/_entry['name']\n    urllib.request.urlretrieve(_entry['url'],_file)\n    assert hashlib.sha256(_file.read_bytes()).hexdigest()==_entry['sha256'],'Checkpoint bytes differ'\nos.environ['FRAUD_RESUME_DIR']=str(_resume_path)\n`;
  }
  const resumeCode = resume ? (cleanlabResumeBootstrap || `\nos.environ['FRAUD_RESUME_DIR'] = str(next(p.parent for p in __import__('pathlib').Path('/kaggle/input').rglob('summary.json') if 'credit-fraud' in str(p)))\n`) +
    (migration ? `os.environ['FRAUD_RESUME_PARENT_CODE_SHA256'] = '${migration.base_sha256}'\n` : '') : '';
  let sparseParent, sparseReplayImage;
  if(replayE58){
    const dir=`artifacts/round53${confirmation?'/confirmation':''}`;
    const r=JSON.parse(fs.readFileSync(dir+'/remote.json'));
    const audited=JSON.parse(fs.readFileSync(dir+'/recipe_audit.json'));
    if(audited.seed!==Number(splitSeed)||audited.source_sha256!==r.pipeline_sha256)throw new Error('E58 parent audit differs');
    sparseReplayImage=r.docker_image;
    if(!/^gcr\.io\/kaggle[^/]*\/python@sha256:[0-9a-f]{64}$/.test(sparseReplayImage))
      throw new Error('E58 replay image is unavailable');
    if(!smoke&&JSON.parse(fs.readFileSync(`artifacts/round${round}/preflight/remote.json`,'utf8')).docker_image!==sparseReplayImage)
      throw new Error('E64 full replay requires the measured probe image');
    sparseParent=r.ref.replace(/^\/code\//,'')+'/'+r.executionVersion;
    const hash=crypto.createHash('sha256').update(fs.readFileSync(dir+'/predictions.npz')).digest('hex');
    metaEnvironment+=`os.environ['FRAUD_E58_ARCHIVE_SHA256'] = '${hash}'\n`;
  }
  const request = {newTitle: smoke ? (round==='61' ? 'Credit Fraud Refit Policy Probe' : countTree ? 'Credit Fraud Count Tree Probe' : fourier ? 'Credit Fraud Fourier Correction Probe' : atypicality ? 'Credit Fraud Atypicality Probe' : sparseDigits ? 'Credit Fraud Sparse Digits Probe' : cpuFrequency ? 'Credit Fraud Source Frequency CPU Probe' : densityRecipe ? 'Credit Fraud Gaussian Density Probe' : round === '55' ? 'Credit Fraud Source Frequency Probe' : round === '54' ? 'Credit Fraud Digit CNN Probe' : round === '53' ? 'Credit Fraud Excess Risk Probe' : round === '52' ? 'Credit Fraud Interaction TE Probe' : round === '49' ? 'Credit Fraud TAN Resource Probe' : round === '48' ? 'Credit Fraud Count Matched Resource Probe' : round === '44' ? 'Credit Fraud Token Tail Resource Probe' : round === '40' ? 'Credit Fraud Three Leaf Resource Probe' : round === '38' ? 'Credit Fraud Response Support Probe' : round === '33' ? 'Credit Fraud Cleanlab Resource Probe' : round === '31' ? 'Credit Fraud C2 Smooth Resource Probe' : round === '28' ? 'Credit Fraud Column LM Resource Probe' : round === '27' ? 'Credit Fraud C2 Neural Resource Probe' : round === '23' ? 'Credit Fraud TabICL C2 Resource Probe' : round === '14' ? 'Credit Fraud RealMLP C1 Preflight' : 'Credit Fraud C1 Preflight') : titles[round]+(confirmation?' Confirmation':''), hasNewTitle: true,
    text: `import os\nos.environ['FRAUD_ROUND'] = '${round}'\nos.environ['FRAUD_SPLIT_SEED'] = '${splitSeed}'\nos.environ['FRAUD_SMOKE'] = '${smoke ? '1' : '0'}'\n${metaEnvironment}${resumeCode}` + pipelineSource, hasText: true,
    language: 'python', hasLanguage: true, kernelType: 'script', hasKernelType: true,
    isPrivate: true, hasIsPrivate: true, enableGpu: ['61','8', '11', '12', '13', '14', '15', '16', '17', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '48', '52', '53', '54', '55'].includes(round), hasEnableGpu: true,
    enableInternet: ['43','8', '11', '12', '13', '14', '15', '16', '17', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '48', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round), hasEnableInternet: true,
    competitionDataSources: ['playground-series-s6e11'],
    datasetDataSources: ['uditjain13/credit-card-fraud-detection-2026'],
    kernelDataSources: resume&&!cleanlabCheckpoint ? [`${notebook.userName}/${notebook.kernelSlug}/${remote.versionNumber}`] : [],
    slug: `${notebook.userName}/${notebook.kernelSlug}`, hasSlug: true,
    sessionTimeoutSeconds: round==='61'?(smoke?6000:43200):replayE58?(smoke?3000:14400):cpuFrequency?(smoke?3000:14400):densityRecipe?(smoke?1800:3900):round==='40'?2400:['33','38','44','48','52','53','54','55','56','57','58','60','62','63'].includes(round) ? (smoke?3000:14400) : round==='31'&&smoke ? 2400 : round==='28'&&!smoke ? 32400 : Number(round) >= 10 ? 7200 : 3900, hasSessionTimeoutSeconds: true,
    kernelExecutionType: 'SaveAndRunAll', hasKernelExecutionType: true};
  if(['21','22','24','25','26','29','30','32','34','36','37','39','42','47','50','51','59'].includes(round)) {
    request.datasetDataSources=['masayakawamata/s6e11-gpt2-target-first-oof'];
    if(round==='22')request.datasetDataSources.push('goodpjw2008/s6e11-oof-bank','megayak/s6e11-target-first-lm');
    request.kernelDataSources=[10,11,12,14,20,...(round==='22'?[21]:['24','26'].includes(round)?[21,22]:round==='25'?[21,22,23]:round==='29'?[21,22,27]:round==='30'?[21,22,27,28,29]:round==='32'?[21,22,31]:round==='34'?[21,22,33]:round==='36'?[21,22,35]:round==='37'?[21,22]:round==='39'?[21,22,37,38]:round==='42'?[21,22,37]:['47','59'].includes(round)?[21,22,37,42]:round==='50'?[21,22,37,42,47,49]:round==='51'?[21,22,37,42,47,48,49,50]:[])].map(n=>{
      const r=JSON.parse(fs.readFileSync(`artifacts/round${n}/remote.json`,'utf8'));
      const parts=(r.ref??r.url).replace(/^https?:\/\/[^/]+\//,'').split('/').filter(Boolean).filter(p=>p!=='code');
      return parts.slice(-2).join('/')+'/'+(r.executionVersion??r.versionNumber);
    });
  }
  if(round==='45') {
    request.datasetDataSources=['masayakawamata/s6e11-gpt2-target-first-oof'];
    request.kernelDataSources=[10,11,12,14,20,22,37,42].map(n=>{const r=JSON.parse(fs.readFileSync(`artifacts/round${n}/remote.json`));return 'abishpius/'+r.ref.split('/').filter(Boolean).at(-1)+'/'+(r.executionVersion??r.versionNumber);});
  }
  if(round==='43') {request.datasetDataSources=[];request.kernelDataSources=[];}
  if(round==='49'){request.datasetDataSources=[];request.kernelDataSources=[];request.sessionTimeoutSeconds=smoke?2400:3900;}
  if(['42','47','50','51','59'].includes(round))request.datasetDataSources.push('alexchilton/s6e11-frozen-public-banks','mathsonchain/s6e11-fraud-oof-test-17-single-models','masayakawamata/s6e11-tabpack-cpu-starter-predictions');
  if(['47','50','51'].includes(round))request.datasetDataSources.push('goodpjw2008/s6e11-target-first-gpt2-seed-2026','sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs');
  if(round==='41') {
    request.datasetDataSources=[];
    request.kernelDataSources=[12,20].map(n=>{const r=JSON.parse(fs.readFileSync(`artifacts/round${n}/remote.json`));return 'abishpius/'+r.ref.split('/').filter(Boolean).at(-1)+'/'+(r.executionVersion??r.versionNumber);});
  }
  if(round==='37')request.datasetDataSources.push('goodpjw2008/s6e11-oof-bank','goodpjw2008/s6e11-compact-lm-seed7');
  if(round==='59')request.kernelDataSources.push('davutkursun/s6e11-tfms-on-2xt4-do-they-add-to-the-stack/2');
  if(sparseParent)request.kernelDataSources=[sparseParent];
  if(negativeCleanlabParent)request.kernelDataSources=[`abishpius/credit-fraud-nested-cleanlab-cv/${negativeCleanlabParent.version}`];
  // MCP save_notebook drops data sources; the official API attaches them correctly.
  // Same endpoint and enum serialization as the official kagglesdk client.
  const sdkRequest = Object.fromEntries(['slug', 'newTitle', 'text', 'language', 'kernelType', 'isPrivate',
    'enableGpu', 'enableInternet', 'competitionDataSources', 'datasetDataSources', 'kernelDataSources',
    'sessionTimeoutSeconds'].map(key => [key, request[key]]));
  sdkRequest.kernelExecutionType = 'SAVE_AND_RUN_ALL';
  if (request.enableGpu) sdkRequest.machineShape = 'NvidiaTeslaT4';
  if (sparseReplayImage) sdkRequest.dockerImage = sparseReplayImage;
  if (round!=='59' && !densityRecipe && !cpuFrequency && !replayE58 && ['14', '15', '16', '17', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round)) {
    const known = await call('get_notebook_info', {userName: 'abishpius',
      kernelSlug: 'credit-fraud-elastic-solver-verification', versionLabel: 'v3', hasVersionLabel: true});
    const image = known.metadata?.docker_image;
    if (!image || !/^gcr.io\/kaggle[^/]*\/python@sha256:[0-9a-f]{64}$/.test(image))
      throw new Error('Known working GPU image unavailable');
    sdkRequest.dockerImage = image;
  }
  const response = await fetch('https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel', {
    method: 'POST', headers: {Authorization: `Bearer ${token}`, 'Content-Type': 'application/json'},
    body: JSON.stringify(sdkRequest), signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`Kaggle push HTTP ${response.status}: ${(await response.text()).slice(0, 500)}`);
  const result = await response.json();
  if (result.error || ['invalidDatasetSources', 'invalidCompetitionSources', 'invalidKernelSources'].some(key => result[key]?.length))
    throw new Error(JSON.stringify(result));
  const attempts = [...(remote?.attempts ?? [])];
  if(multisourceRetry&&!attempts.some(a=>a.version===multisourceRetry.version))attempts.push(multisourceRetry);
  if (remote?.versionNumber && fs.existsSync(`${artifactDir}/summary.json`)) {
    const previous = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
    if (previous.status === 'partial' && previous.error && !attempts.some(a => a.version === remote.versionNumber))
      attempts.push({version: remote.versionNumber, status: 'failed', reason: previous.error,
        code_sha256: previous.code_sha256, completed_folds: Object.keys(previous.c1_progress ?? {}).length});
  }
  const superseded = supersedePreflight ? {version: remote.executionVersion ?? remote.versionNumber,
    status: round==='54' ? 'completed_above_resource_budget' : 'cancelled_obsolete',
    reason: round==='54' ? 'Reuse map-invariant query features and bound matrix copies; preserve the CNN, feature set and validation.'
      : 'Static source review: Lightning teardown moves parameters to CPU; original post-fit CUDA assertion can fail before resource metrics are saved. Both obsolete sessions were identified from official download redirects and cancellation was acknowledged.',
    original_manifest: remote, recorded_at: new Date().toISOString()} : remote?.superseded_preflight;
  const manifest = {...result, pipelineSource,
    pipeline_sha256: crypto.createHash('sha256').update(pipelineSource.replace(/\r\n?/g, '\n').split('"""Kaggle cumulative modeling:').slice(1).join('"""Kaggle cumulative modeling:')).digest('hex'),
    attempts, executionVersion: result.versionNumber ?? result.version_number,
    ...(tabiclProbe?{tabicl_probe_acceptance:tabiclProbe}:{}),
    ...(neuralProbe?{neural_probe_acceptance:neuralProbe}:{}),
    ...(smoothProbe?{smooth_probe_acceptance:smoothProbe}:{}),
    ...(cleanlabProbe?{cleanlab_probe_acceptance:cleanlabProbe}:{}),
    ...(cleanlabCheckpoint?{cleanlab_resume_checkpoint:cleanlabCheckpoint}:{}),
    ...(negativeCleanlabParent?{negative_cleanlab_parent:negativeCleanlabParent}:{}),
    ...(supportProof?{support_probe_acceptance:supportProof}:{}),
    ...(tailProof?{tail_probe_acceptance:tailProof}:{}),
    ...(tanProof?{tan_probe_acceptance:tanProof}:{}),
    ...(lmProbe?{lm_probe_acceptance:lmProbe}:{}),
    ...(metaBaseline?{baseline_acceptance:metaBaseline}:{}),
    execution_api: 'Official SDK SaveKernel SAVE_AND_RUN_ALL', docker_image: sdkRequest.dockerImage,
    ...(superseded ? {superseded_preflight: superseded} : {}),
    ...((migration || remote?.resume_source_migration) ? {resume_source_migration: migration ?? remote.resume_source_migration} : {}),
    previous_preflights: [...(remote?.previous_preflights ?? []),
      ...(smoke && fs.existsSync(`${artifactDir}/summary.json`) ? [{version: remote.executionVersion ?? remote.versionNumber,
        summary: JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'))}] : [])]};
  fs.writeFileSync(`${artifactDir}/remote.json.tmp`, JSON.stringify(manifest, null, 2));
  fs.renameSync(`${artifactDir}/remote.json.tmp`, `${artifactDir}/remote.json`);
  console.log(JSON.stringify(result, null, 2));
} else if (command === 'progress') {
  const request = notebook;
  const status = await call('get_notebook_session_status', request);
  console.log(JSON.stringify(status));
  const output = unpack(await rpc('tools/call', {name: 'list_notebook_session_output', arguments: {request}}));
  const log = output.log ? JSON.parse(output.log).map(e => e.data).join('')
    : Number(round) >= 14 && status.status === 'RUNNING' ? await snapshotLiveLog(request) : '';
  if (log) {
    fs.writeFileSync(`${artifactDir}/model.log`, log);
    const completed = {};
    for (const line of log.split('\n')) {
      const match = line.match(round==='61'
        ? /^E68_FIT_COMPLETE (\d+_-?\d+) (\{.*\})$/
        : /^C1_FOLD_COMPLETE (\d+) (\{.*\})$/);
      if (match) completed[match[1]] = JSON.parse(match[2]);
    }
    if (Object.keys(completed).length && fs.existsSync(`${artifactDir}/remote.json`)) {
      const manifest = JSON.parse(fs.readFileSync(`${artifactDir}/remote.json`, 'utf8'));
      manifest.training_progress = {observed_at: new Date().toISOString(), completed_folds: completed,
        note: 'Live-log progress only; promotion requires the complete audited prediction archive'};
      fs.writeFileSync(`${artifactDir}/remote.json.tmp`, JSON.stringify(manifest, null, 2));
      fs.renameSync(`${artifactDir}/remote.json.tmp`, `${artifactDir}/remote.json`);
    }
    console.log(log.split('\n').filter(line => /FOLD|COMPLETE|FAILED|Traceback|Error|SOURCE_AUDIT/.test(line)).slice(-12).join('\n'));
  }
  if (output.files) console.log(JSON.stringify(output.files.map(f => f.file_name ?? f.fileName)));
} else if (command === 'download') {
  if (!['7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round)) throw new Error('Earlier archives are preserved; use the existing local files');
  if (fs.existsSync(`${artifactDir}/summary.json`) && JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8')).ensemble_review)
    throw new Error('This archive contains consolidated ensembles; use audit instead of overwriting it with remote base predictions');
  if(newRecipe&&candidates.length)throw new Error('Preserve locked recipe outputs');
  if(round==='52'&&fs.existsSync(`${artifactDir}/summary.json`)&&JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).target_submission_review)throw new Error('Target submission locks already exist; audit instead of downloading');
  if(['47','50','51','59'].includes(round)&&fs.existsSync(`${artifactDir}/summary.json`)&&JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).new_submission_review)
    throw new Error('E53 predictions already reviewed; audit the locked results instead of overwriting them');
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
  if (remote?.attempts?.length) {
    const rows = readExperiments();
    for (const a of remote.attempts) {
      const run_id = `r${round}_attempt_v${a.version}`;
      if (!rows.some(r => r.run_id === run_id)) rows.push({run_id, status: 'failed', reason: a.reason,
        code_sha256: a.code_sha256, completed_folds: a.completed_folds});
    }
    writeExperiments(rows);
    downloadedSummary.failed_attempts = remote.attempts;
    fs.writeFileSync(`${artifactDir}/summary.json`, JSON.stringify(downloadedSummary, null, 2));
  }
  if (['39','41','42','43','45','47','50','51','59'].includes(round)||round==='61'&&!smoke&&downloadedSummary.status==='complete'||(['48','49','52','53','54','55','56','57','58','60','62','63'].includes(round)&&!smoke&&downloadedSummary.status==='complete')) {
    if(status.status!=='COMPLETE'||downloadedSummary.status!=='complete')throw new Error('Support comparison is incomplete');
    const comparisonCandidates=downloaded.has('candidates.json')
      ? JSON.parse(fs.readFileSync(`${artifactDir}/candidates.json`,'utf8'))
      : round==='61'?downloadedSummary.candidates:null;
    if(!Array.isArray(comparisonCandidates)||comparisonCandidates.length)throw new Error('Comparison must ship no automatic candidates');
    console.log('Complete support comparison retrieved; independent review required before submission');
  } else if (smoke || ['17', '19'].includes(round) || (['33','35'].includes(round)&&status.status==='ERROR'&&!downloadedSummary.status) || (['11', '12', '13', '14', '15', '16', '20', '23', '27', '28', '31', '33', '35', '38', '40', '44', '48', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round) && downloadedSummary.status === 'partial')) {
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
} else if (command === 'audit-refit-policy') {
  auditRefitPolicy();
} else if (command === 'audit-new-recipe') {
  auditNewRecipe();
} else if (command === 'prepare-amount-submission' || command === 'prepare-amount-exploratory') {
  await prepareAmountSubmission(false,command==='prepare-amount-exploratory');
} else if (command === 'prepare-recipe-submission') {
  prepareRecipeSubmission();
} else if (command === 'audit-target' || command === 'prepare-target-submissions') {
  auditTarget(command==='prepare-target-submissions');
} else if (command === 'audit') {
  if(round==='49')auditTan(); else if(['44','48'].includes(round))auditTailArtifacts(); else if(['42','47','50','51','59'].includes(round))auditMultisource(); else if (round === '18') auditBlends(); else if (round === '17') prepareRefit(false); else auditPredictions();
} else if (command === 'submit' || command === 'submit-exploratory') {
  if(newRecipe) {
    if(command!=='submit'||smoke||confirmation) throw new Error('Use confirmed primary predictions for submission');
    if(round==='53'&&candidates[0]?.model==='r53_amount_taper') await prepareAmountSubmission(true,candidates[0].research_only===true);
    else prepareRecipeSubmission(true);
  }
  if(round==='52') {
    if(command!=='submit'||smoke)throw new Error('Submit only full audited target-encoding outputs');
    auditTarget();const s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)),review=s.target_submission_review;
    if(review?.authorization!=='User requested target-encoding experiments and submissions, including exploratory trials'||
       candidates.length!==2||JSON.stringify(candidates)!==JSON.stringify(review.candidates))throw new Error('Two fixed pre-score target-encoding locks required');
    for(const [i,w] of [.10,.25].entries()) {
      const c=candidates[i];
      if(c.model!==`r52_te_w${Math.round(w*100)}`||c.weight!==w||!c.research_only||
         crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==c.sha256)throw new Error('Target-encoding exploratory candidate changed');
    }
  }
  if(command==='submit-exploratory') {
    if(round!=='44'||smoke)throw new Error('Exploratory authorization is limited to full44');
    const audit=auditTailArtifacts(true),s=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`));
    const lock=s.exploratory_submission_review;
    const best=[...audit.points].sort((a,b)=>b.oof_auc-a.oof_auc)[0];
    if(lock?.authorization!=='User explicitly requested a leaderboard trial despite failed promotion gates'||
       lock.model!=='r44_tail_matched_w10'||lock.model!==best.model||lock.original_promotion_gate_passed!==false||
       lock.filename!=='submission_r44_tail_matched_w10.csv'||lock.oof_auc!==best.oof_auc||
       lock.predictions_sha256!==crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/predictions.npz`)).digest('hex')||
       lock.sha256!==crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${lock.filename}`)).digest('hex'))
      throw new Error('Exploratory candidate differs from explicit authorization and pre-score lock');
    candidates=[lock];validateSubmissions(readPredictionArchive(`${artifactDir}/predictions.npz`));
  }
  if(['23','24','26','27','28'].includes(round))throw new Error('New foundation/ranking/conditional experiments require completed artifact/source review and pre-score candidate locks before submission');
  if(command==='submit'&&['29','30','32','34','36','37','39','42','44','47','50','51'].includes(round)) {
    const followupState=round==='34'?JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)):null;
    const followup=followupState?.cleanlab_logit_review??followupState?.cleanlab_member_review;
    const audit=round==='44'?auditTailArtifacts(true):['42','47','50','51','59'].includes(round)?auditMultisource():round==='39'?auditSupportComparison():round==='37'?auditExpansion():followup?auditCleanlabMembers(true,followupState.cleanlab_logit_review?'logit':'probability'):round==='30'?auditColumnEvidenceEnsembles():auditNeuralEnsembles(),review=followup??JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).new_submission_review;
    if(round==='44'&&(smoke||review?.requires_secondary_outer_validation&&!review?.secondary_outer_validation_passed))throw new Error('Tail finalist requires actual secondary outer validation before submission');
    if(['50','51'].includes(round)&&review?.requires_secondary_outer_validation&&!review?.secondary_outer_validation_passed)throw new Error('New internal finalist requires actual secondary outer validation before submission');
    if(!review?.authorization||!review.research_meta_cv_only||!candidates.length||candidates.length>2||candidates.length!==review.candidates.length)throw new Error('New neural candidate review locks missing');
    for(const c of candidates) {
      const lock=review.candidates.find(v=>v.model===c.model),p=audit.points.find(v=>v.model===c.model);
      if(!lock||!p||!c.research_only||p.gain<.00005||p.fold_wins<4||c.filename!==lock.filename||c.sha256!==lock.sha256||crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)throw new Error('New neural candidate differs from validated lock');
    }
  }
  if(round==='25') {
    const audited=auditFoundationEnsembles();
    const review=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`)).foundation_submission_review;
    if(!review?.authorization||!review.research_meta_cv_only||!candidates.length||candidates.length>2||review.candidates.length!==candidates.length)throw new Error('Foundation candidate locks missing');
    for(const c of candidates) {
      const lock=review.candidates.find(v=>v.model===c.model),point=audited.points.find(v=>v.model===c.model);
      if(!c.research_only||!lock||!point||point.gain<.00005||point.fold_wins<4||c.filename!==lock.filename||c.sha256!==lock.sha256||crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)throw new Error('Foundation candidate differs from review lock');
    }
  }
  if(round==='22') {
    auditPublicEnsembles();
    const review=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')).public_submission_review;
    if(!review?.authorization||!review.research_meta_cv_only||candidates.length!==2||review.candidates.length!==2)throw new Error('Public diversity submission locks missing');
    for(const model of ['r22_rank_expanded_strong','r22_rank_expanded_mild']) {
      const c=candidates.find(c=>c.model===model),lock=review.candidates.find(c=>c.model===model);
      if(!c?.research_only||!lock||c.filename!==lock.filename||c.sha256!==lock.sha256||crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)throw new Error('Public diversity candidate changed');
    }
  }
  if(round==='21') {
    auditSavedEnsembles();
    const review=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8')).stack_submission_review;
    if(!review?.authorization||!review.research_meta_cv_only||candidates.length!==2||review.candidates.length!==2)
      throw new Error('Explicit stack submission review and two locked files required');
    for(const model of ['r21_stack_strong','r21_stack_mild']) {
      const c=candidates.find(c=>c.model===model),lock=review.candidates.find(c=>c.model===model);
      if(!c?.submission_authorized||!c.research_only||!lock||c.filename!==lock.filename||c.sha256!==lock.sha256||
        crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==lock.sha256)
        throw new Error('Stack candidate differs from pre-score lock');
    }
  }
  if (round === '19') throw new Error('Domain diagnostics cannot be submitted as fraud predictions');
  if (round === '18') auditBlends(true);
  if (round === '20') {
    const summary=JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`,'utf8'));
    if(summary.distillation_weight_review) auditStudentBlends(true);
    const review=summary.distillation_weight_review??summary.distillation_review;
    const c=review?.promoted_candidates?.[0], h=review?.hypotheses?.find(h=>h.model===c?.model);
    if(!summary.distillation_review?.frozen_source_verified || !summary.distillation_review.outer_partitions_verified || review.promoted_candidates.length!==1 ||
      candidates.length!==1 || candidates[0].model!==c.model || (!summary.distillation_weight_review&&(!h?.promotable || h.delta_vs_champion<.00010 || h.fold_wins<4)) ||
      crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${c.filename}`)).digest('hex')!==c.sha256)
      throw new Error('Fold-isolated distillation/control promotion and locked file required');
  }
  validateSubmissions();
  if (round === '12') {
    const s = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
    const review = s.ensemble_review, lock = review?.candidate_lock;
    if (!review?.per_fit_kkt_passed || !review.frozen_source_verified || review.fold_wins < 4 ||
        review.delta_vs_control < .00020 || review.historical_fold_wins_vs_individual_control < 4 ||
        review.historical_delta_vs_individual_control < .00020 || !lock || candidates.length !== 1 ||
        candidates[0].model !== lock.model || candidates[0].filename !== lock.filename ||
        crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${lock.filename}`)).digest('hex') !== lock.sha256)
      throw new Error('Final promotion evidence or locked candidate hash did not pass');
  }
  if (['14', '15', '17'].includes(round)) {
    const s = JSON.parse(fs.readFileSync(`${artifactDir}/summary.json`, 'utf8'));
    const review = round === '14' ? s.e15_review : round === '15' ? s.source_review : s.full_refit_review;
    const promoted = review?.promoted_candidates ?? [];
    if (!review?.frozen_source_verified || promoted.length !== 1 || candidates.length !== 1 ||
        candidates[0].model !== promoted[0].model || crypto.createHash('sha256').update(fs.readFileSync(`${artifactDir}/${candidates[0].filename}`)).digest('hex') !== promoted[0].sha256)
      throw new Error('Audited promotion and candidate lock required');
    if (round === '15' && (!review.gates_passed || !review.original_only_teachers_verified ||
        !review.internal.passed || !review.historical.passed || !review.blended.passed))
      throw new Error('C2 matched-fold, historical and fixed-blend promotion gates required');
    if (round === '17' && (!review.parent_components_verified || !review.test_only_no_new_oof_claim))
      throw new Error('Full-refit recipe identity and honest CV reference required');
  }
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
    const entry = {model: name, filename, sha256: crypto.createHash('sha256').update(bytes).digest('hex'),
      submitted_at: new Date().toISOString(), state: 'requesting'};
    ledger.push(entry);
    fs.writeFileSync(ledgerPath, JSON.stringify(ledger, null, 2));
    entry.result = await call('submit_to_competition', {
      competitionName: 'playground-series-s6e11', blobFileTokens: upload.token,
      submissionDescription: ['14', '15', '17', '18', '20', '21', '22', '25', '29', '30', '32', '34', '36', '37', '39', '42', '44', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59','60','61','62','63'].includes(round) ? candidates.find(c => c.model === name).description : name.includes('gpt2_blend')
        ? `75% verified C1 elastic-net + 25% GPT-2; five-fold seed42 OOF ${oof_auc}; GPT-2 by Masaya Kawamata, Chris Deotte method; CC BY 4.0 dataset v2`
        : `Round ${round}: ${name}; stratified ${round === '1' ? 3 : 5}-fold CV; OOF ${oof_auc ?? 'archived'}`, hasSubmissionDescription: true});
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
  throw new Error('Usage: tools [regex] | call TOOL (JSON stdin) | launch-api | progress | download | validate | audit | ensemble | self-check | submit | scores | audit-public | review-c1 | watch [--round=1..14] [--split-seed=42|20261104] [--smoke] [--resume]');
}
