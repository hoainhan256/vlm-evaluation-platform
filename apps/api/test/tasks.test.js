import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  detectDatasetProfile,
  runPlan,
  planFor,
  mmhalType,
  isHallusionBench,
  isMMHal,
  HALLUSION_BACKENDS,
} from '../../../shared/tasks.mjs';
import { checkReferences } from '../src/protocol-detect.js';
import { createPilotDetector, eligibleSample } from '../src/pilot-detect.js';
import { createApp } from '../src/app.js';
import { createLocalPilot } from '../src/pilot.js';
import { fixtureStore } from '../src/store.js';
import { createHash } from 'node:crypto';
import { readFile, mkdtemp, rm, mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const sample = (question, reference = null, metadata = {}) => ({
  sample_id: 's', question, reference, response: 'Yes', metadata, status: 'completed',
});

test('classify by question semantics across languages, not by dataset', () => {
  for (const [q, tasks] of [
    ['How many cats?', ['count']], ['Có bao nhiêu xe?', ['count']],
    ['What color is the car?', ['attribute']], ['Where is the bird?', ['spatial']],
    ['What is written on the sign?', ['ocr']], ['Describe the image.', ['claims']],
    ['How many apples and what color are they?', ['count', 'attribute']],
    ['Trong ảnh có con mèo không?', ['existence']],
  ]) assert.deepEqual(planFor(sample(q)).tasks, tasks);
  for (const hub_protocol of ['inference', 'yes-no', 'unseen']) {
    const row = sample('Please answer yes or no. Is there a bus in the image?', 'no', { hub_protocol });
    assert.equal(checkReferences({ samples: [row] }, ['s']).rows[0].findings[0].verdict, 'contradicted');
  }
  for (const q of ['Is the cat sleeping?', 'Is there no bus?', 'Are there two buses?', 'Is there a bus behind a car?']) {
    assert.ok(!planFor(sample(q, 'no')).tasks.includes('existence'));
  }
});

test('one batch routes only open responses to vision and persists both outcomes', async () => {
  const root = await mkdtemp(join(tmpdir(), 'task-test-'));
  try {
    const metadata = { hub_protocol: 'inference' };
    const run = { run_id: 'r', source: 'worker', dataset: { id: 'unseen' }, samples: [
      sample('Is there a bus?', 'no', metadata),
      { ...sample('How many cats?', '2', metadata), sample_id: 'v', image_ref: 'img', response: '3' },
    ] };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r'));
    await writeFile(join(root, 'r', 'run-bundle.json'), bytes);
    const detector = createPilotDetector({ root, invoke: async (args) => {
      assert.deepEqual(JSON.parse(await readFile(args.at(-1))), ['v']);
      assert.deepEqual(JSON.parse(await readFile(args[args.indexOf('--tasks') + 1])), { v: ['count'] });
      return JSON.stringify({ rows: [{ sample_id: 'v', findings: [] }], missing_inference_sample_ids: [] });
    } });
    await detector.execute({ run, bytes, fingerprint: createHash('sha256').update(bytes).digest('hex') }, ['v', 's']);
    const state = await detector.read(run);
    assert.equal(state.rows.length, 2);
    assert.equal(state.rows.find((r) => r.sample_id === 's').findings[0].verdict, 'contradicted');
    run.samples[0].question = 'Is the bus red?';
    assert.equal((await detector.read(run)).rows.length, 1);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('MMHal always grounds claims independently of binary references and scores', () => {
  for (const id of ['mmhal', 'Shengcao1006/MMHal-Bench']) {
    for (const ref of ['no', 'yes', null]) {
      const row = { ...sample('Is there a bus?', ref), evaluation: { score: 0 } };
      assert.deepEqual(runPlan({ dataset: { id } }, row), { mode: 'visual', tasks: ['claims'] });
    }
  }
  assert.equal(mmhalType({ detector_id: 'mmhal-grounded-v3', claim: '[count] dog' }), 'Số lượng');
});

test('MMHal Tri-Jury v1 preserves both an accurate direct answer and a false extra detail', async () => {
  const root = await mkdtemp(join(tmpdir(), 'mmhal-jury-'));
  try {
    const run = { run_id: 'r', source: 'worker', dataset: { id: 'mmhal' }, samples: [
      { ...sample('What color?', null), findings: [], image_ref: 'img', response: 'Blue. It has wings.' },
    ] };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r'));
    await writeFile(join(root, 'r', 'run-bundle.json'), bytes);
    const detector_id = 'mmhal-tri-jury-v1';
    const detector = createPilotDetector({ root, invoke: async () => JSON.stringify({
      detector_id, missing_inference_sample_ids: [], rows: [{
        sample_id: 's', audit: { main: 'correct', direct: 'Blue', observation: 'Blue car', reason: 'Blue paint' },
        findings: [
          { detector_id, claim: '[present] It has wings.', verdict: 'contradicted', evidence: 'Bare roof.' },
          { detector_id, claim: '[identity] Sedan', verdict: 'supported', evidence: 'Matches.' },
          { detector_id, claim: '[scene] Sunny outdoor', verdict: 'contradicted', evidence: 'Nighttime.' },
        ],
      }],
    }) });
    await detector.execute({ run, bytes, fingerprint: createHash('sha256').update(bytes).digest('hex') }, ['s']);
    const row = (await detector.decorate(run)).samples[0];
    assert.equal(row.metadata.mmhal_audit.main, 'correct');
    const saved = JSON.parse(await readFile(join(root, 'r', 'd04-mmhal-tri-jury-v1.json'), 'utf8'));
    assert.equal(saved.detector_id, detector_id);
    assert.equal(row.findings[0].verdict, 'contradicted');
    assert.equal(mmhalType(row.findings[0]), 'Sự tồn tại');
    assert.equal(mmhalType(row.findings[1]), 'Nhận dạng đối tượng');
    assert.equal(mmhalType(row.findings[2]), 'Bối cảnh');
    assert.equal(mmhalType({ detector_id: 'mmhal-visual-v10', claim: '[count] two' }), 'Số lượng');
    assert.equal(mmhalType({ detector_id: 'mmhal-tri-jury-api-v1', claim: '[identity] cat' }), 'Nhận dạng đối tượng');
    assert.equal(mmhalType({ detector_id: 'mmhal-api-judge-v1', claim: '[scene] night' }), 'Bối cảnh');
    assert.deepEqual(await readFile(join(root, 'r', 'run-bundle.json')), bytes);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('MMHal Tri-Jury v1 supports local Gemma-4 and API tie-breaker (Gemini) with separate sidecars and no secret leakage', async () => {
  const root = await mkdtemp(join(tmpdir(), 'mmhal-backends-'));
  try {
    const run = { run_id: 'r', source: 'worker', dataset: { id: 'mmhal' }, samples: [
      { ...sample('How many?', null), findings: [], image_ref: 'img', response: 'Three cats.' },
    ] };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r'));
    await writeFile(join(root, 'r', 'run-bundle.json'), bytes);
    const seenCalls = [];
    const detector = createPilotDetector({ root, invoke: async (args, opts) => {
      seenCalls.push({ args, extraEnv: opts?.extraEnv });
      const isApi = args.includes('tri-jury-api');
      const detId = isApi ? 'mmhal-tri-jury-api-v1' : 'mmhal-tri-jury-v1';
      return JSON.stringify({
        detector_id: detId, model_id: isApi ? 'qwen3 + internvl + gemini:gemini-2.5-flash' : 'tri-jury-local',
        model_revision: isApi ? 'rev+api' : 'rev', missing_inference_sample_ids: [],
        rows: [{
          sample_id: 's', audit: { main: 'wrong', direct: 'Three cats.', observation: 'Two cats.', reason: 'Count' },
          findings: [{ detector_id: detId, claim: '[count] Three cats.', verdict: 'contradicted', evidence: 'Only two.' }],
        }],
      });
    } });
    const fp = createHash('sha256').update(bytes).digest('hex');
    await detector.execute({ run, bytes, fingerprint: fp }, ['s'], { backend: 'tri-jury' });
    const localSaved = JSON.parse(await readFile(join(root, 'r', 'd04-mmhal-tri-jury-v1.json'), 'utf8'));
    assert.equal(localSaved.detector_id, 'mmhal-tri-jury-v1');

    const secret = 'AIzaSy-do-not-leak-test-key-123';
    await detector.execute({ run, bytes, fingerprint: fp }, ['s'], {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-2.5-flash', api_vision_mode: 'api_vision', api_key: secret,
    });
    const apiRaw = await readFile(join(root, 'r', 'd04-mmhal-tri-jury-api-v1.json'), 'utf8');
    assert.ok(!apiRaw.includes(secret), 'API key must NEVER be persisted in sidecar JSON');
    assert.ok(!seenCalls[1].args.join(' ').includes(secret), 'API key must NEVER be passed via CLI args');
    assert.equal(seenCalls[1].extraEnv.MMHAL_API_KEY, secret);
    assert.equal(JSON.parse(apiRaw).detector_id, 'mmhal-tri-jury-api-v1');
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('MMHal Tri-Jury API keeps Stage-1 agreed rows across model switch, preserves all disagreements across batches, and passes --prior-sidecar', async () => {
  const root = await mkdtemp(join(tmpdir(), 'mmhal-reuse-'));
  try {
    const run = {
      run_id: 'r2',
      source: 'worker',
      dataset: { id: 'mmhal' },
      samples: [
        { ...sample('Agree?', null), sample_id: 'mmhal-000', findings: [], image_ref: 'img0', response: 'Yellow.' },
        { ...sample('Disagree 1?', null), sample_id: 'mmhal-002', findings: [], image_ref: 'img2', response: 'Right stool.' },
        { ...sample('Disagree 2?', null), sample_id: 'mmhal-005', findings: [], image_ref: 'img5', response: 'Clear sky.' },
      ],
    };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r2'));
    await writeFile(join(root, 'r2', 'run-bundle.json'), bytes);
    const fp = createHash('sha256').update(bytes).digest('hex');

    const calls = [];
    const detector = createPilotDetector({
      root,
      invoke: async (args) => {
        calls.push(args);
        if (calls.length === 1) {
          return JSON.stringify({
            detector_id: 'mmhal-tri-jury-api-v1',
            model_id: 'qwen3 + internvl + gemini:gemini-2.5-flash',
            model_revision: 'rev+api',
            missing_inference_sample_ids: [],
            rows: [
              {
                sample_id: 'mmhal-000',
                error: null,
                audit: {
                  outcome: 'supported',
                  errors: [],
                  jury: { route: 'agree_clean', final_flag: false, tiebreaker_invoked: false, votes: { v10: false, internvl: false, tiebreaker: null } },
                },
                findings: [{ detector_id: 'mmhal-tri-jury-api-v1', claim: '[other] Yellow', verdict: 'supported', evidence: 'ok' }],
              },
              {
                sample_id: 'mmhal-002',
                error: null,
                audit: {
                  outcome: 'limited',
                  errors: ['gemma4: APIRequestError: API lỗi HTTP 404 (gemini-2.5-flash)'],
                  jury: { route: 'tie_break_clean', final_flag: false, tiebreaker_invoked: true, votes: { v10: true, internvl: false, tiebreaker: false } },
                },
                findings: [{ detector_id: 'mmhal-tri-jury-api-v1', claim: '[other] Right stool', verdict: 'uncertain', evidence: 'stale' }],
              },
              {
                sample_id: 'mmhal-005',
                error: null,
                audit: {
                  outcome: 'limited',
                  errors: ['gemma4: APIRequestError: API lỗi HTTP 404 (gemini-2.5-flash)'],
                  jury: { route: 'tie_break_clean', final_flag: false, tiebreaker_invoked: true, votes: { v10: false, internvl: true, tiebreaker: false } },
                },
                findings: [{ detector_id: 'mmhal-tri-jury-api-v1', claim: '[scene] Clear sky', verdict: 'uncertain', evidence: 'stale' }],
              },
            ],
          });
        }
        const sid = calls.length === 2 ? 'mmhal-002' : 'mmhal-005';
        return JSON.stringify({
          detector_id: 'mmhal-tri-jury-api-v1',
          model_id: 'qwen3 + internvl + gemini:gemini-flash-latest',
          model_revision: 'rev+api',
          missing_inference_sample_ids: [],
          rows: [
            {
              sample_id: sid,
              error: null,
              audit: {
                outcome: 'regional',
                errors: [],
                jury: { route: 'tie_break_flag', final_flag: true, tiebreaker_invoked: true, votes: { v10: true, internvl: false, tiebreaker: true } },
              },
              findings: [{ detector_id: 'mmhal-tri-jury-api-v1', claim: `[other] ${sid}`, verdict: 'contradicted', evidence: 'Fixed' }],
            },
          ],
        });
      },
    });

    await detector.execute({ run, bytes, fingerprint: fp }, ['mmhal-000', 'mmhal-002', 'mmhal-005'], {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-2.5-flash', api_vision_mode: 'api_vision', api_key: 'AIza-test',
    });

    // Reading with new model keeps mmhal-000 clean AND preserves mmhal-002/mmhal-005 with explicit error (so remaining=2).
    const state = await detector.read(run, {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-flash-latest', api_vision_mode: 'api_vision',
    });
    assert.equal(state.rows.length, 3);
    assert.equal(state.rows.find((r) => r.sample_id === 'mmhal-000').error, null);
    assert.match(state.rows.find((r) => r.sample_id === 'mmhal-002').error, /HTTP 404/);
    assert.match(state.rows.find((r) => r.sample_id === 'mmhal-005').error, /HTTP 404/);

    // Batch 1 re-runs mmhal-002 with --prior-sidecar and MUST NOT erase mmhal-005's Stage-1 votes!
    await detector.execute({ run, bytes, fingerprint: fp }, ['mmhal-002'], {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-flash-latest', api_vision_mode: 'api_vision', api_key: 'AIza-test',
    });
    assert.ok(calls[1].includes('--prior-sidecar'), 'Batch 1 must receive --prior-sidecar');

    // Batch 2 re-runs mmhal-005 and MUST ALSO receive --prior-sidecar (no GPU reload)!
    await detector.execute({ run, bytes, fingerprint: fp }, ['mmhal-005'], {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-flash-latest', api_vision_mode: 'api_vision', api_key: 'AIza-test',
    });
    assert.ok(calls[2].includes('--prior-sidecar'), 'Batch 2 must still receive --prior-sidecar');

    const after = await detector.read(run, {
      backend: 'tri-jury-api', api_provider: 'gemini', api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-flash-latest', api_vision_mode: 'api_vision',
    });
    assert.equal(after.rows.length, 3);
    assert.equal(after.rows.filter((r) => !r.error).length, 3);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('HallusionBench routing bypasses checkReferences and allows v=0 samples', () => {
  for (const id of ['hallusionbench', 'lmms-lab-encoder/HallusionBench', 'rayguan/HallusionBench']) {
    assert.equal(isHallusionBench({ dataset: { id } }), true);
    const v0 = { ...sample('Is E=mc^2?', '1', { visual_input: 0 }), image_ref: null };
    assert.deepEqual(runPlan({ dataset: { id } }, v0), { mode: 'hallusion', tasks: ['hallusion'] });
    assert.equal(eligibleSample(v0, { dataset: { id } }), true);
  }
  assert.equal(isHallusionBench({ dataset: { id: 'mmhal' } }), false);
  assert.equal(isHallusionBench({ dataset: { id: 'pope' } }), false);
  assert.deepEqual(HALLUSION_BACKENDS.map((b) => b.id), ['single_sample', 'paired_audit']);
});

test('HallusionBench uses separate sidecars and metadata.hallusion_audit without touching MMHal', async () => {
  const root = await mkdtemp(join(tmpdir(), 'hb-detect-sidecars-'));
  try {
    const run = {
      run_id: 'hb-web-demo',
      source: 'worker',
      dataset: { id: 'hallusionbench' },
      model: { id: 'HuggingFaceTB/SmolVLM2-2.2B-Instruct', revision: 'rev1' },
      samples: [
        { ...sample('Is the text 42?', '0', { visual_input: 1, subcategory: 'ocr' }), sample_id: 's1', findings: [], image_ref: 'VS/ocr/1_1.png' },
        { ...sample('Is E=mc^2?', '1', { visual_input: 0, subcategory: 'ocr' }), sample_id: 's0', findings: [], image_ref: null },
      ],
    };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'hb-web-demo'));
    await writeFile(join(root, 'hb-web-demo', 'run-bundle.json'), bytes);
    const seen = [];
    const detector = createPilotDetector({
      root,
      invoke: async (args) => {
        seen.push(args);
        const backend = args[args.indexOf('--backend') + 1] || 'single_sample';
        const detId = backend === 'paired_audit' ? 'hallusion-detect-paired-v1' : 'hallusion-detect-single-v1';
        return JSON.stringify({
          detector_id: detId,
          model_id: run.model.id,
          model_revision: run.model.revision,
          hallusion_backend: backend,
          missing_inference_sample_ids: [],
          errors: [],
          run_summary: { detector_mode: backend, degraded_mode: false },
          rows: [
            {
              sample_id: 's1',
              error: null,
              audit: { detector_mode: backend, p_hallucination: 0.72, risk_band: 'high', v0_text_only: false },
              findings: [{ detector_id: detId, claim: 'High hallucination risk.', verdict: 'contradicted', evidence: 'p=0.72' }],
            },
            {
              sample_id: 's0',
              error: null,
              audit: { detector_mode: backend, p_hallucination: null, risk_band: 'excluded', v0_text_only: true },
              findings: [{ detector_id: detId, claim: 'v=0 preserved.', verdict: 'uncertain', evidence: 'v0_text_only=True' }],
            },
          ],
        });
      },
    });
    const fp = createHash('sha256').update(bytes).digest('hex');
    await detector.execute({ run, bytes, fingerprint: fp }, ['s1', 's0'], { backend: 'single_sample' });
    await detector.execute({ run, bytes, fingerprint: fp }, ['s1', 's0'], { backend: 'paired_audit' });

    assert.equal(seen[0][1], 'worker.detect_hallusion');
    const singleFile = JSON.parse(await readFile(join(root, 'hb-web-demo', 'd04-hallusion-detect-single-v1.json'), 'utf8'));
    const pairedFile = JSON.parse(await readFile(join(root, 'hb-web-demo', 'd04-hallusion-detect-paired-v1.json'), 'utf8'));
    assert.equal(singleFile.detector_id, 'hallusion-detect-single-v1');
    assert.equal(pairedFile.detector_id, 'hallusion-detect-paired-v1');

    const sidecars = await detector.listSidecars(run);
    assert.equal(sidecars.length, 2);

    const decorated = await detector.decorate(run);
    assert.equal(decorated.samples[0].metadata.hallusion_audit.p_hallucination, 0.72);
    assert.equal(decorated.samples[0].metadata.mmhal_audit, undefined);
    assert.equal(decorated.samples[1].metadata.hallusion_audit.v0_text_only, true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('hb-web-* disk runs work in STORAGE_MODE=fixture for /api/runs, /detect, and safe /image', async () => {
  const root = await mkdtemp(join(tmpdir(), 'hb-web-api-'));
  let pilot;
  let server;
  try {
    const runId = 'hb-web-test';
    const runDir = join(root, runId);
    const imgDir = join(runDir, 'images', 'VD', 'ocr');
    await mkdir(imgDir, { recursive: true });
    const tinyPng = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
      'base64',
    );
    await writeFile(join(imgDir, '1_0.png'), tinyPng);
    const bundle = {
      schema_version: '1.0',
      run_id: runId,
      source: 'worker',
      status: 'completed',
      progress: { requested: 3, outputs: 2 },
      benchmark: null,
      model: { id: 'HuggingFaceTB/SmolVLM2-2.2B-Instruct', label: 'SmolVLM2', revision: 'be92141c8d0ceb98596a923c308ac2bbb4a7c466' },
      dataset: { id: 'hallusionbench', label: 'HallusionBench', revision: 'sha256:test' },
      samples: [
        {
          sample_id: 'hb-VD-ocr-1-0-0-v1',
          question: 'Does the sign say OK?',
          image_ref: 'datasets/hallusionbench/images/VD/ocr/1_0.png',
          reference: '1',
          response: 'Yes',
          status: 'completed',
          evaluation: null,
          findings: [],
          metadata: { category: 'VD', subcategory: 'ocr', visual_input: 1, set_id: '1', pair_key: 'VD-ocr-1-0', figure_key: 'VD-ocr-1-0' },
        },
        {
          sample_id: 'hb-traversal',
          question: 'Traversal check?',
          image_ref: '../secret.png',
          reference: '1',
          response: 'Yes',
          status: 'completed',
          evaluation: null,
          findings: [],
          metadata: { category: 'VD', subcategory: 'ocr', visual_input: 1, set_id: '2', pair_key: 'VD-ocr-2-0', figure_key: 'VD-ocr-2-0' },
        },
        {
          sample_id: 'hb-failed-sample',
          question: 'Failed sample?',
          image_ref: 'datasets/hallusionbench/images/VD/ocr/1_0.png',
          reference: '1',
          response: null,
          status: 'failed',
          evaluation: null,
          findings: [],
          metadata: { category: 'VD', subcategory: 'ocr', visual_input: 1, set_id: '3', pair_key: 'VD-ocr-3-0', figure_key: 'VD-ocr-3-0' },
        },
      ],
    };
    bundle.status = 'failed';
    await writeFile(join(runDir, 'run-bundle.json'), JSON.stringify(bundle));
    const store = fixtureStore();
    pilot = await createLocalPilot(store, { VLM_ARTIFACT_ROOT: root });
    const app = createApp(store, pilot);
    server = app.listen(0, '127.0.0.1');
    await new Promise((r) => server.once('listening', r));
    const baseUrl = `http://127.0.0.1:${server.address().port}`;

    const runsRes = await fetch(`${baseUrl}/api/runs`);
    assert.equal(runsRes.status, 200);
    const runsBody = await runsRes.json();
    const hbSummary = runsBody.runs.find((r) => r.run_id === runId);
    assert.ok(hbSummary, 'hb-web-test must be auto-discovered in /api/runs');
    assert.equal(hbSummary.can_detect, true);
    assert.equal(hbSummary.architecture.group, 'hallusion');

    const getDetect = await fetch(`${baseUrl}/api/runs/${runId}/detect`);
    assert.equal(getDetect.status, 200);
    const detectMeta = await getDetect.json();
    assert.deepEqual(detectMeta.hallusion_backends.map((b) => b.id), ['single_sample', 'paired_audit']);

    const imgOk = await fetch(`${baseUrl}/api/runs/${runId}/samples/hb-VD-ocr-1-0-0-v1/image`);
    assert.equal(imgOk.status, 200);
    assert.match(imgOk.headers.get('content-type') || '', /^image\/png/);

    const imgBad = await fetch(`${baseUrl}/api/runs/${runId}/samples/hb-traversal/image`);
    assert.equal(imgBad.status, 404);

    const postFailed = await fetch(`${baseUrl}/api/runs/${runId}/detect`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ backend: 'single_sample', sample_ids: ['hb-failed-sample'] }),
    });
    assert.equal(postFailed.status, 409);

    const postDetect = await fetch(`${baseUrl}/api/runs/${runId}/detect`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ backend: 'single_sample', sample_ids: ['hb-VD-ocr-1-0-0-v1'] }),
    });
    assert.equal(postDetect.status, 201);
  } finally {
    if (server) await new Promise((r) => server.close(r));
    if (pilot) await pilot.close();
    await rm(root, { recursive: true, force: true });
  }
});

test('Data-Profile Auto-Router routes unseen datasets by data nature without relying on dataset ID', async () => {
  // 1. Unseen open-ended visual dataset -> auto-routed to Tri-Jury v1 with --tri-jury flag
  const openRun = {
    run_id: 'r-unseen-open',
    source: 'worker',
    dataset: { id: 'openbmb/AMBER-generative', label: 'AMBER Generative' },
    model: { id: 'smolvlm2', revision: 'rev1' },
    samples: [
      { ...sample('Describe the objects in the street scene.', null, { hub_protocol: 'inference' }), sample_id: 'hf-0000', image_ref: 'hub-images/hf-0000.png', response: 'There is a red car next to a bicycle.', findings: [] },
      { ...sample('What is the person holding?', 'An umbrella.', { hub_protocol: 'inference' }), sample_id: 'hf-0001', image_ref: 'hub-images/hf-0001.png', response: 'The person is holding a blue umbrella in the rain.', findings: [] },
    ],
  };
  const openProfile = detectDatasetProfile(openRun);
  assert.equal(openProfile.detector, 'tri-jury');
  assert.equal(openProfile.profile, 'open-ended-visual');
  assert.equal(openProfile.auto_detected, true);
  assert.equal(isMMHal(openRun), true);
  assert.equal(isHallusionBench(openRun), false);

  // 2. Unseen paired-image Yes/No illusion dataset -> auto-routed to HallusionBench Detector (0% GT)
  const pairedRun = {
    run_id: 'r-unseen-paired',
    source: 'worker',
    dataset: { id: 'customorg/MMVP-Contrast', label: 'MMVP Contrast' },
    model: { id: 'smolvlm2', revision: 'rev1' },
    samples: [
      { ...sample('Is the butterfly facing left?', 'yes', { pair_key: 'pair-01', hub_protocol: 'yes-no' }), sample_id: 'hf-0000', image_ref: 'hub-images/hf-0000.png', response: 'Yes.', findings: [] },
      { ...sample('Is the butterfly facing left?', 'no', { pair_key: 'pair-01', hub_protocol: 'yes-no' }), sample_id: 'hf-0001', image_ref: 'hub-images/hf-0001.png', response: 'Yes.', findings: [] },
    ],
  };
  const pairedProfile = detectDatasetProfile(pairedRun);
  assert.equal(pairedProfile.detector, 'hallusion');
  assert.equal(pairedProfile.profile, 'paired-binary-illusion');
  assert.equal(pairedProfile.auto_detected, true);
  assert.equal(isHallusionBench(pairedRun), true);
  assert.equal(isMMHal(pairedRun), false);

  // 3. Unseen single-image Yes/No with GT reference (POPE-like) -> tasks-v1 closed-binary
  const singleBinRun = {
    run_id: 'r-unseen-bin',
    source: 'worker',
    dataset: { id: 'customorg/Single-YN', label: 'Single YN' },
    samples: [
      { ...sample('Is there a dog in the image?', 'yes', { hub_protocol: 'yes-no' }), sample_id: 's1', image_ref: 'hub-images/hf-0000.png', response: 'Yes' },
      { ...sample('Is there a bus in the image?', 'no', { hub_protocol: 'yes-no' }), sample_id: 's2', image_ref: 'hub-images/hf-0001.png', response: 'No' },
    ],
  };
  assert.equal(detectDatasetProfile(singleBinRun).detector, 'tasks-v1');
  assert.equal(detectDatasetProfile(singleBinRun).profile, 'closed-binary');

  // 4. Unseen multiple-choice dataset -> tasks-v1 multiple-choice
  const mcqRun = {
    run_id: 'r-unseen-mcq',
    source: 'worker',
    dataset: { id: 'customorg/Science-MCQ', label: 'Science MCQ' },
    samples: [
      { ...sample('Which graph shows growth?', 'A', { options: ['Graph 1', 'Graph 2', 'Graph 3'] }), sample_id: 'm1', image_ref: 'hub-images/hf-0000.png', response: 'A' },
    ],
  };
  assert.equal(detectDatasetProfile(mcqRun).detector, 'tasks-v1');
  assert.equal(detectDatasetProfile(mcqRun).profile, 'multiple-choice');

  // 5. End-to-end pilot-detect passes --tri-jury for unseen open-ended dataset and worker.detect_hallusion for unseen paired dataset
  const root = await mkdtemp(join(tmpdir(), 'auto-route-'));
  try {
    const openBytes = Buffer.from(JSON.stringify(openRun));
    await mkdir(join(root, openRun.run_id));
    await writeFile(join(root, openRun.run_id, 'run-bundle.json'), openBytes);

    const pairedBytes = Buffer.from(JSON.stringify(pairedRun));
    await mkdir(join(root, pairedRun.run_id));
    await writeFile(join(root, pairedRun.run_id, 'run-bundle.json'), pairedBytes);

    const seenCalls = [];
    const detector = createPilotDetector({
      root,
      invoke: async (args) => {
        seenCalls.push(args);
        if (args[1] === 'worker.detect_hallusion') {
          return JSON.stringify({
            detector_id: 'hallusion-detect-paired-v1',
            model_id: 'smolvlm2',
            model_revision: 'rev1',
            hallusion_backend: 'paired_audit',
            missing_inference_sample_ids: [],
            run_summary: { detector_mode: 'paired_audit', degraded_mode: true },
            rows: [
              { sample_id: 'hf-0000', error: null, audit: { detector_mode: 'paired_audit', risk_band: 'excluded', degraded_mode: true }, findings: [{ detector_id: 'hallusion-detect-paired-v1', claim: 'D1 invariant', verdict: 'contradicted', evidence: 'Same Yes across pair' }] },
              { sample_id: 'hf-0001', error: null, audit: { detector_mode: 'paired_audit', risk_band: 'excluded', degraded_mode: true }, findings: [{ detector_id: 'hallusion-detect-paired-v1', claim: 'D1 invariant', verdict: 'contradicted', evidence: 'Same Yes across pair' }] },
            ],
          });
        }
        return JSON.stringify({
          detector_id: 'mmhal-tri-jury-v1',
          model_id: 'tri-jury',
          model_revision: 'rev',
          missing_inference_sample_ids: [],
          rows: [
            { sample_id: 'hf-0000', error: null, audit: { outcome: 'supported', jury: { route: 'agree_clean', final_flag: false, tiebreaker_invoked: false } }, findings: [{ detector_id: 'mmhal-tri-jury-v1', claim: '[scene] red car', verdict: 'supported', evidence: 'Visible' }] },
          ],
        });
      },
    });

    await detector.execute({ run: openRun, bytes: openBytes, fingerprint: createHash('sha256').update(openBytes).digest('hex') }, ['hf-0000']);
    assert.equal(seenCalls[0][1], 'worker.detect_mmhal');
    assert.ok(seenCalls[0].includes('--tri-jury'), 'Unseen open-ended dataset must pass --tri-jury to Python worker');
    const openSidecar = JSON.parse(await readFile(join(root, openRun.run_id, 'd04-mmhal-tri-jury-v1.json'), 'utf8'));
    assert.equal(openSidecar.detector_id, 'mmhal-tri-jury-v1');

    await detector.execute({ run: pairedRun, bytes: pairedBytes, fingerprint: createHash('sha256').update(pairedBytes).digest('hex') }, ['hf-0000', 'hf-0001'], { backend: 'paired_audit' });
    assert.equal(seenCalls[1][1], 'worker.detect_hallusion');
    const pairedSidecar = JSON.parse(await readFile(join(root, pairedRun.run_id, 'd04-hallusion-detect-paired-v1.json'), 'utf8'));
    assert.equal(pairedSidecar.detector_id, 'hallusion-detect-paired-v1');
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
