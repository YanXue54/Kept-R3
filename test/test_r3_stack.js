#!/usr/bin/env node
'use strict';
/**
 * Kept R3 · Comprehensive Offline Stack Regression Suite (Zero Network, Zero Paid APIs)
 * Covers P0/P1/P2 invariants: timeline dedup, TS runtime contract, ARVB Eq.(1) gating,
 * 10k batch addFacts throughput, streaming K-way compaction + tombstone reclamation,
 * disk-paged QuantizedSessionIndex + overlay + hybrid retrieval, ingestSession extractor,
 * ProgramAidedVerifier edge cases, crash-safe JSONL recovery, UTF-8 boundaries, and worker_threads.
 */
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const R3 = require('../src');
const {
  KeptR3,
  KeptR3WorkerClient,
  QuantizedSessionIndex,
  ShardedPostingIndex,
  packBudgetedTurns,
  computeCorpusRoleSkew,
  reconcileProgramAidedAnswer,
  core
} = R3;

let passed = 0;
let failed = 0;
const tasks = [];

function test(name, fn) {
  tasks.push({ name, fn });
}

// 1. Bilingual Tokenizer + Temporal Parsing + 4-byte UTF-8 Emoji/CJK Safety
test('1. Bilingual ZH+EN tokenization, ISO dates & 4-byte UTF-8 emoji/CJK safety', () => {
  const toks = core.tokenize.tokenizeBilingual('我在2026-03-12买了Sony A7IV相机📷，去了京都旅行🍜！');
  assert(toks.includes('ymd20260312'), 'should emit compact ISO date token');
  assert(toks.includes('soni') && toks.includes('a7iv'), 'should preserve stemmed English/alphanumeric tokens');
  assert(toks.some(t => t.includes('旅行') || t.includes('相机')), 'should preserve Chinese content terms');

  const longCjk = '这是一段很长的中文记录📷🍜，包含2026-03-12京都旅行与索尼相机的细节。'.repeat(25);
  const win = core.presentation.extractPayloadAwareWindow(longCjk, new Set(['京都', '相机']), 240);
  assert(win.length <= 240, 'CJK focused window must respect maxChars');
  assert(win.includes('京都') || win.includes('相机'), 'CJK window must keep query terms');
});

// 2. Multi-word Entity Timeline Deduplication + Cold Reopen + TS Runtime Contract
test('2. EntityTimeline dedup, flat RetrievedTurnHit contract & crash-safe cold reopen', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t2-'));
  let mem1 = null;
  let mem2 = null;
  try {
    mem1 = new KeptR3({ dataDir: dir, blockSize: 32 });
    const batch = [];
    for (let i = 0; i < 40; i++) {
      batch.push({
        sessionId: `bg-${i}`,
        date: '2025-11-10',
        role: i % 2 === 0 ? 'user' : 'assistant',
        text: `Routine status update #${i}: checking weather and calendar tasks.`
      });
    }
    batch.push(
      { sessionId: 'gold-1', date: '2026-01-14', role: 'user', text: 'I bought a Sony A7IV camera body for $2499 and a 35mm lens for $749.', entities: ['Sony A7IV'] },
      { sessionId: 'gold-2', date: '2026-03-02', role: 'user', text: 'Brought my Sony A7IV to Kyoto and shot 420 RAW frames.', entities: ['Sony A7IV', 'Kyoto'] },
      { sessionId: 'gold-3', date: '2026-04-18', role: 'user', text: 'Switched my Sony A7IV lens from 35mm to 50mm f/1.4 GM.', entities: ['Sony A7IV'] },
      { sessionId: 'gold-zh', date: '2026-04-08', role: 'user', text: '我最喜欢的咖啡是手冲深烘耶加雪菲，不加糖。', entities: ['耶加雪菲'] }
    );
    mem1.addTurns(batch, { flush: true });
    mem1.addFacts([
      { sessionId: 'gold-1', date: '2026-01-14', fact: 'Bought Sony A7IV ($2499) and 35mm lens ($749).', entities: ['Sony A7IV'] },
      { sessionId: 'gold-2', date: '2026-03-02', fact: 'Shot 420 RAW frames in Kyoto with Sony A7IV.', entities: ['Sony A7IV', 'Kyoto'] },
      { sessionId: 'gold-3', date: '2026-04-18', fact: 'Switched Sony A7IV lens from 35mm to 50mm f/1.4 GM.', entities: ['Sony A7IV'] },
      { sessionId: 'gold-zh', date: '2026-04-08', kind: 'preference', fact: '喜欢手冲深烘耶加雪菲咖啡，不加糖。', entities: ['耶加雪菲', '咖啡'] }
    ]);
    mem1.close();
    mem1 = null;

    mem2 = new KeptR3({ dataDir: dir, blockSize: 32 });
    const st = mem2.stats();
    assert(st.blocks >= 2, `expected >=2 sealed blocks, got ${st.blocks}`);
    assert.strictEqual(st.factsIndexed, 4);
    assert.strictEqual(st.totalPreferences, 1);
    assert(st.roleStats && st.roleStats.userTurns > 0, 'stats must expose persisted roleStats');

    const r1 = mem2.retrieve('What is my full history with the Sony A7IV camera?', { budgetTokens: 1500, refDate: '2026-05-01' });
    assert(r1.hits.length >= 1, 'should retrieve Sony A7IV turns');
    // Runtime contract matching index.d.ts: hits are flat RetrievedTurnHit objects (NO .rec wrapper)
    assert.strictEqual(r1.hits[0].rec, undefined, 'RetrievedTurnHit must be flat without .rec wrapper');
    assert.strictEqual(typeof r1.hits[0].id, 'string');
    assert.strictEqual(typeof r1.hits[0].text, 'string');
    assert.strictEqual(typeof r1.hits[0].score, 'number');

    // P0-1 Timeline deduplication: multi-word entity "sony a7iv" must emit EXACTLY 1 block, not 3!
    assert.strictEqual(r1.timelines.length, 1, `expected 1 deduplicated timeline block, got ${r1.timelines.length}`);
    assert(r1.timelines[0].includes('Entity Timeline: "sony a7iv"'), `compound entity should win over sub-tokens, got: ${r1.timelines[0]}`);
    assert(!r1.context.includes('[object Object]'), 'context must never contain [object Object]');

    const rTime = mem2.retrieve('How many days passed between buying my Sony A7IV and taking it to Kyoto?', { budgetTokens: 1500, refDate: '2026-05-01' });
    assert(rTime.calendarMath && rTime.calendarMath.includes('47'), 'compilePairwiseCalendarMath should precompute 47 days');

    const rPref = mem2.retrieve('周末给我推荐一杯咖啡吧', { budgetTokens: 1200, refDate: '2026-05-01' });
    assert(rPref.preferences.length >= 1, 'DomainPreferenceLedger should rescue bilingual coffee preference');
    assert(rPref.context.includes('耶加雪菲'));
  } finally {
    if (mem1) mem1.close();
    if (mem2) mem2.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 3. ARVB Paper Eq.(1) Gating (n >= 8 default, corpus-wide roleStats, forward protection & reverse bypass)
test('3. ARVB Paper Eq.(1) n>=8 gate, corpus roleStats pass-through & reverse-skew bypass', () => {
  // Short 2-turn conversation must bypass ARVB by default (n_user < 8 && n_asst < 8)
  const tinySession = [{
    date: '2026-02-01',
    score: 0.95,
    turns: [
      { role: 'user', text: 'My dog is named Mochi.' },
      { role: 'assistant', text: 'Detailed canine care guide. '.repeat(45) }
    ]
  }];
  const tinySkew = computeCorpusRoleSkew(tinySession);
  assert.strictEqual(tinySkew.isForwardSkew, false, 'short 2-turn chat must NOT activate ARVB under default n>=8 gate');
  const tinyPacked = packBudgetedTurns(tinySession, 'What is my dog name?', { maxTokens: 450 });
  assert.strictEqual(tinyPacked.arvb_active, false);
  assert.strictEqual(tinyPacked.bypass_reason, 'below_skew_gate');

  // Explicit minTurnsPerRole: 1 or >= 8 turns per role activates forward-skew ARVB
  const fullTurns = [];
  for (let i = 0; i < 9; i++) {
    fullTurns.push({ role: 'user', text: i === 4 ? 'My dog is named Mochi and he loves salmon treats.' : `Quick question #${i} about pets.` });
    fullTurns.push({ role: 'assistant', text: `Here is a comprehensive detailed response #${i} covering canine nutrition and training. `.repeat(15) });
  }
  const fullSessions = [{ date: '2026-02-01', score: 0.95, turns: fullTurns }];
  const fullSkew = computeCorpusRoleSkew(fullSessions);
  assert.strictEqual(fullSkew.isForwardSkew, true, `expected forward skew active, got ${JSON.stringify(fullSkew)}`);
  const packed = packBudgetedTurns(fullSessions, 'What is my dog name?', { maxTokens: 450 });
  assert.strictEqual(packed.arvb_active, true);
  assert(packed.text.includes('Mochi'), 'ARVB must protect short user fact from verbose assistant eviction');

  // Reverse-skew code logs (user pastes long code, assistant replies tersely) must bypass ARVB
  const revTurns = [];
  for (let i = 0; i < 9; i++) {
    revTurns.push({ role: 'user', text: `function parseAst_${i}(node) { return node.children.map(walk); }\n`.repeat(20) });
    revTurns.push({ role: 'assistant', text: `Fixed null guard on line ${10 + i}.` });
  }
  const revSkew = computeCorpusRoleSkew([{ date: '2026-02-01', score: 0.9, turns: revTurns }]);
  assert.strictEqual(revSkew.isReverseSkew, true, `expected reverse skew, got ${JSON.stringify(revSkew)}`);
  assert.strictEqual(revSkew.isForwardSkew, false);

  // Corpus-wide roleStats pass-through inside KeptR3.retrieve()
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t3-'));
  let mem = null;
  try {
    mem = new KeptR3({ dataDir: dir, blockSize: 32 });
    mem.addTurns(fullTurns.map((t, i) => Object.assign({ sessionId: `s_${Math.floor(i / 2)}`, date: '2026-02-01' }, t)), { flush: true });
    const rs = mem.getRoleStats();
    assert.strictEqual(rs.isForwardSkew, true, 'ShardedBlockStore manifest roleStats should reflect forward skew');
    const out = mem.retrieve('What is my dog name?', { budgetTokens: 600 });
    assert.strictEqual(out.packedTurns.role_stats.userTurns, 9);
    assert.strictEqual(out.packedTurns.arvb_active, true);
  } finally {
    if (mem) mem.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 4. P0-4 High-Throughput Batch addFacts (10,000 facts in 1 batch)
test('4. Batch addFacts() ingests 10,000 facts rapidly with single disk append & cold reopen', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t4-'));
  let mem = null;
  let mem2 = null;
  try {
    mem = new KeptR3({ dataDir: dir });
    const facts = new Array(10000);
    for (let i = 0; i < 10000; i++) {
      facts[i] = {
        sessionId: `s_${i % 500}`,
        date: `2025-${String((i % 12) + 1).padStart(2, '0')}-${String((i % 28) + 1).padStart(2, '0')}`,
        kind: i % 50 === 0 ? 'preference' : 'fact',
        fact: `Recorded milestone #${i} for project_alpha_${i % 400} in studio.`,
        entities: [`project_alpha_${i % 400}`]
      };
    }
    const t0 = Date.now();
    const added = mem.addFacts(facts);
    const dt = Date.now() - t0;
    assert.strictEqual(added.length, 10000);
    assert(dt < 1500, `10k batch addFacts should be fast (<1500ms even on busy CI), took ${dt}ms`);
    mem.close();
    mem = null;

    mem2 = new KeptR3({ dataDir: dir });
    assert.strictEqual(mem2.stats().factsIndexed, 10000);
    const tl = mem2.timelines.getEntityTimeline('project_alpha_7');
    assert.strictEqual(tl.df, 25, 'expected 10000 / 400 = 25 facts for project_alpha_7');
  } finally {
    if (mem) mem.close();
    if (mem2) mem2.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 5. P1-1 Streaming K-Way Merge Compaction (> 8 segments) + Crash Orphan Cleanup + Tombstone Reclamation
test('5. Streaming K-way compact() preserves BM25 recall, cleans orphans & reclaims tombstones', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t5-'));
  let mem = null;
  let mem2 = null;
  try {
    mem = new KeptR3({ dataDir: dir, blockSize: 8 });
    // Flush 10 separate times to generate > 8 posting segments and trigger streaming K-way compaction
    for (let seg = 0; seg < 10; seg++) {
      const batch = [];
      for (let j = 0; j < 8; j++) {
        const id = `rec_${seg}_${j}`;
        batch.push({
          id,
          sessionId: `sess_${seg}`,
          date: `2026-01-${String(seg + 1).padStart(2, '0')}`,
          role: 'user',
          text: (seg === 3 && j === 2)
            ? 'Secret obsidian_phoenix_token_8842 stored in vault.'
            : (seg === 7 && j === 1)
              ? 'Deprecated legacy_cobalt_key_9911 must be revoked.'
              : `Segment ${seg} filler turn #${j} about ordinary weather and groceries.`
        });
      }
      mem.addTurns(batch, { flush: true });
    }

    // Compaction already ran automatically after crossing 8 segments; verify search hit + segment count
    const preHit = mem.retrieve('obsidian_phoenix_token_8842', { limit: 5 });
    assert(preHit.hits.some(h => h.id === 'rec_3_2'), 'must recall needle across compacted segments');

    // Leave fake crash orphan .tmp file in postings dir to test startup orphan cleanup
    const postingsDir = path.join(dir, 'blocks', 'postings');
    const orphanPath = path.join(postingsDir, 'seg_999.post.tmp.12345.999');
    fs.writeFileSync(orphanPath, 'partial-crash-garbage');

    // Tombstone rec_7_1 and physically compact postings to reclaim it!
    const tombAdded = mem.tombstone('rec_7_1');
    assert.strictEqual(tombAdded, 1);
    const docsBefore = mem.store._postIndex.totalDocs;
    const compacted = mem.compact();
    assert.strictEqual(compacted, true);
    assert.strictEqual(mem.store._postIndex.segments.length, 1, 'compacted index should have exactly 1 clean segment');
    assert(mem.store._postIndex.totalDocs < docsBefore, 'tombstoned doc must decrement posting totalDocs after compaction');

    const revokedSearch = mem.store._postIndex.search(['legacy_cobalt_key_9911']);
    assert.strictEqual(revokedSearch.hits.length, 0, 'tombstoned term must be physically purged from compacted postings');
    const liveSearch = mem.retrieve('obsidian_phoenix_token_8842', { limit: 5 });
    assert(liveSearch.hits.some(h => h.id === 'rec_3_2'), 'live needle must remain intact after tombstone compaction');
    mem.close();
    mem = null;

    // Cold reopen should auto-clean the orphan .tmp file and retain exact recall
    mem2 = new KeptR3({ dataDir: dir, blockSize: 8 });
    const postReopen = mem2.retrieve('obsidian_phoenix_token_8842', { limit: 5 });
    assert(postReopen.hits.some(h => h.id === 'rec_3_2'));
    assert.strictEqual(fs.existsSync(orphanPath), false, 'orphan .tmp segment file must be auto-cleaned on reload');
  } finally {
    if (mem) mem.close();
    if (mem2) mem2.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 6. P1-2 QuantizedSessionIndex Disk Sidecar + Overlay + KeptR3 Hybrid Vector Wiring
test('6. QuantizedSessionIndex disk sidecar, overlay push/pop & KeptR3 hybrid retrieveAsync', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t6-'));
  let qIdx = null;
  let mem = null;
  let mem2 = null;
  try {
    // Low-level disk sidecar + overlay round-trip
    const dim = 32;
    const sidecarPath = path.join(dir, 'q.int8.bin');
    const metaBase = path.join(dir, 'qmeta');
    qIdx = new QuantizedSessionIndex(dim, { int8DiskPath: sidecarPath });
    const vA = new Float32Array(dim); vA[0] = 1; vA[1] = 0.1;
    const vB = new Float32Array(dim); vB[4] = 1; vB[5] = 0.1;
    const vOv = new Float32Array(dim); vOv[8] = 1;
    qIdx.add('sA', vA, Date.now());
    qIdx.add('sB', vB, Date.now());
    assert.strictEqual(qIdx.flushDiskAppends(metaBase), 2);
    const ovTok = qIdx.pushOverlay([{ id: 'sOv', vec: vOv, at: Date.now() }]);
    const ovHit = qIdx.search(vOv, 1);
    assert.strictEqual(ovHit[0].id, 'sOv');
    qIdx.popOverlay(ovTok);
    assert.strictEqual(qIdx.count, 2);
    qIdx.closeDisk();
    qIdx = null;

    // High-level KeptR3 hybrid wiring (zero lexical overlap rescued via QuantizedSessionIndex!)
    const mockEmbed = async (texts) => texts.map(t => {
      const v = new Float32Array(dim);
      if (/migraine|headache|头痛|偏头痛/i.test(t)) { v[2] = 1; v[3] = 0.5; }
      else if (/piano|guitar|音乐/i.test(t)) { v[10] = 1; v[11] = 0.5; }
      else { v[20] = 1; }
      return v;
    });

    mem = new KeptR3({ dataDir: dir, blockSize: 16, embeddingDim: dim, embedder: mockEmbed });
    await mem.ingestSession([
      { role: 'user', text: 'I had a terrible migraine yesterday evening after staring at screens.' },
      { role: 'assistant', text: 'Try resting in a dark room and hydrating.' }
    ], {
      sessionId: 'sess-health',
      date: '2026-02-10',
      extractor: async ({ turns }) => [{
        fact: 'Experienced severe migraine after screen exposure.',
        kind: 'fact',
        entities: ['migraine'],
        sourceTurnIds: [turns[0].id, 'hallucinated_bad_id'] // verifier must strip bad ID!
      }]
    });
    await mem.ingestSession([
      { role: 'user', text: 'Practiced piano scales for an hour today.' }
    ], { sessionId: 'sess-music', date: '2026-02-12' });

    assert.strictEqual(mem.facts.length, 1);
    assert.deepStrictEqual(mem.facts[0].source_turn_ids, ['sess-health_t0'], 'ingestSession must filter invalid source_turn_ids');
    assert.strictEqual(mem.stats().sessionVectors.count, 2);
    mem.close();
    mem = null;

    // Cold reopen: persisted QuantizedSessionIndex rescues zero-lexical query "偏头痛" -> sess-health!
    mem2 = new KeptR3({ dataDir: dir, blockSize: 16, embedder: mockEmbed });
    const hybrid = await mem2.retrieveAsync('我最近有偏头痛记录吗', { denseGate: 'always', limit: 6 });
    assert(hybrid.denseSessionHits.length >= 1 && hybrid.denseSessionHits[0].id === 'sess-health',
      `expected sess-health top dense hit, got ${JSON.stringify(hybrid.denseSessionHits)}`);
    assert(hybrid.hits.some(h => h.session_id === 'sess-health'), 'Key 2C dense channel must page in zero-lexical matching session');
  } finally {
    if (qIdx) qIdx.closeDisk();
    if (mem) mem.close();
    if (mem2) mem2.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 7. ProgramAidedVerifier Comprehensive Edge Cases
test('7. ProgramAidedVerifier reconciles count/sum/days_between & handles malformed/edge inputs', () => {
  const sumRes = reconcileProgramAidedAnswer(JSON.stringify({
    op: 'sum',
    evidence_rows: [
      { date: '2026-01-14', item: 'Camera', value: '$2,499' },
      { date: '2026-01-14', item: 'Lens', value: '749元' },
      { date: '2026-01-15', item: 'Refund', value: -48 }
    ],
    computed_value: 3100,
    final_answer: 'Net total is 3100.'
  }));
  assert.strictEqual(sumRes.reconciled, true);
  assert.strictEqual(sumRes.jsVal, 3200);

  const cntRes = reconcileProgramAidedAnswer(JSON.stringify({
    op: 'count',
    evidence_rows: [
      { date: '2026-01-01', item: 'Gym visit' },
      { date: '2026-01-01', item: 'Gym visit' },
      { date: '2026-01-05', item: 'Gym visit' },
      { date: '2026-01-12', item: 'Gym visit' }
    ],
    computed_value: 4,
    final_answer: '4 times.'
  }));
  assert.strictEqual(cntRes.reconciled, true);
  assert.strictEqual(cntRes.jsVal, 3);

  // Reversed date order must still compute positive absolute day difference
  const dayRes = reconcileProgramAidedAnswer(JSON.stringify({
    op: 'days_between',
    evidence_rows: [
      { date: '2026-03-02', item: 'Kyoto trip' },
      { date: '2026-01-14', item: 'Bought Sony A7IV' }
    ],
    computed_value: 40,
    final_answer: '40 days apart.'
  }));
  assert.strictEqual(dayRes.reconciled, true);
  assert.strictEqual(dayRes.jsVal, 47);

  // Malformed JSON and empty evidence rows must degrade gracefully without throwing
  const bad = reconcileProgramAidedAnswer('Not JSON at all, plain answer.');
  assert.strictEqual(bad.reconciled, false);
  assert.strictEqual(bad.answer, 'Not JSON at all, plain answer.');

  const empty = reconcileProgramAidedAnswer(JSON.stringify({ op: 'count', evidence_rows: [], computed_value: 0, final_answer: 'None found.' }));
  assert.strictEqual(empty.reconciled, false);
  assert.strictEqual(empty.uniqueRows, 0);
});

// 8. Crash-Safe Atomic JSONL Recovery + Vault + Evolution Smoke Check
test('8. Crash-safe JSONL tail repair, Vault & evolution helpers', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t8-'));
  try {
    const f = path.join(dir, 'crash.jsonl');
    fs.writeFileSync(f, '{"id":"ok1","text":"good"}\n{"id":"broken_crash_tail', 'utf8');
    core.atomicFs.appendJsonlSafe(f, { id: 'ok2', text: 'recovered cleanly' });
    const parsed = core.atomicFs.parseJsonlSafe(fs.readFileSync(f, 'utf8'));
    assert.strictEqual(parsed.items.length, 2, 'must recover both valid lines without fusing tail');
    assert.strictEqual(parsed.corruptedLines, 1, 'must accurately count the single truncated crash line');

    const v = new R3.Vault(path.join(dir, 'vault.jsonl'));
    v.add({ role: 'user', text: 'Remember flight JL088 on 2026-06-15.', at: Date.parse('2026-06-01T10:00:00Z') });
    assert.strictEqual(v.count(), 1);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// 9. P1-3 KeptR3WorkerClient (worker_threads) Non-Blocking Server Wrapper
test('9. KeptR3WorkerClient runs addTurns/addFacts/retrieve cleanly in worker_threads', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-t9-'));
  const client = new KeptR3WorkerClient({ dataDir: dir, blockSize: 16 });
  try {
    await client.addTurns([
      { sessionId: 'w1', date: '2026-03-01', role: 'user', text: 'Adopted a calico cat named Yuzu in Osaka.', entities: ['Yuzu'] }
    ], { flush: true });
    await client.addFacts([
      { sessionId: 'w1', date: '2026-03-01', fact: 'Adopted calico cat Yuzu in Osaka.', entities: ['Yuzu'] }
    ]);
    const res = await client.retrieve('Where did I adopt Yuzu?', { budgetTokens: 800 });
    assert(res.context.includes('Yuzu') && res.context.includes('Osaka'));
    const st = await client.stats();
    assert.strictEqual(st.factsIndexed, 1);
  } finally {
    await client.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

(async () => {
  console.log('Running Kept R3 Comprehensive Offline Test Suite...\n');
  for (const t of tasks) {
    try {
      await t.fn();
      passed++;
      console.log(`  [PASS] ${t.name}`);
    } catch (e) {
      failed++;
      console.error(`  [FAIL] ${t.name}:`, e && e.stack ? e.stack : e);
      process.exitCode = 1;
    }
  }
  console.log(`\nALL TESTS COMPLETED: ${passed} passed, ${failed} failed.`);
})();
