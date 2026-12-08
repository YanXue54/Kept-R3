#!/usr/bin/env node
'use strict';
/**
 * Kept R3 · Full Offline Stack Regression Test Suite (Zero network, Zero paid APIs)
 */
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const R3 = require('../src');
const { KeptR3, packBudgetedTurns, computeCorpusRoleSkew, reconcileProgramAidedAnswer, core } = R3;

let passed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  [PASS] ${name}`);
  } catch (e) {
    console.error(`  [FAIL] ${name}:`, e && e.stack ? e.stack : e);
    process.exitCode = 1;
  }
}

console.log('Running Kept R3 Offline Stack Tests...\n');

// 1. Bilingual Tokenizer + Temporal Parsing
test('Bilingual ZH + EN tokenization & date extraction', () => {
  const toks = core.tokenize.tokenizeBilingual('我在2026-03-12买了Sony A7IV相机，去了京都旅行。');
  assert(toks.includes('ymd20260312'), 'should emit compact ISO date token');
  assert(toks.includes('soni') && toks.includes('a7iv'), 'should preserve stemmed English/alphanumeric tokens');
  assert(toks.some(t => t.includes('旅行') || t.includes('相机')), 'should preserve Chinese content terms');
});

// 2. End-to-End ShardedBlockStore + Disk Persistence + Cold Reopen
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-test-'));
try {
  test('ShardedBlockStore monthly .pack paging, 11-dim ranking & crash-safe reopen', () => {
    const mem1 = new KeptR3({ dataDir: tmpDir, blockSize: 32 });
    const batch = [];
    for (let i = 0; i < 40; i++) {
      batch.push({
        sessionId: `bg-${i}`,
        date: '2025-11-10',
        role: i % 2 === 0 ? 'user' : 'assistant',
        text: `Routine status update #${i}: checking weather and calendar tasks.`
      });
    }
    batch.push({
      sessionId: 'gold-1',
      date: '2026-01-14',
      role: 'user',
      text: 'I bought a Sony A7IV camera body for $2499 and a 35mm lens for $749.',
      entities: ['Sony A7IV']
    });
    batch.push({
      sessionId: 'gold-2',
      date: '2026-03-02',
      role: 'user',
      text: 'Brought my Sony A7IV to Kyoto and shot 420 RAW frames.',
      entities: ['Sony A7IV', 'Kyoto']
    });
    batch.push({
      sessionId: 'gold-zh',
      date: '2026-04-08',
      role: 'user',
      text: '我最喜欢的咖啡是手冲深烘耶加雪菲，不加糖。',
      entities: ['耶加雪菲']
    });
    mem1.addTurns(batch, { flush: true });
    mem1.addFacts([
      { sessionId: 'gold-1', date: '2026-01-14', fact: 'Bought Sony A7IV ($2499) and 35mm lens ($749).', entities: ['Sony A7IV'] },
      { sessionId: 'gold-2', date: '2026-03-02', fact: 'Shot 420 RAW frames in Kyoto with Sony A7IV.', entities: ['Sony A7IV', 'Kyoto'] },
      { sessionId: 'gold-zh', date: '2026-04-08', kind: 'preference', fact: '喜欢手冲深烘耶加雪菲咖啡，不加糖。', entities: ['耶加雪菲', '咖啡'] }
    ]);

    // Cold reopen from disk in a brand-new KeptR3 instance!
    const mem2 = new KeptR3({ dataDir: tmpDir, blockSize: 32 });
    const st = mem2.stats();
    assert(st.blocks >= 2, `expected >=2 sealed micro-blocks, got ${st.blocks}`);
    assert.strictEqual(st.factsIndexed, 3);
    assert.strictEqual(st.totalPreferences, 1);

    const r1 = mem2.retrieve('What is my history with the Sony A7IV camera?', { budgetTokens: 1500, refDate: '2026-05-01' });
    assert(r1.hits.length >= 1, 'should retrieve Sony A7IV turns');
    assert(r1.timelines.length >= 1, 'should materialize cross-session Entity Timeline for Sony A7IV');
    assert(r1.context.includes('Sony A7IV') && r1.context.includes('Kyoto'), 'context must include both cross-session facts');
    assert(!r1.context.includes('[object Object]'), 'assembled context must never serialize raw objects');

    const rTime = mem2.retrieve('How many days passed between buying my Sony A7IV and taking it to Kyoto?', { budgetTokens: 1500, refDate: '2026-05-01' });
    assert(rTime.calendarMath && rTime.calendarMath.includes('47'), 'compilePairwiseCalendarMath should precompute exact 47-day delta');

    const rPref = mem2.retrieve('周末给我推荐一杯咖啡吧', { budgetTokens: 1200, refDate: '2026-05-01' });
    assert(rPref.preferences.length >= 1, 'DomainPreferenceLedger should rescue bilingual food/coffee preference');
    assert(rPref.context.includes('耶加雪菲'), 'context should inject matching preference card');
    assert(!rPref.context.includes('[object Object]'), 'preference context must be clean text');
  });

  // 3. R3 Pillar 3: Program-Aided Verifier (count, sum, days_between)
  test('ProgramAidedVerifier reconciles LLM arithmetic errors (count / sum / days_between)', () => {
    const sumRes = reconcileProgramAidedAnswer(JSON.stringify({
      op: 'sum',
      evidence_rows: [
        { date: '2026-01-14', item: 'Camera', value: 2499 },
        { date: '2026-01-14', item: 'Lens', value: 749 }
      ],
      computed_value: 3148,
      final_answer: 'Total is $3148.'
    }));
    assert.strictEqual(sumRes.reconciled, true);
    assert.strictEqual(sumRes.jsVal, 3248);
    assert(sumRes.answer.includes('3248'));

    const cntRes = reconcileProgramAidedAnswer(JSON.stringify({
      op: 'count',
      evidence_rows: [
        { date: '2026-01-01', item: 'Gym visit' },
        { date: '2026-01-01', item: 'Gym visit' }, // duplicate row must deduplicate!
        { date: '2026-01-05', item: 'Gym visit' },
        { date: '2026-01-12', item: 'Gym visit' }
      ],
      computed_value: 4,
      final_answer: '4 times.'
    }));
    assert.strictEqual(cntRes.reconciled, true);
    assert.strictEqual(cntRes.jsVal, 3);

    const dayRes = reconcileProgramAidedAnswer(JSON.stringify({
      op: 'days_between',
      evidence_rows: [
        { date: '2026-01-14', item: 'Bought Sony A7IV' },
        { date: '2026-03-02', item: 'Kyoto trip' }
      ],
      computed_value: 40,
      final_answer: '40 days apart.'
    }));
    assert.strictEqual(dayRes.reconciled, true);
    assert.strictEqual(dayRes.jsVal, 47);
  });

  // 4. ARVB Role-Asymmetric Budgeting & Reverse-Skew Gate
  test('ARVB preserves short user facts under tight cap & bypasses reverse-skew logs', () => {
    const skewedSessions = [
      {
        date: '2026-02-01',
        score: 0.95,
        turns: [
          { role: 'user', text: 'My dog is named Mochi and he loves salmon treats.' },
          { role: 'assistant', text: 'Here is a comprehensive guide to canine nutrition and grooming. '.repeat(60) }
        ]
      }
    ];
    const skew = computeCorpusRoleSkew(skewedSessions);
    assert(skew.rho >= 2.0, `expected forward skew rho >=2.0, got ${skew.rho}`);
    const packed = packBudgetedTurns(skewedSessions, 'What is my dog name?', { maxTokens: 450 });
    assert(packed.text.includes('Mochi'), 'ARVB must protect short user fact from verbose assistant eviction');

    const reverseSkew = [
      {
        date: '2026-02-01',
        score: 0.9,
        turns: [
          { role: 'user', text: 'function parseAst(node) { return node.children.map(walk); }\n'.repeat(30) },
          { role: 'assistant', text: 'Fixed the null guard on line 14.' }
        ]
      }
    ];
    const rSkew = computeCorpusRoleSkew(reverseSkew);
    assert(rSkew.rho < 1.0, `code logs should register reverse skew rho < 1.0, got ${rSkew.rho}`);
  });

  // 5. Lightweight Vault + QuantizedSessionIndex (1-bit SWAR + Int8) sanity check
  test('Lightweight Vault & QuantizedSessionIndex operate cleanly with zero deps', () => {
    const vDir = path.join(tmpDir, 'vault-check');
    fs.mkdirSync(vDir, { recursive: true });
    const v = new R3.Vault(path.join(vDir, 'vault.jsonl'));
    v.add({ role: 'user', text: 'Remember my flight to Tokyo is JL088 on 2026-06-15.', at: Date.parse('2026-06-01T10:00:00Z') });
    assert(v.count() >= 1);

    const dim = 32;
    const idx = new R3.QuantizedSessionIndex(dim);
    const vecA = new Float32Array(dim); vecA[0] = 1; vecA[1] = 0.2;
    const vecB = new Float32Array(dim); vecB[2] = 1; vecB[3] = 0.2;
    const query = new Float32Array(dim); query[0] = 0.96; query[1] = 0.28;
    assert.strictEqual(idx.add('a', vecA, Date.now()), true);
    assert.strictEqual(idx.add('b', vecB, Date.now()), true);
    const top = idx.search(query, 1);
    assert.strictEqual(top.length, 1);
    assert.strictEqual(top[0].id, 'a');
  });
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

console.log(`\nALL TESTS COMPLETED: ${passed} passed, ${process.exitCode ? 1 : 0} failed.`);
