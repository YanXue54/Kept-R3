#!/usr/bin/env node
'use strict';
/**
 * Kept R3 · 30-Second Offline Quickstart Demo (Zero API Keys, Zero External DB)
 * Run: node examples/quickstart.js
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { KeptR3 } = require('../src');

const demoDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kept-r3-demo-'));
  let mem = null;
  try {
    mem = new KeptR3({ dataDir: demoDir, blockSize: 32 });

  // 1. Ingest asymmetric multi-session dialogue turns (short user facts + verbose assistant replies)
  mem.addTurns([
    {
      sessionId: 'sess-01',
      date: '2026-01-14',
      role: 'user',
      text: 'I bought a Sony A7IV camera body today for $2499 and a 35mm lens for $749.',
      entities: ['Sony A7IV']
    },
    {
      sessionId: 'sess-01',
      date: '2026-01-14',
      role: 'assistant',
      text: 'Congratulations on picking up the Sony A7IV! '.repeat(45) + 'Make sure you update its firmware to v3.0.'
    },
    {
      sessionId: 'sess-02',
      date: '2026-03-02',
      role: 'user',
      text: 'Took my Sony A7IV to Kyoto and shot 420 RAW photos in Arashiyama.',
      entities: ['Sony A7IV', 'Kyoto']
    },
    {
      sessionId: 'sess-03',
      date: '2026-04-18',
      role: 'user',
      text: 'I sold the 35mm lens and switched to a Sony 50mm f/1.4 GM on my Sony A7IV.',
      entities: ['Sony A7IV', 'Sony 50mm']
    }
  ], { flush: true });

  // 2. Index atomic facts & preferences into R3 Materialized Views
  mem.addFacts([
    { sessionId: 'sess-01', date: '2026-01-14', fact: 'Bought Sony A7IV camera body ($2499) and 35mm lens ($749).', entities: ['Sony A7IV'] },
    { sessionId: 'sess-02', date: '2026-03-02', fact: 'Shot 420 RAW photos in Kyoto with Sony A7IV.', entities: ['Sony A7IV', 'Kyoto'] },
    { sessionId: 'sess-03', date: '2026-04-18', fact: 'Switched Sony A7IV lens from 35mm to 50mm f/1.4 GM.', entities: ['Sony A7IV'] },
    { sessionId: 'sess-02', date: '2026-03-02', kind: 'preference', fact: 'Prefers dark roast pour-over coffee over sweet lattes.', entities: ['coffee'] }
  ]);

  // 3. Retrieve with 4-Key Paging + R3 Entity Timeline + ARVB Context Budgeting
  // (Paper Eq.1 gates ARVB at n_user>=8 & n_asst>=8; pass forceArvb:true here to showcase windowing on this 4-turn demo)
  const res = mem.retrieve('What is my full history with the Sony A7IV and how many days between buying it and the Kyoto trip?', {
    budgetTokens: 1200,
    refDate: '2026-05-01',
    forceArvb: true
  });

  console.log('=== Kept R3 Retrieval Stats ===');
  console.log(`Elapsed: ${res.elapsedMs} ms | Estimated Tokens: ${res.tokensEst} | Matched Entities:`, res.matchedEntities);
  console.log('\n=== Assembled Context (Ready for Any LLM) ===\n');
  console.log(res.context);

  // 4. R3 Pillar 3: Deterministic JS Program-Aided Arithmetic Verification
  const mockModelJson = JSON.stringify({
    op: 'sum',
    evidence_rows: [
      { date: '2026-01-14', item: 'Sony A7IV body', value: 2499 },
      { date: '2026-01-14', item: '35mm lens', value: 749 }
    ],
    computed_value: 3148, // intentional LLM arithmetic slip ($100 off)
    final_answer: 'You spent $3148 in total.'
  });
  const verified = mem.verifyAnswer(mockModelJson);
  console.log('\n=== R3 Program-Aided Verifier ===');
  console.log(verified);
  } finally {
    if (mem) mem.close();
    fs.rmSync(demoDir, { recursive: true, force: true });
  }
