#!/usr/bin/env node
'use strict';
/**
 * Kept R3 · Reproducible Local Scale Benchmark (Zero API Keys, Zero External DB)
 *
 * Usage:
 *   npm run bench                           # default 20,000 turns (~3-6s on laptop)
 *   node scripts/bench_scale.js --turns=100000
 *   npm run bench:100k
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { KeptR3 } = require('../src');

function parseArgInt(flag, fallback) {
  for (const a of process.argv.slice(2)) {
    if (a.startsWith(flag + '=')) {
      const v = Number(a.slice(flag.length + 1));
      if (Number.isFinite(v) && v > 0) return Math.floor(v);
    }
  }
  return fallback;
}

// Deterministic xorshift32 PRNG for 100% reproducible synthetic benchmark runs
function makeRng(seed) {
  let x = (seed >>> 0) || 0x12345678;
  return () => {
    x ^= (x << 13) >>> 0;
    x ^= (x >>> 17) >>> 0;
    x ^= (x << 5) >>> 0;
    return (x >>> 0) / 0x100000000;
  };
}

function dirStats(rootDir) {
  let files = 0;
  let bytes = 0;
  function walk(d) {
    if (!fs.existsSync(d)) return;
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else {
        files++;
        bytes += fs.statSync(p).size;
      }
    }
  }
  walk(rootDir);
  return { files, bytes };
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

const TOTAL_TURNS = parseArgInt('--turns', 20000);
const BLOCK_SIZE = parseArgInt('--block-size', 200);
const rng = makeRng(20260401);

const TOPICS = [
  'checking calendar reminders and weekly sprint milestones',
  'discussing grocery shopping list, meal prep and kitchen cleanup',
  'reviewing commuting traffic routes and metro schedule updates',
  'debugging routine build warnings and linting configuration files',
  'planning weekend jogging pace, stretching and sleep schedule',
  'organizing desktop folders, browser bookmarks and email filters',
  'comparing cloud storage backups and router firmware notes',
  'brainstorming presentation slide layout and meeting agenda'
];

const VERBOSE_FILLER = [
  'Here is a structured step-by-step checklist you can review carefully before finalizing your plan. First, break the workflow into smaller verifiable milestones and confirm timing assumptions. Second, verify prerequisites and keep notes organized so future follow-ups stay fast and predictable. Third, review edge cases and leave buffer time for unexpected delays.',
  'Certainly! Let us walk through the key trade-offs in detail so you have a complete picture. In general, consistency matters more than one-off intensity, so tracking simple weekly metrics helps keep everything transparent without adding extra overhead to your routine.'
];

const NEEDLES = [
  { key: 'needle_camera_kyoto', entity: 'Hasselblad X2D', date: '2024-03-14', text: 'I purchased a Hasselblad X2D camera body in Kyoto for $8199 and paired it with a 55mm lens.', query: 'Where did I buy my Hasselblad X2D camera and how much was it?' },
  { key: 'needle_cat_yuzu', entity: 'Yuzu', date: '2024-05-22', text: 'We adopted a three-legged calico cat named Yuzu from the Harborview shelter.', query: 'Which shelter did we adopt our cat Yuzu from?' },
  { key: 'needle_flight_jl088', entity: 'JL088', date: '2024-07-09', text: 'Booked flight JL088 from Haneda to Sapporo departing at 07:45 with seat 14A.', query: 'What seat and departure time did I book for flight JL088?' },
  { key: 'needle_coffee_geisha', entity: 'Esmeralda Geisha', date: '2024-09-18', text: 'My favorite coffee bean of the year is washed Panama Esmeralda Geisha brewed at 92C.', query: 'What brew temperature do I use for Panama Esmeralda Geisha coffee?' },
  { key: 'needle_bike_brompton', entity: 'Brompton P-Line', date: '2024-11-03', text: 'Replaced the chainring on my titanium Brompton P-Line folding bicycle with a 54T ring.', query: 'What size chainring did I install on my Brompton P-Line?' },
  { key: 'needle_zh_tea', entity: '凤凰单丛', date: '2025-01-21', text: '潮州朋友寄来两罐蜜兰香凤凰单丛乌龙茶，我打算放在陶瓷茶叶罐里醒茶两周。', query: '潮州朋友寄来的凤凰单丛是什么香型？' },
  { key: 'needle_marathon_time', entity: 'Nagoya Marathon', date: '2025-03-09', text: 'Finished the Nagoya Marathon in 3 hours 41 minutes 18 seconds wearing Vaporfly Next% 3.', query: 'What was my finish time at the Nagoya Marathon?' },
  { key: 'needle_guitar_martin', entity: 'Martin OM-28', date: '2025-05-15', text: 'Had luthier Kenji lower the saddle on my Martin OM-28 acoustic guitar by 1.2mm.', query: 'Who adjusted the saddle on my Martin OM-28 guitar?' },
  { key: 'needle_allergy_walnut', entity: 'walnut allergy', date: '2025-07-27', text: 'Doctor confirmed a mild walnut allergy during my annual physical at St. Jude Clinic.', query: 'Which clinic confirmed my walnut allergy?' },
  { key: 'needle_server_nvme', entity: 'Sabrent Rocket 4TB', date: '2025-09-11', text: 'Installed a Sabrent Rocket 4TB NVMe SSD into slot M2_2 of my home workstation.', query: 'Which slot holds the Sabrent Rocket 4TB SSD?' },
  { key: 'needle_zh_book', entity: '长安的荔枝', date: '2025-11-04', text: '周末在苏州诚品书店买了一本马伯庸的《长安的荔枝》，坐窗边两小时读完了。', query: '我在哪个书店买的《长安的荔枝》？' },
  { key: 'needle_watch_grandseiko', entity: 'SBGA211 Snowflake', date: '2026-01-19', text: 'Picked up a Grand Seiko SBGA211 Snowflake spring drive watch for my 30th birthday.', query: 'Which Grand Seiko watch model did I get for my 30th birthday?' }
];

const benchDir = fs.mkdtempSync(path.join(os.tmpdir(), `kept-r3-bench-${TOTAL_TURNS}-`));
let mem = null;
let memReopen = null;

try {
  console.log(`\n=== Kept R3 Local Scale Benchmark (${TOTAL_TURNS.toLocaleString()} Asymmetric Turns, blockSize=${BLOCK_SIZE}) ===`);
  console.log(`Hardware: ${os.cpus()[0].model} | Node ${process.version} | Zero External DB / Zero API Keys\n`);

  const heapStartMb = process.memoryUsage().heapUsed / 1048576;
  mem = new KeptR3({ dataDir: benchDir, blockSize: BLOCK_SIZE });

  // Spread needles evenly across the entire archive
  const needleTurnIdx = new Map();
  for (let i = 0; i < NEEDLES.length; i++) {
    const pos = Math.floor(((i + 0.5) / NEEDLES.length) * TOTAL_TURNS);
    needleTurnIdx.set(pos % 2 === 0 ? pos : pos - 1, NEEDLES[i]);
  }

  const baseEpoch = Date.parse('2024-01-01T09:00:00Z');
  const spanMs = 25 * 30 * 86400000;
  const BATCH = 2000;
  const plantedFacts = [];

  const tIngest0 = process.hrtime.bigint();
  let peakHeapMb = heapStartMb;

  for (let start = 0; start < TOTAL_TURNS; start += BATCH) {
    const end = Math.min(TOTAL_TURNS, start + BATCH);
    const batch = [];
    for (let i = start; i < end; i++) {
      const needle = needleTurnIdx.get(i);
      const sessIdx = Math.floor(i / 20);
      const at = Math.floor(baseEpoch + (i / TOTAL_TURNS) * spanMs);
      if (needle) {
        const sid = `sess_needle_${needle.key}`;
        batch.push({
          id: needle.key,
          sessionId: sid,
          date: needle.date,
          role: 'user',
          text: needle.text,
          entities: [needle.entity]
        });
        plantedFacts.push({
          sessionId: sid,
          date: needle.date,
          fact: needle.text,
          entities: [needle.entity]
        });
      } else {
        const isUser = (i % 2 === 0);
        const topic = TOPICS[Math.floor(rng() * TOPICS.length)];
        const text = isUser
          ? `Turn #${i}: quick check on ${topic}.`
          : `Turn #${i}: ${VERBOSE_FILLER[i % VERBOSE_FILLER.length]} ${VERBOSE_FILLER[(i + 1) % VERBOSE_FILLER.length]} (ref=${topic}).`;
        batch.push({
          sessionId: `sess_${sessIdx}`,
          at,
          role: isUser ? 'user' : 'assistant',
          text
        });
      }
    }
    mem.addTurns(batch, { flush: false });
    const hNow = process.memoryUsage().heapUsed / 1048576;
    if (hNow > peakHeapMb) peakHeapMb = hNow;
  }
  mem.flush();
  mem.addFacts(plantedFacts);
  const ingestSec = Number(process.hrtime.bigint() - tIngest0) / 1e9;
  const afterIngestStats = mem.stats();
  const postStats = mem.store._postIndex ? mem.store._postIndex.stats() : null;
  mem.close();
  mem = null;

  const disk = dirStats(benchDir);
  const packFiles = fs.readdirSync(path.join(benchDir, 'blocks', 'packs')).length;

  // Cold reopen timing
  const tReopen0 = process.hrtime.bigint();
  memReopen = new KeptR3({ dataDir: benchDir, blockSize: BLOCK_SIZE });
  const reopenMs = Number(process.hrtime.bigint() - tReopen0) / 1e6;

  // Run all 12 needle queries and measure latency + Top-K recall + ARVB activation
  const latencies = [];
  let hitTop10 = 0;
  let hitTop18 = 0;
  let arvbTriggered = 0;

  for (const n of NEEDLES) {
    const tq0 = process.hrtime.bigint();
    const res = memReopen.retrieve(n.query, { limit: 18, budgetTokens: 2400, refDate: '2026-03-01' });
    const qMs = Number(process.hrtime.bigint() - tq0) / 1e6;
    latencies.push(qMs);
    const idx = res.hits.findIndex(h => h.id === n.key);
    if (idx >= 0 && idx < 10) hitTop10++;
    if (idx >= 0 && idx < 18) hitTop18++;
    if (res.packedTurns && res.packedTurns.arvb_active) arvbTriggered++;
  }
  latencies.sort((a, b) => a - b);

  const rs = memReopen.getRoleStats();
  console.log(`Ingest Throughput : ${Math.round(TOTAL_TURNS / ingestSec).toLocaleString()} turns/sec (${ingestSec.toFixed(2)}s for ${TOTAL_TURNS.toLocaleString()} turns)`);
  console.log(`Storage Footprint : ${disk.files} total files (${packFiles} monthly .pack containers), ${(disk.bytes / 1048576).toFixed(2)} MB on disk`);
  console.log(`Blocks & Postings : ${afterIngestStats.blocks} micro-blocks | ${postStats ? `${postStats.segments} segment(s), ~${postStats.est_fence_ram_kb} KB fence RAM` : 'postings disabled'}`);
  console.log(`Heap Footprint    : peak ${(peakHeapMb - heapStartMb).toFixed(1)} MB delta during ingest+compaction`);
  console.log(`Cold Reopen Time  : ${reopenMs.toFixed(2)} ms`);
  console.log(`Query Latency     : P50 = ${percentile(latencies, 50).toFixed(2)} ms | P95 = ${percentile(latencies, 95).toFixed(2)} ms | Max = ${latencies[latencies.length - 1].toFixed(2)} ms`);
  console.log(`Needle Recall     : Top-10 = ${hitTop10}/${NEEDLES.length} (${((hitTop10 / NEEDLES.length) * 100).toFixed(1)}%) | Top-18 = ${hitTop18}/${NEEDLES.length} (${((hitTop18 / NEEDLES.length) * 100).toFixed(1)}%)`);
  console.log(`Corpus Role Skew  : mu_user=${rs.muUser}c, mu_asst=${rs.muAsst}c, rho=${rs.rho}x | ARVB active on ${arvbTriggered}/${NEEDLES.length} queries\n`);
} finally {
  if (mem) mem.close();
  if (memReopen) memReopen.close();
  fs.rmSync(benchDir, { recursive: true, force: true });
}
