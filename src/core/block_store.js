'use strict';
/**
 * Kept R2 · M4 Hippocampal 2D Dynamic Micro-Block + Zone Map Demand-Paging Engine
 * (Zero npm dependencies; pure Node.js byte-offset SSD paging + 256B Bloom + 1-bit Multi-Centroid + Salience Gravity)
 *
 * Designed to scale local personal memory from 1 MB to 10-50 GB on consumer 16 GB laptops while:
 *   1) Keeping RAM strictly bounded via LRU block paging + < 2 MB Zone Map headers
 *   2) Preventing Windows NTFS small-file storms via physical monthly `.pack` containers + logical micro-blocks
 *   3) Preventing Scale Collapse (semantic crowding) via Salience Gravity W(S, E, C, Rel, I) + Multi-Centroid pruning
 *   4) Solving zero-timestamp, zero-entity fuzzy queries via 4 parallel unlock keys:
 *        Hot Salience Core -> Entity->Block Inverted Index -> (Bloom U Multi-Centroid 1-bit) Zone Map -> Fallback Expansion
 *   5) Honoring P0-03 (never physically deleting raw history; tombstone masks suppress revoked/superseded records)
 *      and cognitive Reconsolidation (awakening a cold memory boosts its consolidation C and floats it upward).
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { tokenizeBilingual, formatDateTag, parseTemporalRange, annotateRelativeDates } = require('./tokenize');
const { writeJsonAtomic } = require('./atomic_fs');
const EVOL = require('./evolution');
const { ShardedPostingIndex } = require('./shard_postings');

// ---------------- Fast 32-bit Hashing, 256-Byte Bloom Filter & 1-bit Bit-Packed Signatures ----------------

const BLOOM_BYTES = 256;
const BLOOM_BITS = BLOOM_BYTES * 8; // Default 2048 bits for compact blocks; adaptive sizing scales up to 4096 B on verbose blocks

function _fnv1a32(str, seed) {
  let h = (seed === undefined ? 0x811c9dc5 : seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function bloomCreate(bytes) {
  const b = Math.max(256, Math.min(8192, Number(bytes) || BLOOM_BYTES));
  return new Uint8Array(b);
}

/**
 * Textbook Bloom filter sizing (Bloom 1970): ~9.6 bits/token with k=3 hashes yields < 2% false-positive rate
 * even on verbose multi-turn AI-assistant blocks (3,000-4,000 unique tokens -> 4 KB vs saturated 98% FP at 256 B).
 */
function pickAdaptiveBloomBytes(uniqueCount, maxBytes) {
  const cap = Math.max(256, Math.min(8192, Number(maxBytes) || 4096));
  const neededBytes = Math.ceil((Math.max(1, Number(uniqueCount) || 0) * 9.6) / 8);
  const tiers = [256, 512, 1024, 2048, 4096, 8192];
  for (let i = 0; i < tiers.length; i++) {
    if (tiers[i] >= neededBytes && tiers[i] <= cap) return tiers[i];
  }
  return cap;
}

function bloomAdd(buf, token) {
  if (!buf || !buf.length || !token) return;
  const bits = buf.length << 3;
  const h1 = _fnv1a32(token, 0x811c9dc5);
  const h2 = _fnv1a32(token, 0x9e3779b9) | 1;
  for (let k = 0; k < 3; k++) {
    const bit = ((h1 + Math.imul(k, h2)) >>> 0) % bits;
    buf[bit >>> 3] |= (1 << (bit & 7));
  }
}

function bloomHas(buf, token) {
  if (!buf || !buf.length || !token) return false;
  const bits = buf.length << 3;
  const h1 = _fnv1a32(token, 0x811c9dc5);
  const h2 = _fnv1a32(token, 0x9e3779b9) | 1;
  for (let k = 0; k < 3; k++) {
    const bit = ((h1 + Math.imul(k, h2)) >>> 0) % bits;
    if ((buf[bit >>> 3] & (1 << (bit & 7))) === 0) return false;
  }
  return true;
}

function bloomToBase64(buf) {
  return Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength).toString('base64');
}

function bloomFromBase64(b64) {
  if (!b64) return bloomCreate();
  const raw = Buffer.from(String(b64), 'base64');
  const len = raw.length >= 256 ? raw.length : BLOOM_BYTES;
  const out = new Uint8Array(len);
  out.set(raw.subarray(0, Math.min(len, raw.length)));
  return out;
}

const _QUICK_ENT_STOP = /^(?:The|This|That|There|Then|These|Those|When|What|Where|Which|Who|Why|How|Yes|Yeah|Sure|Okay|Hello|User|Assistant|Here|Also|Just|Some|Many|Most|Very|With|From|Into|Your|Have|Will|Would|Could|Should|Please|Thanks|Thank|Great|Good|Really|Actually|However|Therefore|Because|Before|After|During|While|Since|About|Well|First|Second|Third|Finally|Remember|Note|Example|Step)$/i;

function extractQuickEntities(text, maxEnts) {
  const cap = Math.max(2, Number(maxEnts) || 6);
  const s = String(text || '');
  if (!s) return [];
  const ents = [];
  const capM = s.match(/\b[A-Z][a-zA-Z0-9_-]{2,24}\b/g) || [];
  for (let i = 0; i < capM.length && ents.length < cap; i++) {
    const m = capM[i];
    if (!_QUICK_ENT_STOP.test(m) && !ents.includes(m)) ents.push(m);
  }
  const qM = s.match(/[「『《“"]([^」』》”"\s]{2,16})[」』》”"]/g) || [];
  for (let i = 0; i < qM.length && ents.length < cap; i++) {
    const cleanQ = qM[i].slice(1, -1).trim();
    if (cleanQ.length >= 2 && !ents.includes(cleanQ)) ents.push(cleanQ);
  }
  return ents;
}

// Fast 32-bit POPCNT (SWAR)
function popcnt32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/**
 * 1-bit Binary Quantization:
 *   - Given a float vector (e.g. 1024-dim BGE-M3), packs signs into ceil(dim/32) Uint32 words (32x smaller!).
 *   - When no float vector is provided (¥0 offline mode), computes a deterministic 128-bit SimHash (4 Uint32)
 *     from bilingual tokens so multi-centroid semantic routing works 100% locally.
 */
function quantizeVector1Bit(floatVec) {
  const n = floatVec ? floatVec.length : 0;
  if (!n) return new Uint32Array(0);
  const words = new Uint32Array((n + 31) >>> 5);
  for (let i = 0; i < n; i++) {
    if (floatVec[i] >= 0) words[i >>> 5] |= (1 << (i & 31));
  }
  return words;
}

function simHash128(tokens) {
  const acc = new Int32Array(128);
  const arr = Array.isArray(tokens) ? tokens : tokenizeBilingual(String(tokens || ''));
  for (let i = 0; i < arr.length; i++) {
    const tk = arr[i];
    if (!tk) continue;
    const h1 = _fnv1a32(tk, 0x811c9dc5);
    const h2 = _fnv1a32(tk, 0x9e3779b9);
    const h3 = _fnv1a32(tk, 0x85ebca6b);
    const h4 = _fnv1a32(tk, 0xc2b2ae35);
    const hs = [h1, h2, h3, h4];
    for (let w = 0; w < 4; w++) {
      const v = hs[w];
      const base = w << 5;
      for (let b = 0; b < 32; b++) {
        acc[base + b] += ((v >>> b) & 1) ? 1 : -1;
      }
    }
  }
  const out = new Uint32Array(4);
  for (let i = 0; i < 128; i++) {
    if (acc[i] >= 0) out[i >>> 5] |= (1 << (i & 31));
  }
  return out;
}

function binaryCosineSim(a, b) {
  if (!a || !b || !a.length || a.length !== b.length) return 0;
  const totalBits = a.length * 32;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff += popcnt32((a[i] ^ b[i]) >>> 0);
  }
  // Maps Hamming agreement [0.5, 1.0] -> [0, 1] (and <0.5 -> negative)
  return 1 - (2 * diff) / totalBits;
}

function u32ToBase64(u32) {
  return Buffer.from(u32.buffer, u32.byteOffset, u32.byteLength).toString('base64');
}

function u32FromBase64(b64) {
  if (!b64) return new Uint32Array(0);
  const raw = Buffer.from(String(b64), 'base64');
  const len = raw.length >>> 2;
  const out = new Uint32Array(len);
  for (let i = 0; i < len; i++) out[i] = raw.readUInt32LE(i * 4);
  return out;
}

/**
 * Computes 3-5 sub-topic 1-bit binary centroids per micro-block via ultra-fast greedy medoid/bucket clustering,
 * preventing single-centroid blurring when one month covers mixed topics (e.g. food + work + emotions).
 */
function buildMultiCentroids(sigs, maxHeads) {
  const k = Math.max(1, Math.min(5, Number(maxHeads) || 4));
  if (!sigs.length) return [];
  const wordLen = sigs[0].length;
  if (!wordLen) return [];
  const heads = [sigs[0]];
  // Greedy farthest-first seeding (exact 1-bit k-centers in O(N*k), < 0.2ms for 300 records)
  while (heads.length < k && heads.length < sigs.length) {
    let bestIdx = -1;
    let bestMinDist = -1;
    for (let i = 0; i < sigs.length; i++) {
      let minD = Infinity;
      for (let h = 0; h < heads.length; h++) {
        const sim = binaryCosineSim(sigs[i], heads[h]);
        const d = 1 - sim;
        if (d < minD) minD = d;
      }
      if (minD > bestMinDist) { bestMinDist = minD; bestIdx = i; }
    }
    if (bestIdx < 0 || bestMinDist < 0.18) break;
    heads.push(sigs[bestIdx]);
  }
  // 1-pass majority-vote centroid refinement per cluster
  const bits = wordLen * 32;
  const sums = heads.map(() => new Int32Array(bits));
  const counts = new Int32Array(heads.length);
  for (let i = 0; i < sigs.length; i++) {
    let bestH = 0, bestSim = -2;
    for (let h = 0; h < heads.length; h++) {
      const sim = binaryCosineSim(sigs[i], heads[h]);
      if (sim > bestSim) { bestSim = sim; bestH = h; }
    }
    counts[bestH]++;
    const acc = sums[bestH];
    const sig = sigs[i];
    for (let w = 0; w < wordLen; w++) {
      const v = sig[w];
      const base = w << 5;
      for (let b = 0; b < 32; b++) acc[base + b] += ((v >>> b) & 1) ? 1 : -1;
    }
  }
  const out = [];
  for (let h = 0; h < heads.length; h++) {
    if (counts[h] === 0) continue;
    const c = new Uint32Array(wordLen);
    const acc = sums[h];
    for (let bit = 0; bit < bits; bit++) {
      if (acc[bit] >= 0) c[bit >>> 5] |= (1 << (bit & 31));
    }
    out.push(c);
  }
  return out;
}

// ---------------- Cognitive Salience Gravity W(S, E, C, Rel, I) ----------------

function inferDomainQuick(text) {
  const s = String(text || '').toLowerCase();
  if (/(restaurant|cafe|coffee|food|dinner|lunch|ramen|hotpot|eat|dish|recipe|吃|店|餐厅|火锅|拉面|美食|咖啡|奶茶|外卖|好吃|做饭)/.test(s)) return 'food_dining';
  if (/(job|work|office|boss|project|salary|meeting|deadline|code|bug|deploy|工作|项目|加班|老板|面试|工资|代码)/.test(s)) return 'work_finance';
  if (/(trip|travel|flight|hotel|kyoto|tokyo|park|city|move|moved|旅游|旅行|机票|酒店|民宿|搬家|去玩)/.test(s)) return 'travel_places';
  if (/(yoga|gym|run|hospital|doctor|sick|fever|sleep|allergy|过敏|医院|生病|发烧|健身|跑步|体检|失眠)/.test(s)) return 'health_fitness';
  if (/(mom|dad|sister|brother|friend|girlfriend|boyfriend|wife|husband|pet|cat|dog|妈妈|爸爸|朋友|家人|对象|猫|狗|生日|纪念日)/.test(s)) return 'relationships';
  if (/(book|movie|music|game|concert|guitar|piano|书|电影|音乐|游戏|演唱会|吉他)/.test(s)) return 'hobbies_media';
  return 'general';
}

/**
 * Unified Cognitive Salience Gravity W(m, t):
 * Bridges original manuscript F3 (S, E, C, I, trauma, relation) with objective benchmark salience.
 *   W(m, t) = Mask_tombstone * D(t; E, C) * (1 + 1.2*S + 1.4*|E| + 0.55*log1p(C) + 0.9*Rel + trauma*0.8)
 */
function computeSalienceGravity(rec, nowMs, opts) {
  opts = opts || {};
  if (!rec || rec.tombstoned || rec.status === 'retracted') return 0;
  const now = Number(nowMs) || Date.now();
  const at = Number(rec.at) || now;
  const ageDays = Math.max(0, (now - at) / 86400000);

  const S = Math.max(0, Math.min(1, Number(rec.S != null ? rec.S : (rec.kind === 'preference' ? 0.72 : 0.35))));
  const E = Math.max(0, Math.min(1, Math.abs(Number(rec.E != null ? rec.E : 0.15))));
  const C = Math.max(0, Number(rec.recallCount != null ? rec.recallCount : (rec.C || 0)));
  const Rel = Math.max(0, Math.min(1, Number(rec.relWeight != null ? rec.relWeight : 0.2)));
  const trauma = rec.trauma ? 1 : 0;

  // Power-law retention modulated by Emotion E & Consolidation C (never hits absolute 0!)
  const baseHalfLifeDays = Number(opts.halfLifeDays) || 30;
  const effectiveTau = (baseHalfLifeDays / 3) * (1 + 2.5 * E + 1.8 * Math.log1p(C) + 3.0 * trauma);
  const decay = Math.pow(1 + ageDays / Math.max(1, effectiveTau), -0.35);

  const intrinsic = 1.0 + 1.2 * S + 1.4 * E + 0.55 * Math.log1p(C) + 0.9 * Rel + 0.8 * trauma;
  return Number((decay * intrinsic).toFixed(4));
}

// ---------------- Dynamic Memory Governor (Desktop / Multi-App / Mobile Adaptive RAM Control) ----------------

/**
 * Dynamically regulates in-memory LRU block count, LRU byte ceiling, and Hot Core capacity
 * based on live OS free RAM, free-memory ratio, and process RSS (< 0.01 ms per check).
 * Ensures the engine breathes smoothly alongside heavy desktop apps AND stays < 20-30 MB on mobile.
 */
class DynamicMemoryGovernor {
  constructor(opts) {
    opts = opts || {};
    this.enabled = opts.dynamicMemory !== false;
    this.mobileMode = Boolean(opts.mobileMode);
    this.probeFn = typeof opts.memProbe === 'function' ? opts.memProbe : null;
    this.checkIntervalMs = opts.memCheckIntervalMs != null ? Math.max(0, Number(opts.memCheckIntervalMs)) : 3000;
    // Respect user-supplied ceilings as upper bounds when in abundant tier
    this.baseMaxBlocks = Math.max(1, Number(opts.maxCachedBlocks) || 24);
    this.baseMaxHot = Math.max(16, Number(opts.maxHotItems) || 256);
    this.baseMaxBytes = Math.max(256 * 1024, Number(opts.maxCacheBytes) || (16 * 1024 * 1024));
    this.maxRssMB = Number(opts.maxRssMB) || (this.mobileMode ? 64 : 384);
    this._lastCheckAt = 0;
    this.state = {
      tier: this.mobileMode ? 'minimal' : 'abundant',
      capBlocks: this.mobileMode ? 1 : this.baseMaxBlocks,
      capBytes: this.mobileMode ? 512 * 1024 : this.baseMaxBytes,
      capHotItems: this.mobileMode ? Math.min(64, this.baseMaxHot) : this.baseMaxHot,
      freeMemMB: 0,
      totalMemMB: 0,
      rssMB: 0,
      freeRatio: 1
    };
  }

  sample() {
    if (this.probeFn) {
      const p = this.probeFn() || {};
      const total = Math.max(256, Number(p.totalMemMB) || 8192);
      const free = Math.max(0, Number(p.freeMemMB != null ? p.freeMemMB : 4096));
      const rss = Math.max(1, Number(p.rssMB) || 64);
      return { freeMemMB: free, totalMemMB: total, rssMB: rss, freeRatio: free / total };
    }
    const total = Math.max(256, os.totalmem() / 1048576);
    const free = Math.max(0, os.freemem() / 1048576);
    const rss = Math.max(1, process.memoryUsage().rss / 1048576);
    return {
      freeMemMB: Math.round(free),
      totalMemMB: Math.round(total),
      rssMB: Math.round(rss),
      freeRatio: Number((free / total).toFixed(3))
    };
  }

  evaluate(force) {
    const now = Date.now();
    if (!force && this._lastCheckAt > 0 && (now - this._lastCheckAt) < this.checkIntervalMs) {
      return this.state;
    }
    this._lastCheckAt = now;
    const s = this.sample();
    if (!this.enabled) {
      this.state = Object.assign({
        tier: 'fixed',
        capBlocks: this.baseMaxBlocks,
        capBytes: this.baseMaxBytes,
        capHotItems: this.baseMaxHot
      }, s);
      return this.state;
    }

    let tier = 'abundant';
    if (this.mobileMode || s.freeMemMB < 512 || (s.freeMemMB < 1024 && s.freeRatio < 0.05) || s.rssMB >= this.maxRssMB) {
      tier = 'minimal';
    } else if (s.freeMemMB < 2048 || s.freeRatio < 0.15 || s.rssMB >= this.maxRssMB * 0.70) {
      tier = 'throttled';
    }

    let capBlocks = this.baseMaxBlocks;
    let capBytes = this.baseMaxBytes;
    let capHotItems = this.baseMaxHot;
    let capVaultHot = 4000;
    let capVecBytes = 16 * 1024 * 1024;
    let capTexBytes = 48 * 1024 * 1024;
    let capSigOverlay = 20000;
    if (tier === 'throttled') {
      capBlocks = Math.min(this.baseMaxBlocks, 6);
      capBytes = Math.min(this.baseMaxBytes, 4 * 1024 * 1024);
      capHotItems = Math.min(this.baseMaxHot, 128);
      capVaultHot = 800;
      capVecBytes = 4 * 1024 * 1024;
      capTexBytes = 16 * 1024 * 1024;
      capSigOverlay = 4000;
    } else if (tier === 'minimal') {
      capBlocks = 1;
      capBytes = Math.min(this.baseMaxBytes, 512 * 1024);
      capHotItems = Math.min(this.baseMaxHot, 64);
      capVaultHot = 200;
      capVecBytes = 0; // Zero-RAM disk-streaming vector scan!
      capTexBytes = 0; // Release texture RAM immediately!
      capSigOverlay = 1000;
    }

    this.state = Object.assign({
      tier, capBlocks, capBytes, capHotItems,
      capVaultHot, capVecBytes, capTexBytes, capSigOverlay
    }, s);
    return this.state;
  }
}

// ---------------- Sharded Micro-Block Paging Store ----------------

class ShardedBlockStore {
  constructor(baseDir, opts) {
    opts = opts || {};
    this.baseDir = path.resolve(baseDir);
    this.packsDir = path.join(this.baseDir, 'packs');
    this.manifestFile = path.join(this.baseDir, 'zonemap.json');
    this.blockSize = Math.max(32, Math.min(1000, Number(opts.blockSize) || 200));
    this.governor = new DynamicMemoryGovernor(opts);
    this.maxCachedBlocks = this.governor.baseMaxBlocks;
    this.maxHotItems = this.governor.baseMaxHot;
    this.maxCentroids = Math.max(1, Math.min(5, Number(opts.maxCentroids) || 4));
    this.adaptiveBloom = opts.adaptiveBloom !== false;
    this.maxBloomBytes = Math.max(256, Math.min(8192, Number(opts.maxBloomBytes) || 4096));
    this.usePostingIndex = opts.usePostingIndex !== false;
    this.preserveChronology = opts.preserveChronology !== false;
    this._postIndex = new ShardedPostingIndex(path.join(this.baseDir, 'postings'));

    // RAM-resident Zone Map (lightweight ~1.2 KB/block)
    this.blocks = [];             // Array of block metadata headers
    this.blockById = new Map();   // blockId -> header
    this.entityToBlocks = new Map(); // canonicalEntity -> Set<blockId>
    this.sessionToBlocks = new Map(); // session_id -> Set<blockIdx> (O(1) dense session -> micro-block paging!)
    this.hotCore = new Map();     // rec.id -> lightweight hot copy + gravity
    this.reconOverlay = new Map(); // rec.id -> mutable M5 emotional reconsolidation overlay (P0-03: never modifies .pack)
    this.sigOverlay = new Map();   // rec.id -> live 1-bit quantized external embedding signature (from VectorStore hook)
    this.tombstoneIds = new Set();

    // Write-side active buffers keyed by `${month}::${domain}`
    this._buffers = new Map();
    this._nextSeq = 1;

    // Strict byte-and-count bounded LRU Block Cache: blockId -> { recs, bytes }
    this._lru = new Map();
    this._lruBytes = 0;
    this._packFdPool = new Map(); // packPath -> fd (bounded read-only FD pool, max 16)
    this._roleStats = { userTurns: 0, asstTurns: 0, userCappedChars: 0, asstCappedChars: 0 };
    this._loaded = false;
    this._stats = { diskReads: 0, cacheHits: 0, hotHits: 0, queries: 0, evictions: 0 };
  }

  _getPackReadFd(packPath) {
    let fd = this._packFdPool.get(packPath);
    if (fd != null) {
      this._packFdPool.delete(packPath);
      this._packFdPool.set(packPath, fd);
      return fd;
    }
    while (this._packFdPool.size >= 16) {
      const oldest = this._packFdPool.keys().next().value;
      const oldFd = this._packFdPool.get(oldest);
      this._packFdPool.delete(oldest);
      try { fs.closeSync(oldFd); } catch (_) {}
    }
    fd = fs.openSync(packPath, 'r');
    this._packFdPool.set(packPath, fd);
    return fd;
  }

  _invalidatePackFd(packPath) {
    const fd = this._packFdPool.get(packPath);
    if (fd != null) {
      this._packFdPool.delete(packPath);
      try { fs.closeSync(fd); } catch (_) {}
    }
  }

  /**
   * Closes all cached read-only `.pack` and posting-segment file descriptors cleanly.
   */
  close() {
    for (const fd of this._packFdPool.values()) {
      try { fs.closeSync(fd); } catch (_) {}
    }
    this._packFdPool.clear();
    if (this._postIndex && typeof this._postIndex.close === 'function') {
      this._postIndex.close();
    }
  }

  /**
   * Returns corpus-wide speaker length-skew stats matching ARVB Paper Eq. (1) / Algorithm 1
   * (`n_user >= 8 && n_asst >= 8 && mu_asst >= 550 && rho >= 2.0`), using per-turn 4000-char
   * capping so a single giant pasted log cannot distort corpus role means.
   */
  getRoleStats(opts) {
    this._ensureLoaded();
    opts = opts || {};
    const minRho = opts.minRho != null ? Number(opts.minRho) : 2.0;
    const minAsstMean = opts.minAsstMean != null ? Number(opts.minAsstMean) : 550;
    const minTurnsPerRole = opts.minTurnsPerRole != null ? Math.max(1, Number(opts.minTurnsPerRole)) : 8;
    const rs = this._roleStats;
    const muUser = rs.userTurns > 0 ? (rs.userCappedChars / rs.userTurns) : 0;
    const muAsst = rs.asstTurns > 0 ? (rs.asstCappedChars / rs.asstTurns) : 0;
    const rho = muUser > 0 ? (muAsst / muUser) : 0;
    const hasEnough = rs.userTurns >= minTurnsPerRole && rs.asstTurns >= minTurnsPerRole;
    return {
      muUser: Number(muUser.toFixed(1)),
      muAsst: Number(muAsst.toFixed(1)),
      rho: Number(rho.toFixed(3)),
      userTurns: rs.userTurns,
      asstTurns: rs.asstTurns,
      minTurnsPerRole,
      isForwardSkew: hasEnough && rho >= minRho && muAsst >= minAsstMean,
      isReverseSkew: hasEnough && rho > 0 && rho < 1.0
    };
  }

  /**
   * Compacts posting segments with physical tombstone reclamation (removes tombstoned records
   * from compacted BM25 segments and updates live N / df statistics).
   */
  compactPostings() {
    this._ensureLoaded();
    if (!this.usePostingIndex || !this._postIndex) return false;
    let dropKeys = null;
    if (this.tombstoneIds.size > 0) {
      dropKeys = new Set();
      for (let bi = 0; bi < this.blocks.length; bi++) {
        const hdr = this.blocks[bi];
        const recs = this._readBlockPaged(hdr);
        for (let li = 0; li < recs.length; li++) {
          if (recs[li] && this.tombstoneIds.has(recs[li].id)) {
            dropKeys.add((hdr.blockIdx != null ? hdr.blockIdx : bi) * 65536 + li);
          }
        }
      }
    }
    return this._postIndex.compact({ dropKeys });
  }

  /**
   * Re-evaluates OS/process memory pressure and immediately sheds excess cached blocks & cold Hot Core tail.
   */
  rebalanceMemory(force) {
    const g = this.governor.evaluate(force !== false);
    this.maxCachedBlocks = g.capBlocks;
    this.maxHotItems = g.capHotItems;
    let evictedBlocks = 0;
    while (this._lru.size > g.capBlocks || (this._lru.size > 1 && this._lruBytes > g.capBytes)) {
      const oldestKey = this._lru.keys().next().value;
      const entry = this._lru.get(oldestKey);
      this._lru.delete(oldestKey);
      if (entry) this._lruBytes = Math.max(0, this._lruBytes - (entry.bytes || 0));
      evictedBlocks++;
      this._stats.evictions++;
    }
    let trimmedHot = 0;
    if (this.hotCore.size > g.capHotItems) {
      const sorted = Array.from(this.hotCore.values()).sort((a, b) => b.gravity - a.gravity || b.at - a.at);
      trimmedHot = this.hotCore.size - g.capHotItems;
      this.hotCore = new Map(sorted.slice(0, g.capHotItems).map(x => [x.id, x]));
    }
    let trimmedSigs = 0;
    const sigCap = g.capSigOverlay != null ? g.capSigOverlay : 20000;
    while (this.sigOverlay.size > sigCap) {
      const oldest = this.sigOverlay.keys().next().value;
      this.sigOverlay.delete(oldest);
      trimmedSigs++;
    }
    return Object.assign({}, g, { evictedBlocks, trimmedHot, trimmedSigs });
  }

  /**
   * Actively releases cold LRU blocks down to `keepCount` (used automatically after queries in `minimal`/mobile tier).
   */
  evictColdBlocks(keepCount) {
    const keep = Math.max(0, Number(keepCount) || 0);
    let evicted = 0;
    while (this._lru.size > keep) {
      const oldestKey = this._lru.keys().next().value;
      const entry = this._lru.get(oldestKey);
      this._lru.delete(oldestKey);
      if (entry) this._lruBytes = Math.max(0, this._lruBytes - (entry.bytes || 0));
      evicted++;
      this._stats.evictions++;
    }
    return evicted;
  }

  _ensureLoaded() {
    if (this._loaded) return;
    this._loaded = true;
    try {
      if (!fs.existsSync(this.manifestFile)) return;
      const raw = JSON.parse(fs.readFileSync(this.manifestFile, 'utf8'));
      if (!raw || typeof raw !== 'object') return;
      this._nextSeq = Number(raw.nextSeq) || 1;
      if (raw.roleStats && typeof raw.roleStats === 'object') {
        this._roleStats = {
          userTurns: Number(raw.roleStats.userTurns) || 0,
          asstTurns: Number(raw.roleStats.asstTurns) || 0,
          userCappedChars: Number(raw.roleStats.userCappedChars) || 0,
          asstCappedChars: Number(raw.roleStats.asstCappedChars) || 0
        };
      }
      if (Array.isArray(raw.tombstoneIds)) {
        for (const id of raw.tombstoneIds) if (id) this.tombstoneIds.add(String(id));
      }
      if (Array.isArray(raw.blocks)) {
        for (const b of raw.blocks) {
          if (!b || !b.blockId) continue;
          const hdr = Object.assign({}, b, {
            blockIdx: b.blockIdx != null ? Number(b.blockIdx) : this.blocks.length,
            _bloom: bloomFromBase64(b.bloomB64),
            _centroids: Array.isArray(b.centroidsB64) ? b.centroidsB64.map(u32FromBase64) : []
          });
          this.blocks.push(hdr);
          this.blockById.set(hdr.blockId, hdr);
          if (Array.isArray(hdr.topEntities)) {
            for (const ent of hdr.topEntities) this._addEntityBlock(ent, hdr.blockId);
          }
          if (Array.isArray(hdr.sessionIds)) {
            for (const sid of hdr.sessionIds) this._addSessionBlock(sid, hdr.blockIdx);
          }
        }
      }
      if (this.usePostingIndex) this._postIndex._ensureLoaded();
      if (Array.isArray(raw.hotCore)) {
        for (const h of raw.hotCore) {
          if (h && h.id && !this.tombstoneIds.has(h.id)) this.hotCore.set(h.id, h);
        }
      }
      if (raw.reconOverlay && typeof raw.reconOverlay === 'object') {
        for (const [rid, ov] of Object.entries(raw.reconOverlay)) {
          if (rid && ov && !this.tombstoneIds.has(rid)) this.reconOverlay.set(rid, ov);
        }
      }
      if (raw.sigOverlay && typeof raw.sigOverlay === 'object') {
        for (const [rid, sb] of Object.entries(raw.sigOverlay)) {
          if (rid && typeof sb === 'string' && !this.tombstoneIds.has(rid)) this.sigOverlay.set(rid, sb);
        }
      }
    } catch (e) {}
  }

  /**
   * Live VectorStore -> BlockStore bridge: quantizes newly computed external Float32 embeddings (e.g. BGE-M3)
   * into 1-bit signatures and attaches them to active buffers, Hot Core, and persistent sigOverlay (P0-03: .pack untouched).
   */
  attachVectorSignature(recordId, vec, opts) {
    this._ensureLoaded();
    const id = String(recordId || '').trim();
    if (!id || !vec || !vec.length || this.tombstoneIds.has(id)) return false;
    const sigB64 = u32ToBase64(quantizeVector1Bit(vec));
    this.sigOverlay.set(id, sigB64);
    if (this.sigOverlay.size > 20000) {
      const oldest = this.sigOverlay.keys().next().value;
      this.sigOverlay.delete(oldest);
    }
    const hc = this.hotCore.get(id);
    if (hc) { hc.sigB64 = sigB64; delete hc._sig; }
    for (const buf of this._buffers.values()) {
      const hit = buf.find(x => x && x.id === id);
      if (hit) { hit.sigB64 = sigB64; delete hit._sig; break; }
    }
    if (opts && opts.persist) { try { this.saveManifest(); } catch (_) {} }
    return true;
  }

  /**
   * Knowledge Graph -> BlockStore fusion: maps LLM-extracted canonical entities from QuadMemory onto the exact
   * blocks containing `sourceIds` so Key 2 (Entity -> BlockID) benefits from consolidated entities at ¥0 cost.
   */
  linkEntitiesToRecordIds(recordIds, entities) {
    this._ensureLoaded();
    const ids = Array.isArray(recordIds) ? recordIds.map(x => String(x || '').trim()).filter(Boolean) : [];
    const ents = Array.isArray(entities) ? entities.map(x => String(x || '').trim().toLowerCase()).filter(x => x.length >= 2) : [];
    if (!ids.length || !ents.length) return 0;
    const idSet = new Set(ids);
    let linked = 0;
    for (const b of this.blocks) {
      const entry = this._lru.get(b.blockId);
      const recs = entry ? entry.recs : null;
      if (recs && recs.some(r => r && idSet.has(r.id))) {
        for (const e of ents) {
          this._addEntityBlock(e, b.blockId);
          if (Array.isArray(b.topEntities) && !b.topEntities.includes(e) && b.topEntities.length < 32) {
            b.topEntities.push(e);
          }
          linked++;
        }
      }
    }
    for (const id of idSet) {
      const hc = this.hotCore.get(id);
      if (hc && hc.blockId) {
        for (const e of ents) { this._addEntityBlock(e, hc.blockId); linked++; }
      }
    }
    return linked;
  }

  /**
   * Cold-record O(log B) lookup by ID (with immediate chronological neighbors) so Vault can safely drop cold
   * records from RAM while QuadMemory / expandTurnPair / ultra.js remain 100% lossless across 200k+ records.
   */
  findById(id, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const targetId = String(id || '').trim();
    if (!targetId) return null;
    if (!opts.includeTombstoned && this.tombstoneIds.has(targetId)) return null;

    const enrich = (rec) => {
      if (!rec) return null;
      const ov = this.reconOverlay.get(rec.id);
      const sb = !rec.sigB64 ? this.sigOverlay.get(rec.id) : null;
      if (!ov && !sb) return rec;
      const copy = Object.assign({}, rec, ov || {});
      if (sb) copy.sigB64 = sb;
      return copy;
    };

    // 1) Active unsealed RAM buffers
    for (const buf of this._buffers.values()) {
      for (let i = 0; i < buf.length; i++) {
        if (buf[i] && buf[i].id === targetId) {
          return {
            rec: enrich(buf[i]),
            prevRec: i > 0 ? enrich(buf[i - 1]) : null,
            nextRec: i + 1 < buf.length ? enrich(buf[i + 1]) : null
          };
        }
      }
    }
    // 2) Already-cached LRU blocks first (0 disk I/O)
    for (const entry of this._lru.values()) {
      const recs = entry && entry.recs;
      if (!recs) continue;
      for (let i = 0; i < recs.length; i++) {
        if (recs[i] && recs[i].id === targetId) {
          return {
            rec: enrich(recs[i]),
            prevRec: i > 0 ? enrich(recs[i - 1]) : null,
            nextRec: i + 1 < recs.length ? enrich(recs[i + 1]) : null
          };
        }
      }
    }
    // 3) Targeted SSD block scan: if `opts.at` is supplied, inspect ONLY blocks overlapping that timestamp; else Hot Core or newest-first blocks
    const atHint = Number(opts.at) || 0;
    const hc = this.hotCore.get(targetId);
    if (hc && hc.blockId && this.blockById.has(hc.blockId)) {
      const recs = this._readBlockPaged(this.blockById.get(hc.blockId));
      for (let i = 0; i < recs.length; i++) {
        if (recs[i] && recs[i].id === targetId) {
          return {
            rec: enrich(recs[i]),
            prevRec: i > 0 ? enrich(recs[i - 1]) : null,
            nextRec: i + 1 < recs.length ? enrich(recs[i + 1]) : null
          };
        }
      }
    }
    const candBlocks = atHint > 0
      ? this.blocks.filter(b => b.minAt <= atHint && b.maxAt >= atHint)
      : this.blocks.slice().reverse();
    const maxScan = atHint > 0 ? candBlocks.length : Math.min(candBlocks.length, 32);
    for (let bi = 0; bi < maxScan; bi++) {
      const recs = this._readBlockPaged(candBlocks[bi]);
      for (let i = 0; i < recs.length; i++) {
        if (recs[i] && recs[i].id === targetId) {
          return {
            rec: enrich(recs[i]),
            prevRec: i > 0 ? enrich(recs[i - 1]) : null,
            nextRec: i + 1 < recs.length ? enrich(recs[i + 1]) : null
          };
        }
      }
    }
    return hc ? { rec: enrich(hc), prevRec: null, nextRec: null } : null;
  }

  /**
   * Date-scoped cold session reader (YYYY-MM-DD or YYYY-MM): pages ONLY blocks whose [minAt, maxAt] overlaps the date.
   */
  readSessionByDate(datePrefix, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const target = String(datePrefix || '').trim();
    if (!/^\d{4}-\d{2}(?:-\d{2})?$/.test(target)) return [];
    const startMs = Date.parse(target.length === 10 ? (target + 'T00:00:00Z') : (target + '-01T00:00:00Z'));
    const endMs = target.length === 10
      ? Date.parse(target + 'T23:59:59.999Z')
      : Date.parse(target + '-31T23:59:59.999Z');
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    const out = [];
    const seen = new Set();
    const consider = (r) => {
      if (!r || !r.id || !r.text || seen.has(r.id)) return;
      if (!opts.includeTombstoned && this.tombstoneIds.has(r.id)) return;
      const rDate = r.date || formatDateTag(r.at);
      if (!rDate || !rDate.startsWith(target)) return;
      if (beforeAt && Number(r.at || 0) >= beforeAt) return;
      if (since && Number(r.at || 0) < since) return;
      seen.add(r.id);
      out.push(r);
    };
    for (const buf of this._buffers.values()) {
      for (let i = 0; i < buf.length; i++) consider(buf[i]);
    }
    for (const b of this.blocks) {
      if (Number.isFinite(startMs) && b.maxAt < startMs - 86400000) continue;
      if (Number.isFinite(endMs) && b.minAt > endMs + 86400000) continue;
      const recs = this._readBlockPaged(b);
      for (let i = 0; i < recs.length; i++) consider(recs[i]);
    }
    out.sort((a, b) => (Number(a.at) || 0) - (Number(b.at) || 0));
    return out;
  }

  _addEntityBlock(ent, blockId) {
    const k = String(ent || '').trim().toLowerCase();
    if (k.length < 2) return;
    let s = this.entityToBlocks.get(k);
    if (!s) { s = new Set(); this.entityToBlocks.set(k, s); }
    s.add(blockId);
  }

  _addSessionBlock(sid, blockIdx) {
    const k = String(sid || '').trim();
    if (!k) return;
    let s = this.sessionToBlocks.get(k);
    if (!s) { s = new Set(); this.sessionToBlocks.set(k, s); }
    s.add(blockIdx);
  }

  _maybePromoteHot(rec, nowMs) {
    if (!rec || !rec.id || this.tombstoneIds.has(rec.id)) return;
    const g = computeSalienceGravity(rec, nowMs);
    if (g < 1.35 && this.hotCore.size >= this.maxHotItems) return;
    this.hotCore.set(rec.id, {
      id: rec.id,
      at: rec.at,
      date: rec.date || formatDateTag(rec.at),
      domain: rec.domain || 'general',
      role: rec.role || 'user',
      text: String(rec.text || '').slice(0, 600),
      entities: Array.isArray(rec.entities) ? rec.entities.slice(0, 6) : [],
      S: rec.S,
      E: rec.E,
      valence: rec.valence,
      trauma: !!rec.trauma,
      relWeight: rec.relWeight,
      recallCount: Number(rec.recallCount) || 0,
      healedRecalls: Number(rec.healedRecalls) || 0,
      sensitizedRecalls: Number(rec.sensitizedRecalls) || 0,
      meaningStage: rec.meaningStage || 'raw',
      sigB64: rec.sigB64 || undefined,
      kind: rec.kind || 'turn',
      gravity: g,
      blockId: rec.blockId || ''
    });
    if (this.hotCore.size > this.maxHotItems + 32) {
      // Evict lowest-gravity tail from Hot Core (keeps RAM strictly capped)
      const sorted = Array.from(this.hotCore.values()).sort((a, b) => b.gravity - a.gravity || b.at - a.at);
      this.hotCore = new Map(sorted.slice(0, this.maxHotItems).map(x => [x.id, x]));
    }
  }

  /**
   * Appends a single record (or batch) into its (YYYY-MM, domain) active micro-block buffer.
   * Automatically seals & flushes to monthly `.pack` container once buffer reaches `blockSize`.
   */
  ingest(records, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const list = Array.isArray(records) ? records : [records];
    const now = Number(opts.nowMs) || Date.now();
    let sealedCount = 0;

    for (let i = 0; i < list.length; i++) {
      const r = list[i];
      if (!r || !r.text) continue;
      const at = Number(r.at) || now;
      const dateStr = r.date || formatDateTag(at);
      const month = /^\d{4}-\d{2}/.test(dateStr) ? dateStr.slice(0, 7) : formatDateTag(now).slice(0, 7);
      const domain = String(r.domain || inferDomainQuick(r.text)).toLowerCase();
      const id = String(r.id || `b${at.toString(36)}_${this._nextSeq++}`);
      const entities = (Array.isArray(r.entities) && r.entities.length)
        ? r.entities
        : extractQuickEntities(r.text, 6);
      const rec = {
        id,
        session_id: r.session_id ? String(r.session_id) : undefined,
        at,
        date: dateStr,
        domain,
        role: (r.role === 'assistant' || r.role === 'her') ? 'assistant' : 'user',
        kind: r.kind || 'turn',
        text: String(r.text),
        entities,
        S: r.S != null ? Number(r.S) : (r.kind === 'preference' ? 0.72 : 0.35),
        E: r.E != null ? Number(r.E) : 0.15,
        valence: r.valence != null ? Number(r.valence) : 0,
        trauma: !!r.trauma,
        relWeight: r.relWeight != null ? Number(r.relWeight) : 0.2,
        recallCount: Number(r.recallCount) || 0,
        vec: r.vec || null,
        sigB64: (r.vec && r.vec.length) ? u32ToBase64(quantizeVector1Bit(r.vec)) : (r.sigB64 || undefined)
      };
      const cappedLen = Math.min(4000, rec.text.length);
      if (rec.role === 'assistant') {
        this._roleStats.asstTurns++;
        this._roleStats.asstCappedChars += cappedLen;
      } else {
        this._roleStats.userTurns++;
        this._roleStats.userCappedChars += cappedLen;
      }
      const key = this.preserveChronology ? month : `${month}::${domain}`;
      let buf = this._buffers.get(key);
      if (!buf) { buf = []; this._buffers.set(key, buf); }
      buf.push(rec);
      if (buf.length >= this.blockSize) {
        this._sealBuffer(month, domain, buf, now);
        this._buffers.delete(key);
        sealedCount++;
      }
    }
    if (opts.flush) sealedCount += this.flush(now);
    return { ingested: list.length, blocksSealed: sealedCount };
  }

  /**
   * One-shot historical backfill from an existing Vault into ShardedBlockStore.
   * Safe to call on startup: skips automatically when BlockStore already has data unless `opts.force` is true.
   */
  bootstrapFromVault(vaultInst, opts) {
    this._ensureLoaded();
    opts = opts || {};
    if (!vaultInst || typeof vaultInst.all !== 'function') return { bootstrapped: 0, blocksSealed: 0 };
    if (!opts.force && (this.blocks.length > 0 || this._buffers.size > 0)) {
      return { bootstrapped: 0, blocksSealed: 0, skipped: true };
    }
    const raw = vaultInst.all();
    if (!Array.isArray(raw) || !raw.length) return { bootstrapped: 0, blocksSealed: 0 };
    const tombSet = (vaultInst._tombstones && typeof vaultInst._tombstones.has === 'function') ? vaultInst._tombstones : null;
    const batch = [];
    for (let i = 0; i < raw.length; i++) {
      const r = raw[i];
      if (!r || !r.text) continue;
      if (r.id && (this.tombstoneIds.has(String(r.id)) || (tombSet && tombSet.has(String(r.id))))) continue;
      // Convert legacy [0, 1] valence (0.5=neutral) into signed [-1, +1] when applicable
      let val = 0;
      if (r.signedValence != null && Number.isFinite(Number(r.signedValence))) {
        val = Number(r.signedValence);
      } else if (r.valence != null && Number.isFinite(Number(r.valence))) {
        const rv = Number(r.valence);
        val = (r.valenceScale === 'signed' || rv < 0) ? rv : Math.max(-1, Math.min(1, (rv - 0.5) * 2));
      }
      // Lightweight entity extraction (capitalized English terms & quoted phrases) so entityToBlocks populates
      const ents = [];
      const capM = String(r.text).match(/\b[A-Z][a-zA-Z0-9_-]{2,24}\b/g) || [];
      for (const m of capM) {
        if (!/^(?:The|This|That|There|Then|When|What|Where|Which|Who|Why|How|Yes|Yeah|Sure|Okay|Hello|User|Assistant)$/i.test(m)) {
          if (ents.length < 6 && !ents.includes(m)) ents.push(m);
        }
      }
      const qM = String(r.text).match(/[「『《“"]([^」』》”"\s]{2,14})[」』》”"]/g) || [];
      for (const q of qM) {
        const cleanQ = q.slice(1, -1).trim();
        if (cleanQ.length >= 2 && ents.length < 6 && !ents.includes(cleanQ)) ents.push(cleanQ);
      }
      batch.push({
        id: r.id,
        at: Number(r.at) || Date.now(),
        date: r.date || formatDateTag(r.at),
        role: (r.role === 'assistant' || r.role === 'her' || r.who === 'her') ? 'assistant' : 'user',
        kind: 'turn',
        text: String(r.text),
        entities: ents,
        S: r.S != null ? Number(r.S) : 0.4,
        E: r.E != null ? Number(r.E) : 0.2,
        valence: val,
        trauma: !!r.trauma
      });
    }
    if (!batch.length) return { bootstrapped: 0, blocksSealed: 0 };
    const res = this.ingest(batch, { flush: opts.flush !== false });
    return { bootstrapped: batch.length, blocksSealed: res.blocksSealed };
  }

  _sealBuffer(month, domain, buf, nowMs) {
    if (!buf || !buf.length) return null;
    fs.mkdirSync(this.packsDir, { recursive: true });
    const packRel = `${month}.pack`;
    const packPath = path.join(this.packsDir, packRel);
    this._invalidatePackFd(packPath);
    const blockId = `blk_${month}_${domain}_${this._nextSeq++}`;

    const blockToks = new Set();
    const sigs = [];
    const entCounts = new Map();
    const domCounts = new Map();
    const sessionSet = new Set();
    let minAt = Infinity, maxAt = -Infinity;
    let maxGravity = 0, sumGravity = 0;

    // Serialize records compactly (drop float vec from JSONL payload if only 1-bit centroid needed, or preserve compactly)
    const diskLines = new Array(buf.length);
    for (let i = 0; i < buf.length; i++) {
      const r = buf[i];
      if (r.session_id) sessionSet.add(String(r.session_id));
      if (r.at < minAt) minAt = r.at;
      if (r.at > maxAt) maxAt = r.at;
      const g = computeSalienceGravity(r, nowMs);
      if (g > maxGravity) maxGravity = g;
      sumGravity += g;
      const rDom = r.domain || 'general';
      domCounts.set(rDom, (domCounts.get(rDom) || 0) + 1);

      const toks = tokenizeBilingual(r.text + ' ' + (r.entities || []).join(' '));
      for (let j = 0; j < toks.length; j++) {
        if (toks[j].length >= 2) blockToks.add(toks[j]);
      }
      for (let j = 0; j < (r.entities || []).length; j++) {
        const ek = String(r.entities[j] || '').trim().toLowerCase();
        if (ek.length >= 2) {
          blockToks.add(ek);
          entCounts.set(ek, (entCounts.get(ek) || 0) + 1);
        }
      }
      const hasVec = Boolean(r.vec && r.vec.length);
      const recSig = hasVec ? quantizeVector1Bit(r.vec) : simHash128(toks);
      sigs.push(recSig);
      const sigB64 = hasVec ? u32ToBase64(recSig) : undefined;

      // Promote high-gravity records into RAM Hot Core automatically!
      if (g >= 1.65 || r.kind === 'preference' || r.trauma) {
        const hotObj = Object.assign({}, r, { blockId });
        delete hotObj.vec;
        if (sigB64) hotObj.sigB64 = sigB64;
        this._maybePromoteHot(hotObj, nowMs);
      }

      const diskRec = {
        id: r.id, session_id: r.session_id || undefined, at: r.at, date: r.date, domain: r.domain, role: r.role, kind: r.kind,
        text: r.text, entities: r.entities, S: r.S, E: r.E, valence: r.valence,
        trauma: r.trauma || undefined, relWeight: r.relWeight, recallCount: r.recallCount,
        sigB64
      };
      diskLines[i] = JSON.stringify(diskRec);
    }

    const bloomBytes = this.adaptiveBloom ? pickAdaptiveBloomBytes(blockToks.size, this.maxBloomBytes) : BLOOM_BYTES;
    const bloom = bloomCreate(bloomBytes);
    for (const tk of blockToks) bloomAdd(bloom, tk);

    const payloadBuf = Buffer.from(diskLines.join('\n') + '\n', 'utf8');
    let offset = 0;
    try { offset = fs.statSync(packPath).size; } catch (e) { offset = 0; }
    fs.appendFileSync(packPath, payloadBuf);

    const centroids = buildMultiCentroids(sigs, this.maxCentroids);
    const topEntities = Array.from(entCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 24)
      .map(x => x[0]);

    // Determine block dominant domain when chronological sealing preserves intact session Q->A adjacency
    let effDomain = domain || 'general';
    if (this.preserveChronology && domCounts.size > 0) {
      let bestD = 'general', bestC = 0;
      for (const [d, c] of domCounts.entries()) {
        if (d !== 'general' && c > bestC) { bestC = c; bestD = d; }
      }
      effDomain = bestC >= Math.max(3, buf.length * 0.25) ? bestD : 'general';
    }
    const blockIdx = this.blocks.length;
    const sessionIds = Array.from(sessionSet);
    const hdr = {
      blockIdx,
      blockId,
      month,
      domain: effDomain,
      packRel,
      offset,
      byteLen: payloadBuf.length,
      count: buf.length,
      minAt,
      maxAt,
      maxGravity: Number(maxGravity.toFixed(3)),
      meanGravity: Number((sumGravity / buf.length).toFixed(3)),
      sigWords: centroids.length ? centroids[0].length : 0,
      topEntities,
      sessionIds: sessionIds.length ? sessionIds : undefined,
      bloomB64: bloomToBase64(bloom),
      centroidsB64: centroids.map(u32ToBase64),
      _bloom: bloom,
      _centroids: centroids
    };
    this.blocks.push(hdr);
    this.blockById.set(blockId, hdr);
    for (const ent of topEntities) this._addEntityBlock(ent, blockId);
    for (const sid of sessionIds) this._addSessionBlock(sid, blockIdx);
    if (this.usePostingIndex) {
      this._postIndex.addSealedBlock(blockIdx, buf);
    }
    return hdr;
  }

  /**
   * Mounts a read-only external ShardedBlockStore (blocks + disk-paged postings + sessionToBlocks + hotCore) without mutating base disk files.
   */
  mountOverlayStore(otherStore, tag) {
    this._ensureLoaded();
    if (!otherStore) return null;
    otherStore._ensureLoaded();
    const prefix = String(tag || 'ov');
    const baseBlockLen = this.blocks.length;
    const baseHotSnapshot = new Map(this.hotCore);
    const addedBlocks = [];
    const addedEntLinks = [];
    const addedSessLinks = [];

    for (let i = 0; i < otherStore.blocks.length; i++) {
      const ob = otherStore.blocks[i];
      const relFromBasePacks = path.relative(this.packsDir, path.join(otherStore.packsDir, ob.packRel));
      const newIdx = this.blocks.length;
      const mountedHdr = Object.assign({}, ob, {
        blockIdx: newIdx,
        blockId: `${prefix}_${ob.blockId}`,
        packRel: relFromBasePacks
      });
      this.blocks.push(mountedHdr);
      this.blockById.set(mountedHdr.blockId, mountedHdr);
      addedBlocks.push(mountedHdr.blockId);
      for (const ent of (mountedHdr.topEntities || [])) {
        const k = String(ent || '').trim().toLowerCase();
        if (k.length < 2) continue;
        let s = this.entityToBlocks.get(k);
        if (!s) { s = new Set(); this.entityToBlocks.set(k, s); }
        s.add(mountedHdr.blockId);
        addedEntLinks.push([k, mountedHdr.blockId]);
      }
      if (Array.isArray(mountedHdr.sessionIds)) {
        for (const sid of mountedHdr.sessionIds) {
          this._addSessionBlock(sid, newIdx);
          addedSessLinks.push([sid, newIdx]);
        }
      }
    }
    let postHandle = null;
    if (this.usePostingIndex && otherStore.usePostingIndex) {
      postHandle = this._postIndex.mountOverlay(otherStore._postIndex, baseBlockLen);
    }
    for (const [hid, hObj] of otherStore.hotCore.entries()) {
      this.hotCore.set(hid, Object.assign({}, hObj, { blockId: `${prefix}_${hObj.blockId}` }));
    }
    return { baseBlockLen, baseHotSnapshot, addedBlocks, addedEntLinks, addedSessLinks, postHandle };
  }

  unmountOverlayStore(handle) {
    if (!handle) return;
    this.blocks.length = handle.baseBlockLen;
    for (const bid of handle.addedBlocks) {
      this.blockById.delete(bid);
      if (this._lru.has(bid)) {
        const entry = this._lru.get(bid);
        this._lru.delete(bid);
        if (entry) this._lruBytes = Math.max(0, this._lruBytes - (entry.bytes || 0));
      }
    }
    for (const [k, bid] of handle.addedEntLinks) {
      const s = this.entityToBlocks.get(k);
      if (s) {
        s.delete(bid);
        if (s.size === 0) this.entityToBlocks.delete(k);
      }
    }
    if (Array.isArray(handle.addedSessLinks)) {
      for (const [sid, bIdx] of handle.addedSessLinks) {
        const s = this.sessionToBlocks.get(sid);
        if (s) {
          s.delete(bIdx);
          if (s.size === 0) this.sessionToBlocks.delete(sid);
        }
      }
    }
    if (handle.postHandle) this._postIndex.unmountOverlay(handle.postHandle);
    this.hotCore = handle.baseHotSnapshot;
  }

  flush(nowMs) {
    this._ensureLoaded();
    const now = Number(nowMs) || Date.now();
    let sealed = 0;
    for (const [key, buf] of this._buffers.entries()) {
      const parts = key.split('::');
      const month = parts[0];
      const domain = parts[1] || 'general';
      if (buf && buf.length) {
        this._sealBuffer(month, domain, buf, now);
        sealed++;
      }
    }
    this._buffers.clear();
    if (this.usePostingIndex) this._postIndex.flush();
    this.saveManifest();
    return sealed;
  }

  saveManifest() {
    const cleanBlocks = this.blocks.map((b, idx) => ({
      blockIdx: b.blockIdx != null ? b.blockIdx : idx,
      blockId: b.blockId, month: b.month, domain: b.domain, packRel: b.packRel,
      offset: b.offset, byteLen: b.byteLen, count: b.count, minAt: b.minAt, maxAt: b.maxAt,
      maxGravity: b.maxGravity, meanGravity: b.meanGravity, sigWords: b.sigWords,
      topEntities: b.topEntities, sessionIds: b.sessionIds, bloomB64: b.bloomB64, centroidsB64: b.centroidsB64
    }));
    const cleanHot = Array.from(this.hotCore.values()).map(h => {
      if (!h || !h._sig) return h;
      const copy = Object.assign({}, h);
      delete copy._sig;
      return copy;
    });
    const reconObj = {};
    for (const [rid, ov] of this.reconOverlay.entries()) reconObj[rid] = ov;
    const sigObj = {};
    for (const [rid, sb] of this.sigOverlay.entries()) sigObj[rid] = sb;
    writeJsonAtomic(this.manifestFile, {
      schema: 'kept-r2-zonemap-v1',
      nextSeq: this._nextSeq,
      blockSize: this.blockSize,
      roleStats: this._roleStats,
      tombstoneIds: Array.from(this.tombstoneIds),
      hotCore: cleanHot,
      reconOverlay: reconObj,
      sigOverlay: sigObj,
      blocks: cleanBlocks
    });
  }

  /**
   * P0-03 Logical Tombstone: hides revoked/superseded record IDs across Hot Core & Disk Blocks without physical delete.
   */
  tombstone(ids) {
    this._ensureLoaded();
    const arr = Array.isArray(ids) ? ids : [ids];
    let added = 0;
    for (const rawId of arr) {
      const id = String(rawId || '').trim();
      if (!id) continue;
      if (!this.tombstoneIds.has(id)) {
        this.tombstoneIds.add(id);
        added++;
      }
      this.hotCore.delete(id);
    }
    if (added > 0) this.saveManifest();
    return added;
  }

  /**
   * Cognitive Reconsolidation:
   *   - Default (no emoCtx): increments consolidation C and promotes into Hot Core.
   *   - M5 Emotional Reconsolidation (grow mode with emoCtx): smoothly re-evaluates valence,
   *     emotional intensity, trauma desensitization & meaningStage inside mutable reconOverlay
   *     without ever modifying immutable raw `.pack` logs (P0-03).
   */
  reconsolidate(records, nowMs, emoCtx) {
    this._ensureLoaded();
    const now = Number(nowMs) || Date.now();
    const list = Array.isArray(records) ? records : [records];
    const evolved = [];
    let overlayMutated = false;
    for (const r of list) {
      if (!r || !r.id || this.tombstoneIds.has(r.id)) continue;
      let existing = this.hotCore.get(r.id);
      if (!existing && this._buffers.size > 0) {
        for (const buf of this._buffers.values()) {
          const hit = buf.find(x => x && x.id === r.id);
          if (hit) { existing = hit; break; }
        }
      }
      const ov = this.reconOverlay.get(r.id);
      const base = Object.assign({}, r, existing || {}, ov || {});
      let updated;
      const cRate = Math.max(0.5, Math.min(2.5, Number(emoCtx && emoCtx.consolidationRate) || 1.0));
      if (emoCtx && typeof emoCtx === 'object') {
        updated = EVOL.reconsolidateEmotion(base, emoCtx, now);
        if (cRate > 1.05) {
          updated.recallCount = Number((Number(base.recallCount || 0) + cRate).toFixed(2));
        }
        this.reconOverlay.set(r.id, {
          valence: updated.valence,
          E: updated.E,
          S: updated.S,
          trauma: updated.trauma,
          recallCount: updated.recallCount,
          healedRecalls: updated.healedRecalls,
          sensitizedRecalls: updated.sensitizedRecalls,
          meaningStage: updated.meaningStage,
          lastReconsolidatedAt: updated.lastReconsolidatedAt
        });
        overlayMutated = true;
      } else {
        const nextC = Number(base.recallCount || 0) + 1;
        updated = Object.assign({}, base, { recallCount: nextC });
      }
      this._maybePromoteHot(updated, now);
      evolved.push(updated);
    }
    if (overlayMutated && (!emoCtx || emoCtx.persist !== false)) {
      try { this.saveManifest(); } catch (_) {}
    }
    return evolved;
  }

  /**
   * LRU Demand Paging: reads ONLY the exact `[offset, offset + byteLen)` slice from monthly `.pack` on SSD.
   * Respects DynamicMemoryGovernor's live block-count AND byte-budget ceilings.
   */
  _readBlockPaged(hdr) {
    if (!hdr) return [];
    if (this._lru.has(hdr.blockId)) {
      const entry = this._lru.get(hdr.blockId);
      // Refresh LRU recency
      this._lru.delete(hdr.blockId);
      this._lru.set(hdr.blockId, entry);
      this._stats.cacheHits++;
      return entry.recs;
    }
    const packPath = path.join(this.packsDir, hdr.packRel);
    try {
      const fd = this._getPackReadFd(packPath);
      const buf = Buffer.allocUnsafe(hdr.byteLen);
      let readTotal = 0;
      while (readTotal < hdr.byteLen) {
        const n = fs.readSync(fd, buf, readTotal, hdr.byteLen - readTotal, hdr.offset + readTotal);
        if (n <= 0) break;
        readTotal += n;
      }
      const text = buf.subarray(0, readTotal).toString('utf8');
      const lines = text.split('\n');
      const recs = [];
      for (let i = 0; i < lines.length; i++) {
        const ln = lines[i].trim();
        if (!ln) continue;
        try {
          const obj = JSON.parse(ln);
          if (obj) {
            obj.blockId = hdr.blockId;
            const ov = this.reconOverlay.get(obj.id);
            if (ov) Object.assign(obj, ov);
            if (!obj.sigB64) {
              const sb = this.sigOverlay.get(obj.id);
              if (sb) obj.sigB64 = sb;
            }
            recs.push(obj);
          }
        } catch (e) {}
      }
      this._stats.diskReads++;
      // Estimate parsed JS heap footprint (~2.5x raw UTF-8 JSONL bytes)
      const estBytes = Math.max(4096, Math.round(hdr.byteLen * 2.5));
      const g = this.governor.evaluate(false);
      this._lru.set(hdr.blockId, { recs, bytes: estBytes });
      this._lruBytes += estBytes;
      while (this._lru.size > g.capBlocks || (this._lru.size > 1 && this._lruBytes > g.capBytes)) {
        const oldestKey = this._lru.keys().next().value;
        const old = this._lru.get(oldestKey);
        this._lru.delete(oldestKey);
        if (old) this._lruBytes = Math.max(0, this._lruBytes - (old.bytes || 0));
        this._stats.evictions++;
      }
      return recs;
    } catch (e) {
      this._invalidatePackFd(packPath);
      return [];
    }
  }

  /**
   * Four-Key Hyper-Scale Query Engine (sub-50ms even across 100k-10M records):
   *   Key 1: RAM Hot Salience Core (0 disk I/O)
   *   Key 2: Entity -> BlockID Inverted Index
   *   Key 3: Zone Map Union Router (Time Window + (Bloom U Multi-Centroid 1-bit) + Domain + Gravity)
   *   Key 4: Auto Fallback Expansion if initial Top-K blocks score weakly
   */
  query(qText, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const t0 = process.hrtime.bigint();
    this._stats.queries++;
    const memGov = this.rebalanceMemory(false);

    const q = String(qText || '').trim();
    const now = Number(opts.nowMs) || Date.now();
    const limit = Math.max(1, Number(opts.limit) || 10);
    const maxBlocksPrimary = Math.max(1, Number(opts.maxBlocks) || 6);
    const maxBlocksFallback = Math.max(maxBlocksPrimary, Number(opts.fallbackBlocks) || 16);
    const useGravity = opts.useGravity !== false; // Ablation switch for Gravity vs Flat comparison
    const rawGw = opts.gravityWeight !== undefined ? Number(opts.gravityWeight) : 0.45;
    const gravityWeight = useGravity ? Math.max(0, Math.min(1, Number.isFinite(rawGw) ? rawGw : 0.45)) : 0;
    const gravityBoost = Math.max(0.5, Math.min(2.0, Number(opts.gravityBoost) || 1.0));
    const dualChannel = opts.dualChannel !== false && gravityWeight > 0;
    const objReserveRatio = Math.max(0.2, Math.min(0.8, Number(opts.objectiveReserveRatio) || 0.5));
    const qToks = Array.from(new Set(tokenizeBilingual(q).filter(t => t.length >= 2)));
    const qLow = q.toLowerCase();
    const qDomain = opts.domain || inferDomainQuick(q);
    const temporalRange = opts.temporalRange !== undefined ? opts.temporalRange : parseTemporalRange(q, now);
    const rangeStartMs = temporalRange
      ? (Number(temporalRange.startMs) || (temporalRange.startDate ? Date.parse(temporalRange.startDate + 'T00:00:00Z') : (temporalRange.start ? Date.parse(temporalRange.start + 'T00:00:00Z') : 0)))
      : 0;
    const rangeEndMs = temporalRange
      ? (Number(temporalRange.endMs) || (temporalRange.endDate ? Date.parse(temporalRange.endDate + 'T23:59:59Z') : (temporalRange.end ? Date.parse(temporalRange.end + 'T23:59:59Z') : 0)))
      : 0;
    const qSimHash = simHash128(qToks);
    const qSig = (opts.qVec && opts.qVec.length) ? quantizeVector1Bit(opts.qVec) : qSimHash;

    // Zero-cost ZoneMap Block-IDF: compute per-query-token block document frequency across RAM headers (< 0.2ms, 0 disk I/O!)
    const totalB = this.blocks.length;
    const qTokBlockDf = new Array(qToks.length).fill(0);
    const qTokIdf = new Array(qToks.length).fill(1.0);
    const tokBlockDfMap = new Map();
    if (totalB > 0 && qToks.length > 0) {
      for (let j = 0; j < qToks.length; j++) {
        const tk = qToks[j];
        let dfB = 0;
        for (let bi = 0; bi < totalB; bi++) {
          if (bloomHas(this.blocks[bi]._bloom, tk)) dfB++;
        }
        qTokBlockDf[j] = dfB;
        tokBlockDfMap.set(tk, dfB);
        qTokIdf[j] = Math.max(0.15, Math.log(1 + (totalB - dfB + 0.5) / (dfB + 0.5)));
      }
    }
    let totalQIdf = 0;
    for (let j = 0; j < qTokIdf.length; j++) totalQIdf += qTokIdf[j];
    const idfNormDenom = totalQIdf > 0 ? totalQIdf : 1;

    const scoreRecord = (rec) => {
      if (!rec || this.tombstoneIds.has(rec.id)) return null;
      if (opts.since && rec.at < opts.since) return null;
      if (opts.beforeAt && rec.at >= opts.beforeAt) return null;
      if (rangeStartMs && rec.at && rec.at < rangeStartMs) return null;
      if (rangeEndMs && rec.at && rec.at > rangeEndMs) return null;
      const rToks = new Set(tokenizeBilingual(rec.text + ' ' + (rec.entities || []).join(' ')));
      let lexHits = 0;
      let lexIdfSum = 0;
      for (let i = 0; i < qToks.length; i++) {
        if (rToks.has(qToks[i])) {
          lexHits++;
          lexIdfSum += qTokIdf[i];
        }
      }
      const domBonus = (qDomain !== 'general' && rec.domain === qDomain) ? 0.55 : 0;

      // Dimension-aligned 1-bit semantic cosine: uses persisted or live-bridged quantized external sig when present,
      // gracefully falling back to 128-bit SimHash so semSim NEVER silently collapses to 0!
      let semSim = 0;
      const effSigB64 = rec.sigB64 || this.sigOverlay.get(rec.id);
      if (effSigB64) {
        if (!rec._sig || rec._sigSrc !== effSigB64) {
          rec._sig = u32FromBase64(effSigB64);
          rec._sigSrc = effSigB64;
        }
        if (rec._sig.length === qSig.length) {
          semSim = Math.max(0, binaryCosineSim(qSig, rec._sig));
        }
      }
      if (semSim === 0) {
        const rSim = simHash128(Array.from(rToks));
        if (rSim.length === qSimHash.length) {
          semSim = Math.max(0, binaryCosineSim(qSimHash, rSim));
        }
      }
      // Boost weight of true quantized external vector match (length > 4 Uint32 = > 128 bits)
      const semWeight = (rec._sig && rec._sig.length === qSig.length && qSig.length > 4) ? 2.6 : 1.4;
      const idfLexScore = qToks.length ? ((lexIdfSum / idfNormDenom) * Math.min(3.0, Math.sqrt(qToks.length)) * 2.4) : 0;
      const objScore = idfLexScore + semSim * semWeight + domBonus;
      if (objScore <= 0.15) return null;
      const g = gravityWeight > 0 ? computeSalienceGravity(rec, now) * gravityBoost : 1.0;
      const salScore = gravityWeight > 0 ? objScore * ((1 - gravityWeight) + gravityWeight * g) : objScore;
      return { objScore, salScore, g, lexHits, semSim };
    };

    const byId = new Map();
    let hotHits = 0;
    let bufHits = 0;

    // Key 0 · Active Unsealed RAM Buffers (guarantees latest 1..199 records are immediately searchable before seal!)
    const NEIGHBOR_GAP_MS = 30 * 60 * 1000;
    if (this._buffers.size > 0) {
      for (const buf of this._buffers.values()) {
        for (let i = 0; i < buf.length; i++) {
          const rawRec = buf[i];
          if (!rawRec || this.tombstoneIds.has(rawRec.id)) continue;
          const ov = this.reconOverlay.get(rawRec.id);
          const rec = ov ? Object.assign({}, rawRec, ov) : rawRec;
          const sc = scoreRecord(rec);
          if (sc) {
            const pR = i > 0 ? buf[i - 1] : null;
            const nR = i + 1 < buf.length ? buf[i + 1] : null;
            const prevText = (pR && pR.text && !this.tombstoneIds.has(pR.id) && Math.abs((Number(pR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(pR.text).slice(0, 260) : '';
            const nextText = (nR && nR.text && !this.tombstoneIds.has(nR.id) && Math.abs((Number(nR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(nR.text).slice(0, 260) : '';
            byId.set(rec.id, { rec, objScore: sc.objScore, salScore: sc.salScore, g: sc.g, score: sc.salScore, source: 'active_buffer', prevText, nextText });
            bufHits++;
          }
        }
      }
    }

    // Key 1 · Hot Salience Core (0 disk I/O — instant "blurt out" for high-gravity memories!)
    if (opts.useHotCore !== false && gravityWeight > 0 && this.hotCore.size > 0) {
      for (const h of this.hotCore.values()) {
        if (byId.has(h.id)) continue;
        const ov = this.reconOverlay.get(h.id);
        const rec = ov ? Object.assign({}, h, ov) : h;
        const sc = scoreRecord(rec);
        if (sc) {
          byId.set(rec.id, { rec, objScore: sc.objScore, salScore: sc.salScore, g: sc.g, score: sc.salScore, source: 'hot_core', prevText: '', nextText: '' });
          hotHits++;
        }
      }
      if (hotHits > 0) this._stats.hotHits++;
    }

    // Key 2 · Entity -> BlockID Direct Inverted Hits (fused with QuadMemory alias table!)
    const entityBlockBoost = new Set();
    const expandedSearchLow = [qLow];
    const aliasMap = (opts.quadStore && opts.quadStore.aliases) || opts.aliases || null;
    if (aliasMap && typeof aliasMap === 'object') {
      for (const [al, canon] of Object.entries(aliasMap)) {
        if (al && canon && qLow.includes(al.toLowerCase())) expandedSearchLow.push(String(canon).toLowerCase());
        else if (al && canon && qLow.includes(String(canon).toLowerCase())) expandedSearchLow.push(al.toLowerCase());
      }
    }
    const qExpandedStr = expandedSearchLow.join(' ');
    for (const [ent, bSet] of this.entityToBlocks.entries()) {
      if (qExpandedStr.includes(ent)) {
        for (const bid of bSet) entityBlockBoost.add(bid);
      }
    }

    // Key 3 · Dual-Channel Zone Map Routing over ALL blocks in RAM (< 1ms across 1,000+ blocks!)
    const blockCandidates = [];
    let timePruned = 0;

    for (let i = 0; i < this.blocks.length; i++) {
      const b = this.blocks[i];
      if (opts.since && b.maxAt < opts.since) { timePruned++; continue; }
      if (opts.beforeAt && b.minAt >= opts.beforeAt) { timePruned++; continue; }
      if (rangeStartMs && b.maxAt < rangeStartMs) { timePruned++; continue; }
      if (rangeEndMs && b.minAt > rangeEndMs) { timePruned++; continue; }

      // IDF-weighted Bloom Filter exact-token recall (discriminating rare entities outweigh common chatter words!)
      let bloomHits = 0;
      let bloomIdfSum = 0;
      for (let j = 0; j < qToks.length; j++) {
        if (bloomHas(b._bloom, qToks[j])) {
          bloomHits++;
          bloomIdfSum += qTokIdf[j];
        }
      }
      const bloomRatio = qToks.length ? (bloomIdfSum / idfNormDenom) : 0;

      // Multi-Centroid 1-bit MAX similarity (prevents topic blurring!)
      let maxCentSim = 0;
      if (b._centroids && b._centroids.length) {
        const targetQ = b._centroids[0].length === qSig.length ? qSig : (b._centroids[0].length === qSimHash.length ? qSimHash : null);
        if (targetQ) {
          for (let c = 0; c < b._centroids.length; c++) {
            const sim = binaryCosineSim(targetQ, b._centroids[c]);
            if (sim > maxCentSim) maxCentSim = sim;
          }
        }
      }

      const entBonus = entityBlockBoost.has(b.blockId) ? 2.5 : 0;
      const domBonus = (qDomain !== 'general' && b.domain === qDomain) ? 0.85 : 0;
      const objRouteScore = bloomRatio * 4.2 + Math.max(0, maxCentSim) * 2.0 + entBonus + domBonus;
      const gravBonus = gravityWeight > 0 ? Math.min(1.2, (b.maxGravity || 1) * 0.25 * (gravityWeight / 0.45)) : 0;
      const salRouteScore = objRouteScore + gravBonus;
      blockCandidates.push({ hdr: b, objRouteScore, salRouteScore, bloomHits, maxCentSim });
    }

    // Build Dual-Channel ordered block queue: reserves primary slots for pure objective cold-fact blocks
    // AND salience-boosted blocks so emotional chatter NEVER starves low-emotion cold facts!
    const objBlocks = blockCandidates.slice().sort((a, b) => b.objRouteScore - a.objRouteScore);
    const orderedBlocks = [];
    const seenBlk = new Set();
    if (dualChannel && blockCandidates.length > 0) {
      const salBlocks = blockCandidates.slice().sort((a, b) => b.salRouteScore - a.salRouteScore);
      const pushBatch = (cap) => {
        const objTarget = Math.max(1, Math.ceil(cap * 0.6));
        let oi = 0, si = 0;
        while (orderedBlocks.length < cap && (oi < objBlocks.length || si < salBlocks.length)) {
          while (orderedBlocks.length < Math.min(cap, objTarget) && oi < objBlocks.length) {
            const cand = objBlocks[oi++];
            if (!seenBlk.has(cand.hdr.blockId)) { seenBlk.add(cand.hdr.blockId); orderedBlocks.push(cand); }
          }
          if (orderedBlocks.length < cap && si < salBlocks.length) {
            const cand = salBlocks[si++];
            if (!seenBlk.has(cand.hdr.blockId)) { seenBlk.add(cand.hdr.blockId); orderedBlocks.push(cand); }
          }
          if (orderedBlocks.length < cap && oi < objBlocks.length) {
            const cand = objBlocks[oi++];
            if (!seenBlk.has(cand.hdr.blockId)) { seenBlk.add(cand.hdr.blockId); orderedBlocks.push(cand); }
          }
        }
      };
      pushBatch(Math.min(maxBlocksFallback, blockCandidates.length));
    } else {
      for (const cand of objBlocks) orderedBlocks.push(cand);
    }

    const diskBefore = this._stats.diskReads;
    const cacheBefore = this._stats.cacheHits;
    let blocksScanned = 0;
    const scannedBlockIds = new Set();

    // Key 2A · Exact Record-Level Disk-Paged Sparse-Fence Postings (eliminates 200-turn Bloom union dilution at O(V/64) RAM!)
    const usePostIdx = Boolean(this.usePostingIndex && opts.usePostingIndex !== false && this._postIndex.segmentCount() > 0 && qToks.length > 0);
    let postRes = null;
    let postHitsAdded = 0;
    let postBlocksPaged = 0;
    let bestPostScore = 0;

    if (usePostIdx) {
      const qPostToks = qToks.slice();
      const qRelDates = annotateRelativeDates(q, now);
      if (qRelDates && qRelDates.dateTokens && qRelDates.dateTokens.length) {
        for (let di = 0; di < qRelDates.dateTokens.length; di++) qPostToks.push(qRelDates.dateTokens[di]);
      }
      if (aliasMap && typeof aliasMap === 'object') {
        for (const [al, canon] of Object.entries(aliasMap)) {
          if (al && canon && qLow.includes(al.toLowerCase())) {
            for (const ct of tokenizeBilingual(String(canon))) if (ct.length >= 2) qPostToks.push(ct);
          }
        }
      }

      const blockFilter = (bIdx) => {
        const b = this.blocks[bIdx];
        if (!b) return false;
        if (opts.since && b.maxAt < opts.since) return false;
        if (opts.beforeAt && b.minAt >= opts.beforeAt) return false;
        if (rangeStartMs && b.maxAt < rangeStartMs) return false;
        if (rangeEndMs && b.minAt > rangeEndMs) return false;
        return true;
      };

      postRes = this._postIndex.search(qPostToks, { topK: 72, blockFilter });
      if (postRes.hits.length > 0) {
        bestPostScore = postRes.hits[0].score;
        const maxPostBlocks = Math.max(maxBlocksPrimary, Number(opts.maxPostingBlocks) || 20);
        // Group winning exact (blockIdx, localIdx) hits by blockIdx in rank order
        const hitsByBlock = new Map();
        const blockOrder = [];
        for (let hi = 0; hi < postRes.hits.length; hi++) {
          const h = postRes.hits[hi];
          if (!hitsByBlock.has(h.blockIdx)) {
            if (blockOrder.length >= maxPostBlocks) continue;
            hitsByBlock.set(h.blockIdx, []);
            blockOrder.push(h.blockIdx);
          }
          hitsByBlock.get(h.blockIdx).push({ hit: h, rank: hi });
        }

        for (let bi = 0; bi < blockOrder.length; bi++) {
          const bIdx = blockOrder[bi];
          const hdr = this.blocks[bIdx];
          if (!hdr) continue;
          const recs = this._readBlockPaged(hdr);
          scannedBlockIds.add(hdr.blockId);
          blocksScanned++;
          postBlocksPaged++;
          const bHits = hitsByBlock.get(bIdx);

          for (let j = 0; j < bHits.length; j++) {
            const { hit: ph, rank } = bHits[j];
            const rIdx = ph.localIdx;
            const rec = recs[rIdx];
            if (!rec || !rec.id || this.tombstoneIds.has(rec.id)) continue;
            if (opts.since && rec.at < opts.since) continue;
            if (opts.beforeAt && rec.at >= opts.beforeAt) continue;
            if (rangeStartMs && rec.at && rec.at < rangeStartMs) continue;
            if (rangeEndMs && rec.at && rec.at > rangeEndMs) continue;

            const domBonus = (qDomain !== 'general' && rec.domain === qDomain) ? 0.30 : 0;
            const objScore = ph.score * 4.5 + domBonus;
            const g = gravityWeight > 0 ? computeSalienceGravity(rec, now) * gravityBoost : 1.0;
            const salScore = gravityWeight > 0 ? objScore * ((1 - gravityWeight) + gravityWeight * g) : objScore;
            const pR = rIdx > 0 ? recs[rIdx - 1] : null;
            const nR = rIdx + 1 < recs.length ? recs[rIdx + 1] : null;
            const prevText = (pR && pR.text && !this.tombstoneIds.has(pR.id) && Math.abs((Number(pR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(pR.text).slice(0, 260) : '';
            const nextText = (nR && nR.text && !this.tombstoneIds.has(nR.id) && Math.abs((Number(nR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(nR.text).slice(0, 260) : '';

            const prevEntry = byId.get(rec.id);
            if (!prevEntry || objScore > prevEntry.objScore) {
              byId.set(rec.id, { rec, objScore, salScore, g, score: salScore, source: 'paged_posting', prevText, nextText });
              postHitsAdded++;
            }

            // Intact chronological same-session neighbor rescue (±1, and ±2 for Top-10 hits, matching VaultIndex!)
            const deltas = rank < 10 ? [-2, -1, 1, 2] : [-1, 1];
            for (let di = 0; di < deltas.length; di++) {
              const ni = rIdx + deltas[di];
              if (ni < 0 || ni >= recs.length) continue;
              const nr = recs[ni];
              if (!nr || !nr.id || !nr.text || byId.has(nr.id) || this.tombstoneIds.has(nr.id)) continue;
              if (Math.abs((Number(nr.at) || 0) - (Number(rec.at) || 0)) > NEIGHBOR_GAP_MS) continue;
              if (opts.since && nr.at < opts.since) continue;
              if (opts.beforeAt && nr.at >= opts.beforeAt) continue;
              const gN = gravityWeight > 0 ? computeSalienceGravity(nr, now) * gravityBoost : 1.0;
              const nObj = objScore * (Math.abs(deltas[di]) === 1 ? 0.42 : 0.28);
              const nPrev = (ni > 0 && recs[ni - 1] && !this.tombstoneIds.has(recs[ni - 1].id) && Math.abs((Number(recs[ni - 1].at) || 0) - (Number(nr.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(recs[ni - 1].text || '').slice(0, 260) : '';
              const nNext = (ni + 1 < recs.length && recs[ni + 1] && !this.tombstoneIds.has(recs[ni + 1].id) && Math.abs((Number(recs[ni + 1].at) || 0) - (Number(nr.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(recs[ni + 1].text || '').slice(0, 260) : '';
              byId.set(nr.id, {
                rec: nr,
                objScore: nObj,
                salScore: gravityWeight > 0 ? nObj * ((1 - gravityWeight) + gravityWeight * gN) : nObj,
                g: gN,
                score: nObj,
                source: 'paged_neighbor',
                prevText: nPrev,
                nextText: nNext,
                rescuedByNeighbor: true,
                rescueDist: Math.abs(deltas[di])
              });
            }
          }
        }
      }
    }

    const scanSlice = (startIdx, endIdx) => {
      for (let i = startIdx; i < Math.min(endIdx, orderedBlocks.length); i++) {
        if (scannedBlockIds.has(orderedBlocks[i].hdr.blockId)) continue;
        scannedBlockIds.add(orderedBlocks[i].hdr.blockId);
        const recs = this._readBlockPaged(orderedBlocks[i].hdr);
        blocksScanned++;
        for (let rIdx = 0; rIdx < recs.length; rIdx++) {
          const rec = recs[rIdx];
          if (!rec || byId.has(rec.id)) continue;
          const sc = scoreRecord(rec);
          if (sc) {
            const pR = rIdx > 0 ? recs[rIdx - 1] : null;
            const nR = rIdx + 1 < recs.length ? recs[rIdx + 1] : null;
            const prevText = (pR && pR.text && !this.tombstoneIds.has(pR.id) && Math.abs((Number(pR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(pR.text).slice(0, 260) : '';
            const nextText = (nR && nR.text && !this.tombstoneIds.has(nR.id) && Math.abs((Number(nR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(nR.text).slice(0, 260) : '';
            byId.set(rec.id, { rec, objScore: sc.objScore, salScore: sc.salScore, g: sc.g, score: sc.salScore, source: 'paged_block', prevText, nextText });
            // Same-session immediate reply rescue (matches VaultIndex neighbor rescue so 11-dim sees Q->A pairs!)
            if (sc.objScore >= 1.2 && nR && nR.id && nR.text && !byId.has(nR.id) && !this.tombstoneIds.has(nR.id) &&
                Math.abs((Number(nR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS &&
                (!opts.since || nR.at >= opts.since) && (!opts.beforeAt || nR.at < opts.beforeAt)) {
              const gN = gravityWeight > 0 ? computeSalienceGravity(nR, now) * gravityBoost : 1.0;
              byId.set(nR.id, {
                rec: nR,
                objScore: sc.objScore * 0.42,
                salScore: gravityWeight > 0 ? (sc.objScore * 0.42) * ((1 - gravityWeight) + gravityWeight * gN) : (sc.objScore * 0.42),
                g: gN,
                score: sc.objScore * 0.42,
                source: 'paged_neighbor',
                prevText: String(rec.text || '').slice(0, 260),
                nextText: '',
                rescuedByNeighbor: true,
                rescueDist: 1
              });
            }
          }
        }
      }
    };

    // Fast path: if Hot Core already has an overwhelming high-confidence hit AND opts.allowHotShortCircuit
    let topHot = 0;
    for (const v of byId.values()) if (v.salScore > topHot) topHot = v.salScore;
    const hotShortCircuit = Boolean(opts.allowHotShortCircuit && gravityWeight > 0 && topHot >= 4.2 && byId.size >= Math.min(3, limit));

    // Key 2B · ZoneMap Fallback / Semantic Rescue:
    //   - Runs full ZoneMap scan if posting index is disabled/empty or external qVec semantic query is provided;
    //   - Runs lightweight 3-block ZoneMap rescue ONLY if posting recall is sparse (bestPostScore < 0.30 or hits < 6).
    const needZoneFallback = !hotShortCircuit && orderedBlocks.length > 0 && (
      !usePostIdx ||
      Boolean(opts.qVec && opts.qVec.length) ||
      postHitsAdded < Math.min(6, limit) ||
      bestPostScore < 0.30
    );
    if (needZoneFallback) {
      const zmCap = usePostIdx ? Math.min(3, maxBlocksPrimary) : maxBlocksPrimary;
      scanSlice(0, zmCap);
      if (!usePostIdx) {
        let bestObj = 0, bestSal = 0;
        for (const v of byId.values()) {
          if (v.objScore > bestObj) bestObj = v.objScore;
          if (v.salScore > bestSal) bestSal = v.salScore;
        }
        if (Math.max(bestObj, bestSal) < 1.6 && orderedBlocks.length > maxBlocksPrimary) {
          scanSlice(maxBlocksPrimary, maxBlocksFallback);
        }
      }
    }

    // Key 2C · Scale-Invariant Crowd-Floor Hybrid Dense Session Channel:
    //   At N=10,000 sessions, extreme-value cosine crowding lifts random distractors to ~0.60+.
    //   Subtracting the live empirical tail floor (`crowdFloor = denseSessions[tail].score`) guarantees:
    //     1) Random hub distractors near the crowd floor contribute ~0 (never overriding exact lexical hits);
    //     2) True semantic matches popping above the N-session crowd floor get rescued cleanly;
    //     3) Lexical+Dense resonance boosts mutually confirmed turns into Rank #1!
    let denseHitsAdded = 0;
    let denseBlocksPaged = 0;
    const denseSessions = Array.isArray(opts.denseSessionHits) ? opts.denseSessionHits : [];
    const denseGateMode = opts.denseGate === 'always' ? 'always' : 'selective';
    const isPrefOrOpenQ = /(?:recommend|suggest|advice|tips\b|ideas?\b|prefer|favorite|favourite|推荐|建议|喜欢|偏好)/i.test(q);
    const shouldRunDense = denseSessions.length > 0 && (
      denseGateMode === 'always' ||
      isPrefOrOpenQ ||
      postHitsAdded < 6 ||
      bestPostScore < 0.38
    );
    if (shouldRunDense) {
      const denseTopSess = Math.max(1, Number(opts.denseTopSessions) || 8);
      const denseMinScore = opts.denseMinScore != null ? Number(opts.denseMinScore) : 0.30;
      const crowdFloor = denseSessions.length >= 10
        ? Math.max(denseMinScore, Number(denseSessions[denseSessions.length - 1].score) || denseMinScore)
        : denseMinScore;
      const topDenseList = denseSessions.slice(0, denseTopSess).filter((h, idx) => {
        if (!h) return false;
        const sc = Number(h.score) || 0;
        if (sc < denseMinScore) return false;
        // Always inspect top 4 for hybrid resonance; beyond rank 4 require clear excess above crowd floor
        return idx < 4 || (sc - crowdFloor) >= 0.02;
      });
      const qTokSet = new Set(qToks);

      for (let dRank = 0; dRank < topDenseList.length; dRank++) {
        const dh = topDenseList[dRank];
        const sid = String(dh.session_id || dh.id || '').trim();
        if (!sid) continue;
        const bIdxSet = this.sessionToBlocks.get(sid);
        if (!bIdxSet || !bIdxSet.size) continue;

        const denseCos = Number(dh.score) || 0;
        const excessCos = Math.max(0, denseCos - crowdFloor);
        const sessTurns = [];

        for (const bIdx of bIdxSet) {
          const hdr = this.blocks[bIdx];
          if (!hdr) continue;
          if (opts.since && hdr.maxAt < opts.since) continue;
          if (opts.beforeAt && hdr.minAt >= opts.beforeAt) continue;
          if (rangeStartMs && hdr.maxAt < rangeStartMs) continue;
          if (rangeEndMs && hdr.minAt > rangeEndMs) continue;
          const alreadyScanned = scannedBlockIds.has(hdr.blockId);
          const recs = this._readBlockPaged(hdr);
          if (!alreadyScanned) {
            scannedBlockIds.add(hdr.blockId);
            blocksScanned++;
            denseBlocksPaged++;
          }
          for (let rIdx = 0; rIdx < recs.length; rIdx++) {
            const rec = recs[rIdx];
            if (!rec || !rec.id || rec.session_id !== sid || this.tombstoneIds.has(rec.id)) continue;
            if (opts.since && rec.at < opts.since) continue;
            if (opts.beforeAt && rec.at >= opts.beforeAt) continue;
            if (rangeStartMs && rec.at && rec.at < rangeStartMs) continue;
            if (rangeEndMs && rec.at && rec.at > rangeEndMs) continue;

            let tHits = 0;
            if (qTokSet.size > 0) {
              const rToks = tokenizeBilingual(rec.text);
              const seenT = new Set();
              for (let ti = 0; ti < rToks.length; ti++) {
                if (qTokSet.has(rToks[ti]) && !seenT.has(rToks[ti])) { seenT.add(rToks[ti]); tHits++; }
              }
            }
            const tLexRatio = qTokSet.size > 0 ? (tHits / qTokSet.size) : 0;
            const pR = rIdx > 0 ? recs[rIdx - 1] : null;
            const nR = rIdx + 1 < recs.length ? recs[rIdx + 1] : null;
            const prevText = (pR && pR.text && !this.tombstoneIds.has(pR.id) && Math.abs((Number(pR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(pR.text).slice(0, 260) : '';
            const nextText = (nR && nR.text && !this.tombstoneIds.has(nR.id) && Math.abs((Number(nR.at) || 0) - (Number(rec.at) || 0)) <= NEIGHBOR_GAP_MS) ? String(nR.text).slice(0, 260) : '';
            sessTurns.push({ rec, tLexRatio, prevText, nextText });
          }
        }

        // Select top 2-3 most relevant turns per winning dense session (prevents dense flooding!)
        sessTurns.sort((a, b) => b.tLexRatio - a.tLexRatio || (a.rec.role === 'user' ? -1 : 1));
        const keepPerSess = dRank < 3 ? 3 : 2;
        for (let k = 0; k < Math.min(keepPerSess, sessTurns.length); k++) {
          const st = sessTurns[k];
          const rec = st.rec;
          const g = gravityWeight > 0 ? computeSalienceGravity(rec, now) * gravityBoost : 1.0;
          const prev = byId.get(rec.id);
          if (prev) {
            // Hybrid Resonance: turn confirmed by BOTH lexical postings AND dense vector!
            const resBoost = 0.55 + excessCos * 9.0 + (dRank < 3 ? 0.35 : 0.15);
            prev.objScore = prev.objScore + resBoost;
            prev.salScore = gravityWeight > 0 ? prev.objScore * ((1 - gravityWeight) + gravityWeight * g) : prev.objScore;
            prev.score = prev.salScore;
            prev.source = 'hybrid_post+dense';
            prev.denseCos = denseCos;
            denseHitsAdded++;
          } else {
            // Residual semantic rescue: only strong above-crowd-floor outliers or lexically aligned dense turns enter high!
            const isWeakLexical = postHitsAdded < 8 || bestPostScore < 0.42;
            const floorScore = (isWeakLexical ? 1.35 : 0.75) + excessCos * 14.0 + st.tLexRatio * 2.0 + (dRank === 0 && k === 0 ? 0.45 : 0);
            if (excessCos >= 0.03 || st.tLexRatio > 0 || (dRank < 3 && k === 0) || isWeakLexical) {
              const salScore = gravityWeight > 0 ? floorScore * ((1 - gravityWeight) + gravityWeight * g) : floorScore;
              byId.set(rec.id, {
                rec,
                objScore: floorScore,
                salScore,
                g,
                score: salScore,
                source: 'paged_dense',
                denseCos,
                prevText: st.prevText,
                nextText: st.nextText
              });
              denseHitsAdded++;
            }
          }
        }
      }
    }

    // Unified Stage-2 Kept R1 Full 11-Dim Cognitive Ranking over pooled paged-in candidates (Top <= 64, < 2ms CPU!)
    // Runs ALL battle-tested single-vault upgrades (bilingual BM25+char, neighbor prev/next, speaker/subject,
    // calendar/latest update, MMR anti-clustering, emotional resonance & C) DIRECTLY on sharded micro-block hits!
    const rankerMode = opts.ranker === 'fast' ? 'fast' : 'full11';
    const rawPool = Array.from(byId.values());
    if (rankerMode === 'full11' && rawPool.length > 0 && q.length >= 2) {
      try {
        const M = require('./memory');
        if (M && typeof M.rankVaultCandidates === 'function') {
          const poolCap = denseHitsAdded > 0 ? 64 : 48;
          const topObjPool = rawPool.slice().sort((a, b) => b.objScore - a.objScore).slice(0, denseHitsAdded > 0 ? 44 : 32);
          const topSalPool = rawPool.slice().sort((a, b) => b.salScore - a.salScore).slice(0, 24);
          const pooledMap = new Map();
          for (const it of topObjPool) pooledMap.set(it.rec.id, it);
          for (const it of topSalPool) if (!pooledMap.has(it.rec.id)) pooledMap.set(it.rec.id, it);
          const pooled = Array.from(pooledMap.values()).slice(0, poolCap);

          const rankInputs = pooled.map(it => {
            const r = it.rec;
            const roleNorm = (r.role === 'assistant' || r.role === 'her') ? 'her' : 'user';
            const val01 = r.valence != null ? Math.max(0, Math.min(1, Number(r.valence) * 0.5 + 0.5)) : 0.5;
            return {
              id: r.id,
              at: Number(r.at) || 0,
              role: roleNorm,
              text: String(r.text || ''),
              prevText: it.prevText || '',
              nextText: it.nextText || '',
              sessionBucket: Math.floor((Number(r.at) || 0) / (2 * 3600 * 1000)),
              coarse: Math.min(1, it.objScore / 4.0),
              S: r.S,
              E: r.E,
              valence: val01,
              trauma: !!r.trauma,
              recalls: Number(r.recallCount) || 0,
              rescuedByNeighbor: !!it.rescuedByNeighbor,
              rescueDist: it.rescueDist || 0
            };
          });
          let estTotalRecs = rankInputs.length;
          for (let bi = 0; bi < this.blocks.length; bi++) estTotalRecs += (this.blocks[bi].count || 0);
          const r11Ranked = M.rankVaultCandidates(rankInputs, {
            query: q,
            now,
            stats: {
              N: (postRes && postRes.N > 0) ? postRes.N : estTotalRecs,
              avgdl: (postRes && postRes.avgdl > 0) ? postRes.avgdl : 28,
              wordDf: (w) => {
                if (postRes && postRes.dfMap && postRes.dfMap.has(w)) return postRes.dfMap.get(w);
                const dfB = tokBlockDfMap.get(w);
                if (dfB == null || totalB <= 0) return 0;
                return Math.min(Math.max(1, estTotalRecs - 1), Math.round((dfB / totalB) * estTotalRecs * 0.25));
              }
            },
            emotionLevel: opts.emotionLevel,
            valence: opts.valence,
            relation: opts.relation
          }, {
            limit: rankInputs.length,
            minScore: 0,
            dims: Object.assign({ neighbor: true, subject: true, temporal: true, diversity: true, emotion: gravityWeight > 0 }, opts.dims || {})
          });
          const r11ById = new Map();
          for (let ri = 0; ri < r11Ranked.length; ri++) {
            const rh = r11Ranked[ri];
            if (rh && rh.id) r11ById.set(rh.id, { hit: rh, rank: ri });
          }
          for (const it of pooled) {
            const entry = r11ById.get(it.rec.id);
            if (!entry) continue;
            const rh = entry.hit;
            // Fuse full 11-dim cognitive score + temporal/subject/neighbor boosts with 1-bit semantic objective score
            const r11Component = (Number(rh.score) || 0) * 2.6 +
              (Number(rh.subjectBoost) || 0) * 3.0 +
              (Number(rh.temporalBoost) || 0) * 3.8 +
              (Number(rh.neighborScore) || 0) * 0.9;
            // Slight diversity order bonus from MMR rank (prevents same-session flooding while preserving sharp winners)
            const mmrBonus = Math.max(0, (1 - entry.rank / Math.max(1, r11Ranked.length)) * 0.18);
            it.objScore = it.objScore * 0.62 + r11Component + mmrBonus;
            const gVal = it.g != null ? it.g : (gravityWeight > 0 ? computeSalienceGravity(it.rec, now) * gravityBoost : 1.0);
            it.salScore = gravityWeight > 0 ? it.objScore * ((1 - gravityWeight) + gravityWeight * gVal) : it.objScore;
            it.r11 = {
              score: Number((rh.score || 0).toFixed(4)),
              neighbor: Number((rh.neighborScore || 0).toFixed(3)),
              subject: Number((rh.subjectBoost || 0).toFixed(3)),
              temporal: Number((rh.temporalBoost || 0).toFixed(3))
            };
          }
        }
      } catch (_) {}
    }

    // Specificity-Aware Dual-Channel Final Ranking:
    //   - If gravityWeight === 0 (roleplay / pure objective): rank purely by objScore.
    //   - If gravityWeight > 0 (companion / grow):
    //       * Detect if a specific cold fact sharply outperforms the distractor crowd on pure objective score
    //         (topObj1 >= 1.8 && topObj1 >= median(top6 obj) * 1.35) -> Objective Channel takes Rank #1!
    //       * Otherwise (fuzzy emotional query where chatter ties on objScore) -> Salience Gravity takes Rank #1!
    //       * In BOTH cases, reserve objective slots inside Top-K so low-emotion cold facts are NEVER crowded out.
    const allItems = Array.from(byId.values());
    let top = [];
    let dominantChannel = 'objective';
    if (!dualChannel || allItems.length <= 1) {
      allItems.sort((a, b) => b.objScore - a.objScore || (b.rec.at || 0) - (a.rec.at || 0));
      top = allItems.slice(0, limit).map(x => Object.assign({}, x, { score: x.objScore, _channel: 'objective' }));
    } else {
      const byObj = allItems.slice().sort((a, b) => b.objScore - a.objScore || (b.rec.at || 0) - (a.rec.at || 0));
      const bySal = allItems.slice().sort((a, b) => b.salScore - a.salScore || (b.rec.at || 0) - (a.rec.at || 0));
      const topObj1 = byObj[0].objScore;
      const sampleEnd = Math.min(byObj.length, 6);
      const medObj = byObj[Math.min(byObj.length - 1, Math.floor(sampleEnd / 2))].objScore;
      const hasSpecificObjectiveWinner =
        topObj1 >= 1.8 && (byObj.length === 1 || topObj1 >= Math.max(0.4, medObj * 1.35));

      dominantChannel = hasSpecificObjectiveWinner ? 'objective_cold_fact' : 'salience_gravity';
      const picked = new Set();
      const objQuota = Math.max(1, Math.ceil(limit * objReserveRatio));
      const primaryList = hasSpecificObjectiveWinner ? byObj : bySal;
      const secondaryList = hasSpecificObjectiveWinner ? bySal : byObj;
      const primaryTag = hasSpecificObjectiveWinner ? 'objective' : 'salience';
      const secondaryTag = hasSpecificObjectiveWinner ? 'salience' : 'objective';
      const primaryQuota = hasSpecificObjectiveWinner ? objQuota : Math.max(1, limit - objQuota);

      for (const item of primaryList) {
        if (top.length >= primaryQuota) break;
        if (picked.has(item.rec.id)) continue;
        picked.add(item.rec.id);
        top.push(Object.assign({}, item, {
          score: primaryTag === 'objective' ? item.objScore : item.salScore,
          _channel: primaryTag
        }));
      }
      for (const item of secondaryList) {
        if (top.length >= limit) break;
        if (picked.has(item.rec.id)) continue;
        picked.add(item.rec.id);
        top.push(Object.assign({}, item, {
          score: secondaryTag === 'objective' ? item.objScore : item.salScore,
          _channel: secondaryTag
        }));
      }
      for (const item of primaryList) {
        if (top.length >= limit) break;
        if (picked.has(item.rec.id)) continue;
        picked.add(item.rec.id);
        top.push(Object.assign({}, item, {
          score: primaryTag === 'objective' ? item.objScore : item.salScore,
          _channel: primaryTag
        }));
      }
    }
    if (opts.reconsolidate !== false && gravityWeight > 0 && top.length > 0) {
      this.reconsolidate(top.slice(0, 3).map(x => x.rec), now, opts.emotionalContext || null);
      // Enforce DynamicMemoryGovernor hotCore cap strictly even right after reconsolidation promotion
      if (this.hotCore.size > memGov.capHotItems) {
        const sortedHot = Array.from(this.hotCore.values()).sort((a, b) => b.gravity - a.gravity || b.at - a.at);
        this.hotCore = new Map(sortedHot.slice(0, memGov.capHotItems).map(x => [x.id, x]));
      }
    }
    // Mobile / Minimal RAM tier: immediately shed paged blocks after query so idle RAM stays near zero!
    if (memGov.tier === 'minimal') {
      this.evictColdBlocks(0);
    }

    const elapsedMs = Number((Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2));
    const totalBlocks = this.blocks.length;
    const pruningRatio = totalBlocks > 0 ? Number((1 - blocksScanned / totalBlocks).toFixed(4)) : 0;

    return {
      hits: top.map(x => {
        const clean = Object.assign({}, x.rec, {
          score: Number(x.score.toFixed(4)),
          _objScore: Number(x.objScore.toFixed(4)),
          _salScore: Number(x.salScore.toFixed(4)),
          _source: x.source,
          _channel: x._channel,
          _r11: x.r11 || undefined
        });
        delete clean._sig;
        return clean;
      }),
      telemetry: {
        latency_ms: elapsedMs,
        ranker_mode: rankerMode,
        index_mode: denseHitsAdded > 0 ? 'hybrid_postings+quantized_dense+zonemap' : (usePostIdx ? 'disk_paged_postings+zonemap' : 'zonemap_bloom_only'),
        posting_hits: postHitsAdded,
        posting_blocks_paged: postBlocksPaged,
        posting_disk_kb: postRes ? Number((postRes.diskReadBytes / 1024).toFixed(1)) : 0,
        dense_hits: denseHitsAdded,
        dense_blocks_paged: denseBlocksPaged,
        blocks_total: totalBlocks,
        blocks_scanned: blocksScanned,
        gravity_weight: gravityWeight,
        dominant_channel: dominantChannel,
        blocks_time_pruned: timePruned,
        pruning_ratio: pruningRatio,
        disk_reads: this._stats.diskReads - diskBefore,
        cache_hits: this._stats.cacheHits - cacheBefore,
        hot_hits: hotHits,
        buffer_hits: bufHits,
        hot_short_circuit: hotShortCircuit,
        memory_tier: memGov.tier,
        lru_cached_blocks: this._lru.size,
        lru_cap_blocks: memGov.capBlocks,
        lru_cached_kb: Math.round(this._lruBytes / 1024)
      }
    };
  }

  stats() {
    this._ensureLoaded();
    const g = this.governor.evaluate(false);
    let totalRecords = 0, totalPackBytes = 0, bufferedRecords = 0, totalBloomBytes = 0;
    for (const b of this.blocks) {
      totalRecords += b.count;
      totalPackBytes += b.byteLen;
      totalBloomBytes += (b._bloom ? b._bloom.byteLength : BLOOM_BYTES);
    }
    for (const buf of this._buffers.values()) bufferedRecords += (buf ? buf.length : 0);
    return {
      blocks: this.blocks.length,
      records: totalRecords + bufferedRecords,
      sealed_records: totalRecords,
      buffered_records: bufferedRecords,
      pack_bytes: totalPackBytes,
      bloom_kb: Math.round(totalBloomBytes / 1024),
      postings: this.usePostingIndex ? this._postIndex.stats() : null,
      hot_core_items: this.hotCore.size,
      recon_overlay_items: this.reconOverlay.size,
      hot_cap_items: g.capHotItems,
      memory_tier: g.tier,
      free_mem_mb: g.freeMemMB,
      rss_mb: g.rssMB,
      lru_cached_blocks: this._lru.size,
      lru_cap_blocks: g.capBlocks,
      lru_cached_kb: Math.round(this._lruBytes / 1024),
      lru_cap_kb: Math.round(g.capBytes / 1024),
      evictions: this._stats.evictions,
      entity_keys: this.entityToBlocks.size,
      tombstones: this.tombstoneIds.size,
      queries: this._stats.queries,
      disk_reads: this._stats.diskReads,
      cache_hits: this._stats.cacheHits
    };
  }
}

module.exports = {
  ShardedBlockStore,
  DynamicMemoryGovernor,
  computeSalienceGravity,
  inferDomainQuick,
  quantizeVector1Bit,
  simHash128,
  binaryCosineSim,
  bloomCreate,
  bloomAdd,
  bloomHas,
  buildMultiCentroids
};
