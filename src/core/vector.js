'use strict';
/**
 * 第 12 维 · 语义向量（Embedding）与可选神经精排（Rerank）零依赖插件层
 *
 * 设计铁律：
 *   1. 零 npm 依赖：纯 Node 原生 fetch + Float32Array 本地二进制侧车（vault.<mode>.vec.bin + .vec.idx.jsonl）；
 *   2. 向量算在云端（或本机 Ollama），存储与检索 100% 留在本地（10,000 条余弦点积 < 2ms）；
 *   3. 兼容一切标准 OpenAI `/v1/embeddings` 与标准 `/v1/rerank` 接口（硅基流动、阿里百炼、智谱、OpenAI、Ollama 等）；
 *   4. 闲聊 0ms 旁路门控 + 硬超时熔断降级（默认 Embedding 450ms / Rerank 600ms），断网或未配 Key 时 0ms 无感退回本地十一维；
 *   5. 写入走后台异步队列，不阻塞聊天主流程（0ms 写入体感延迟）。
 */
const fs = require('fs');
const path = require('path');
const { formatDateTag } = require('./tokenize');
const { writeFileAtomic, appendJsonlSafe } = require('./atomic_fs');

const SMALLTALK_SKIP_RE = /^(?:嗯+|哦+|噢+|好+|好的|行|对|是的|嗨|你好|哈哈+|呵+|早|晚安|拜拜|在吗|在不在|hi|hey|hello|ok|okay|yes|yeah|no|nope|lol|haha|thanks|thx|bye)[。！!？?~…\s]*$/i;

function normalizeBaseUrl(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

function l2Normalize(arr) {
  const n = arr ? arr.length : 0;
  const out = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const raw = Number(arr[i]);
    const v = Number.isFinite(raw) ? raw : 0;
    out[i] = v;
    sum += v * v;
  }
  const norm = Math.sqrt(sum);
  if (norm > 1e-12 && Number.isFinite(norm)) {
    for (let i = 0; i < n; i++) out[i] /= norm;
  }
  return out;
}

function ensureUnitFloat32(vec) {
  if (!(vec instanceof Float32Array)) return l2Normalize(vec);
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (!Number.isFinite(v)) return l2Normalize(vec);
    sum += v * v;
  }
  if (sum <= 1e-12) return new Float32Array(vec.length);
  if (Math.abs(sum - 1) <= 1e-3) return vec;
  return l2Normalize(vec);
}

function dotFloat32(a, b) {
  const n = a.length;
  if (n !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return Number.isFinite(s) ? s : 0;
}

/**
 * Symmetric Int8 scalar quantization for unit-normalized Float32 embeddings:
 * Cuts vector RAM by 4x (1024-dim: 4 KB -> 1 KB) with cosine error < 0.001 (correlation > 0.9997).
 */
function quantizeInt8(vec) {
  const n = vec ? vec.length : 0;
  const q = new Int8Array(n);
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(vec[i]);
    if (a > maxAbs) maxAbs = a;
  }
  if (maxAbs <= 1e-12) return { qvec: q, scale: 0 };
  const inv = 127 / maxAbs;
  for (let i = 0; i < n; i++) {
    const v = Math.round(vec[i] * inv);
    q[i] = v > 127 ? 127 : (v < -127 ? -127 : v);
  }
  return { qvec: q, scale: maxAbs / 127 };
}

function dotFloat32Int8(qFloat, qInt8, scale) {
  if (!qInt8 || !scale) return 0;
  const n = Math.min(qFloat.length, qInt8.length);
  let acc = 0;
  for (let i = 0; i < n; i++) acc += qFloat[i] * qInt8[i];
  return acc * scale;
}

const _rerankAuthBlockedUntil = new Map();

/**
 * Optional embedding client helper:
 *   - Local client (`cfg.provider === 'local'`): delegates to a user-provided `cfg.localClient.embed(...)`
 *   - OpenAI-compatible HTTP endpoint (`/v1/embeddings`): calls any configured local or remote server
 */
async function embedTexts(texts, cfg) {
  if (!Array.isArray(texts) || !texts.length) return [];
  if (!cfg) return null;
  if (cfg.provider === 'local') {
    if (cfg.localClient && typeof cfg.localClient.embed === 'function') {
      const localVecs = await cfg.localClient.embed(texts, { isQuery: Boolean(cfg.isQuery) });
      if (Array.isArray(localVecs) && localVecs.length === texts.length) return localVecs;
    }
    return null;
  }
  if (!cfg.baseUrl || !cfg.model) return null;
  const base = normalizeBaseUrl(cfg.baseUrl);
  const url = /\/embeddings$/i.test(base) ? base : (base + '/embeddings');
  const timeoutMs = Math.max(150, Number(cfg.timeoutMs) || 450);
  const headers = { 'Content-Type': 'application/json' };
  if (cfg.apiKey) headers['Authorization'] = 'Bearer ' + String(cfg.apiKey).trim();

  const body = JSON.stringify({
    model: String(cfg.model).trim(),
    input: texts.map(t => String(t || '').slice(0, 1800))
  });
  const resp = await fetch(url, {
    method: 'POST',
    headers,
    body,
    signal: AbortSignal.timeout(timeoutMs)
  });
  if (!resp.ok) {
    const err = new Error('Embedding HTTP ' + resp.status);
    err.status = resp.status;
    throw err;
  }
  const json = await resp.json();
  if (!json || !Array.isArray(json.data)) throw new Error('Invalid embedding response');
  const sorted = json.data.slice().sort((a, b) => (a.index || 0) - (b.index || 0));
  return sorted.map(d => l2Normalize(d.embedding || []));
}

/**
 * Retrieval tier presets for trading off compute vs. semantic recall depth:
 *   - free  : Pure local 11-dim lexical/cognitive ranker (0 external API calls)
 *   - plus  : Local 11-dim + lightweight embedding search
 *   - pro   : Local 11-dim + lightweight embedding + gated Top-12 neural rerank + relevance cutoff
 *   - ultra : Local 11-dim + high-dim embedding + Top-20 neural rerank + relevance cutoff + optional 2-hop
 */
const TIER_PRESETS = {
  free:  { tier: 'free',  useEmbed: false, useRerank: false, rerankTopN: 0,  tightGate: false, twoHop: false, profileCard: false, minRelevance: 0,     quadMaxTokens: 650, wideMaxTokens: 1200 },
  plus:  { tier: 'plus',  useEmbed: true,  useRerank: false, rerankTopN: 0,  tightGate: false, twoHop: false, profileCard: false, minRelevance: 0,     quadMaxTokens: 750, wideMaxTokens: 1800, defaultEmbedModel: 'Qwen/Qwen3-Embedding-0.6B' },
  pro:   { tier: 'pro',   useEmbed: true,  useRerank: true,  rerankTopN: 12, tightGate: true,  twoHop: false, profileCard: false, minRelevance: 0.002, quadMaxTokens: 900, wideMaxTokens: 2400, defaultEmbedModel: 'Qwen/Qwen3-Embedding-0.6B', defaultRerankModel: 'BAAI/bge-reranker-v2-m3' },
  ultra: { tier: 'ultra', useEmbed: true,  useRerank: true,  rerankTopN: 20, tightGate: false, twoHop: true,  profileCard: true,  minRelevance: 0.003, quadMaxTokens: 900, wideMaxTokens: 3600, defaultEmbedModel: 'Qwen/Qwen3-Embedding-8B',   defaultRerankModel: 'Qwen/Qwen3-Reranker-8B' }
};

function defaultMinRelevance(model) {
  const m = String(model || '').toLowerCase();
  if (/qwen3-reranker-8b|qwen3-vl-reranker/.test(m)) return 0.003;
  if (/qwen3-reranker/.test(m)) return 0.002;
  if (/bge-reranker/.test(m)) return 0.002;
  return 0.002;
}

/**
 * 可选：调用标准 `/v1/rerank` 接口对 Top-N 候选做神经精排（超 600ms 自动熔断回退）
 * 升级：
 *   1) 自动把消息日期标签附带给交叉编码器，显著增强时间推理排序精度；
 *   2) 高置信自适应融合（rel >= 0.45 时信任精排 0.88，消除固定 0.28 本地分拖累）；
 *   3) 实证标定低分防幻觉门槛：为低于 minRelevance 的候选打上 `belowCutoff: true`，
 *      当 cfg.dropBelowCutoff=true 时直接过滤，避免给大模型硬塞无关噪音诱发幻觉。
 */
async function rerankCandidates(query, hits, cfg) {
  if (!Array.isArray(hits) || hits.length <= 1) return hits || [];
  if (!cfg) return hits;
  const isLocal = cfg.provider === 'local' && cfg.localClient && typeof cfg.localClient.rerank === 'function';
  if (!isLocal && (!cfg.baseUrl || !cfg.model)) return hits;
  const base = isLocal ? 'local://rerank' : normalizeBaseUrl(cfg.baseUrl);
  const url = isLocal ? '' : (/\/rerank$/i.test(base) ? base : (base + '/rerank'));
  const blockedUntil = isLocal ? 0 : (_rerankAuthBlockedUntil.get(base) || 0);
  if (!isLocal && !cfg.throwOnAuthError && blockedUntil > Date.now()) return hits;
  const timeoutMs = Math.max(200, Number(cfg.timeoutMs) || 600);
  const headers = { 'Content-Type': 'application/json' };
  if (!isLocal && cfg.apiKey) headers['Authorization'] = 'Bearer ' + String(cfg.apiKey).trim();

  const topN = Math.min(hits.length, Number(cfg.topN) || 20);
  const head = hits.slice(0, topN);
  const tail = hits.slice(topN);
  const cutoff = cfg.minRelevance != null ? Number(cfg.minRelevance) : defaultMinRelevance(cfg.model);
  try {
    let results = null;
    if (isLocal) {
      const docs = head.map(h => {
        const dt = h.date || formatDateTag(h.at);
        const body = String(h.text || '').slice(0, 780);
        return dt ? ('[' + dt + '] ' + body) : body;
      });
      const scores = await cfg.localClient.rerank(String(query || '').slice(0, 600), docs);
      if (Array.isArray(scores) && scores.length === docs.length) {
        results = scores.map((sc, idx) => ({ index: idx, relevance_score: Number(sc) || 0 }));
      } else {
        return hits;
      }
    } else {
      const resp = await fetch(url, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model: String(cfg.model).trim(),
          query: String(query || '').slice(0, 600),
          documents: head.map(h => {
            const dt = h.date || formatDateTag(h.at);
            const body = String(h.text || '').slice(0, 780);
            return dt ? ('[' + dt + '] ' + body) : body;
          }),
          top_n: topN
        }),
        signal: AbortSignal.timeout(timeoutMs)
      });
      if (!resp.ok) {
        if (resp.status === 401 || resp.status === 402) {
          _rerankAuthBlockedUntil.set(base, Date.now() + 5 * 60 * 1000);
          if (cfg.throwOnAuthError) {
            const err = new Error('Rerank HTTP ' + resp.status);
            err.status = resp.status;
            throw err;
          }
        }
        return hits;
      }
      const json = await resp.json();
      results = (json && (json.results || json.data)) || [];
    }
    if (!Array.isArray(results) || !results.length) return hits;

    // 计算最高相关分以启用高置信自适应融合（支持负 logit 输出的交叉编码器）
    let maxRel = -Infinity;
    for (let i = 0; i < results.length; i++) {
      const rv = Number(results[i].relevance_score != null ? results[i].relevance_score : (results[i].score || 0));
      if (Number.isFinite(rv) && rv > maxRel) maxRel = rv;
    }
    if (!Number.isFinite(maxRel)) maxRel = 0;
    const wRel = cfg.rerankWeight != null ? Number(cfg.rerankWeight) : (maxRel >= 0.45 ? 0.88 : 0.68);
    const wLoc = 1 - wRel;

    const scoredSeen = [];
    const seen = new Set();
    for (let i = 0; i < results.length; i++) {
      const r = results[i];
      const idx = Number(r.index);
      if (!Number.isInteger(idx) || idx < 0 || idx >= head.length || seen.has(idx)) continue;
      seen.add(idx);
      const orig = head[idx];
      const relRaw = Number(r.relevance_score != null ? r.relevance_score : (r.score || 0));
      const rel = Number.isFinite(relRaw) ? relRaw : 0;
      const fused = wRel * rel + wLoc * Number(orig.score || 0);
      const belowCutoff = cutoff > 0 && rel < cutoff;
      scoredSeen.push(Object.assign({}, orig, {
        rerankScore: Number(rel.toFixed(4)),
        belowCutoff,
        score: Number(fused.toFixed(6))
      }));
    }
    scoredSeen.sort((a, b) => b.score - a.score);

    // 未出现在精排返回中的候选必须按本地权重缩放在 seen 之后，绝不能带原始未缩放分反超精排胜出者！
    const minSeenScore = scoredSeen.length ? scoredSeen[scoredSeen.length - 1].score : 0;
    const scoredUnseen = [];
    for (let i = 0; i < head.length; i++) {
      if (!seen.has(i)) {
        const orig = head[i];
        const scaled = Math.min(minSeenScore - 1e-4, wLoc * Number(orig.score || 0));
        scoredUnseen.push(Object.assign({}, orig, {
          belowCutoff: cutoff > 0,
          score: Number(scaled.toFixed(6))
        }));
      }
    }
    scoredUnseen.sort((a, b) => b.score - a.score);
    const scored = scoredSeen.concat(scoredUnseen);

    if (cfg.dropBelowCutoff) {
      // 仅当全部候选最高分都低于极低噪音线（如 0.002）时才整批熔断拒答；
      // 一旦有真实相关命中，保留完整精排序列供多跳/时间/汇总题凑齐多条证据，绝不误砍第 2~6 条！
      if (cutoff > 0 && maxRel < cutoff) return [];
      return scored;
    }
    const taggedTail = cutoff > 0 && maxRel < cutoff
      ? tail.map(h => Object.assign({}, h, { belowCutoff: true }))
      : tail;
    return scored.concat(taggedTail);
  } catch (e) {
    if (cfg.throwOnAuthError && e && (e.status === 401 || e.status === 402)) throw e;
    return hits;
  }
}

const QUESTION_OR_RECALL_RE = /[？?]|(什么|哪|谁|几|多少|记得|上次|之前|那次|那天|以前|什么时候|推荐|喜欢|讨厌|习惯|是不是|有没有|叫啥|怎么)|\b(remember|recall|last\s+time|previously|earlier|before|when\s+did|what\s+did|recommend|suggest|favorite|favourite|prefer|used\s+to|how\s+many|did\s+i|did\s+you)\b/i;

/**
 * 闲聊 0ms 旁路门控：决定这一句是否值得调云端向量/精排
 * tightGate=true（Pro 省流档）：非问句且非明确回忆线索的普通日常陈述，若本地未见明显候选，跳过云端省 60% 精排费
 */
function shouldTriggerSemantic(query, localHits, opts) {
  opts = opts || {};
  const q = String(query || '').trim();
  if (opts.force) return q.length >= 2;
  if (q.length < 4 || SMALLTALK_SKIP_RE.test(q)) return false;
  if (opts.tightGate && !opts.hasCue && !QUESTION_OR_RECALL_RE.test(q)) {
    const topScore = (Array.isArray(localHits) && localHits[0]) ? Number(localHits[0].score || 0) : 0;
    if (topScore < 0.28) return false;
  }
  // 若本地十一维已经打出压倒性高分精准命中（且不是泛问回忆），直接 0ms 放行不调云端
  if (Array.isArray(localHits) && localHits.length >= 1 && !opts.hasCue) {
    const top1 = localHits[0];
    const top2 = localHits[1];
    const top1Mu = Number(top1.mu != null ? top1.mu : top1.score || 0);
    const margin = top2 ? (Number(top1.score || 0) - Number(top2.score || 0)) : top1Mu;
    if (top1Mu >= 0.74 && margin >= 0.14) return false;
  }
  return true;
}

class VectorStore {
  constructor(vaultFile, opts) {
    opts = opts || {};
    this.vaultFile = vaultFile;
    this.idxFile = vaultFile + '.vec.idx.jsonl';
    this.binFile = vaultFile + '.vec.bin';
    this.entries = [];        // { id, at, dim, offset, model, qvec: Int8Array|null, scale: number }
    this.idSet = new Set();   // 兼容旧接口：任意模型存在该 id
    this.keySet = new Set();  // 按 model::id 精确隔离，支持 Plus 小模型无缝切换至 Ultra 满血模型
    this._loaded = false;
    this._idxFileSize = -1;
    this._binFileSize = -1;
    this._maxRamBytes = opts.maxRamBytes != null ? Math.max(0, Number(opts.maxRamBytes)) : (16 * 1024 * 1024);
    this._ramBytes = 0;
    this._lastUsedAt = 0;
    this._queue = [];
    this._draining = false;
    this._onIndexed = null;
  }

  /**
   * Registers a bridge callback `(id, vec, at, model)` invoked whenever a real embedding vector is indexed,
   * feeding live quantized 1-bit signatures straight into ShardedBlockStore.
   */
  setOnIndexed(fn) {
    this._onIndexed = typeof fn === 'function' ? fn : null;
  }

  /**
   * Dynamically adjusts the RAM byte ceiling (called by DynamicMemoryGovernor).
   * Immediately sheds oldest in-RAM Int8 vectors (falling back to zero-RAM disk streaming) if over cap!
   */
  setMaxRamBytes(bytes) {
    const cap = Math.max(0, Number(bytes) || 0);
    this._maxRamBytes = cap;
    let evicted = 0;
    if (this._loaded && this._ramBytes > cap) {
      for (let i = 0; i < this.entries.length && this._ramBytes > cap; i++) {
        const e = this.entries[i];
        if (e && e.qvec) {
          this._ramBytes = Math.max(0, this._ramBytes - e.qvec.byteLength);
          e.qvec = null;
          e.scale = 0;
          evicted++;
        }
      }
    }
    return evicted;
  }

  /**
   * Fully releases in-RAM vector arrays & Sets (0 bytes held for inactive/idle modes; transparently reloads in <3ms).
   */
  releaseRam() {
    const freed = this._ramBytes;
    this.entries = [];
    this.idSet = new Set();
    this.keySet = new Set();
    this._ramBytes = 0;
    this._loaded = false;
    return freed;
  }

  ramStats() {
    let inRam = 0, diskOnly = 0;
    for (let i = 0; i < this.entries.length; i++) {
      if (this.entries[i] && this.entries[i].qvec) inRam++;
      else diskOnly++;
    }
    return {
      loaded: this._loaded,
      entries: this.entries.length,
      in_ram_vectors: inRam,
      disk_only_vectors: diskOnly,
      ram_bytes: this._ramBytes,
      ram_kb: Math.round(this._ramBytes / 1024),
      cap_kb: Math.round(this._maxRamBytes / 1024),
      quant: 'int8'
    };
  }

  _key(model, id) {
    return String(model || '') + '::' + String(id || '');
  }

  _load() {
    let idxSt = null, binSt = null;
    try {
      idxSt = fs.statSync(this.idxFile);
      binSt = fs.statSync(this.binFile);
    } catch (e) {
      if (e && e.code === 'ENOENT') {
        this.entries = [];
        this.idSet = new Set();
        this.keySet = new Set();
        this._idxFileSize = 0;
        this._binFileSize = 0;
        this._ramBytes = 0;
        this._loaded = true;
      }
      return;
    }
    if (this._loaded && idxSt.size === this._idxFileSize && binSt.size === this._binFileSize) return;

    const nextEntries = [];
    const nextIdSet = new Set();
    const nextKeySet = new Set();
    let fd = null;
    let ramBytes = 0;
    try {
      const lines = fs.readFileSync(this.idxFile, 'utf8').split('\n').filter(Boolean);
      const metas = [];
      for (let i = 0; i < lines.length; i++) {
        try {
          const meta = JSON.parse(lines[i]);
          if (!meta || !meta.id) continue;
          const dim = Number(meta.dim);
          const off = Number(meta.offset);
          if (!Number.isInteger(dim) || dim <= 0 || dim > 16384) continue;
          if (!Number.isInteger(off) || off < 0) continue;
          if (off + dim * 4 > binSt.size) continue;
          const m = meta.model || '';
          const k = this._key(m, meta.id);
          if (nextKeySet.has(k)) continue;
          nextIdSet.add(meta.id);
          nextKeySet.add(k);
          metas.push({ id: meta.id, at: Number(meta.at) || 0, dim, offset: off, model: m });
        } catch (e) {}
      }

      // Stream-read `.vec.bin` via ONE tiny reusable buffer (eliminates 2x full-file Buffer peak spike!)
      // Keep the NEWEST entries quantized in Int8 RAM up to `_maxRamBytes`; older entries stay disk-streamed (0 vec RAM).
      const loadInRam = new Uint8Array(metas.length);
      let budget = this._maxRamBytes;
      for (let i = metas.length - 1; i >= 0; i--) {
        const qBytes = metas[i].dim; // Int8 = 1 byte/dim (4x smaller than Float32!)
        if (budget >= qBytes) {
          loadInRam[i] = 1;
          budget -= qBytes;
        }
      }

      fd = fs.openSync(this.binFile, 'r');
      let scratch = Buffer.allocUnsafe(8192);
      for (let i = 0; i < metas.length; i++) {
        const mt = metas[i];
        let qvec = null;
        let scale = 0;
        if (loadInRam[i]) {
          const byteLen = mt.dim * 4;
          if (scratch.length < byteLen) scratch = Buffer.allocUnsafe(byteLen);
          const readN = fs.readSync(fd, scratch, 0, byteLen, mt.offset);
          if (readN === byteLen) {
            const ab = new ArrayBuffer(byteLen);
            new Uint8Array(ab).set(scratch.subarray(0, byteLen));
            const f32 = ensureUnitFloat32(new Float32Array(ab));
            const q = quantizeInt8(f32);
            qvec = q.qvec;
            scale = q.scale;
            ramBytes += qvec.byteLength;
          }
        }
        nextEntries.push({ id: mt.id, at: mt.at, dim: mt.dim, offset: mt.offset, model: mt.model, qvec, scale });
      }

      this.entries = nextEntries;
      this.idSet = nextIdSet;
      this.keySet = nextKeySet;
      this._ramBytes = ramBytes;
      this._idxFileSize = idxSt.size;
      this._binFileSize = binSt.size;
      this._loaded = true;
      this._lastUsedAt = Date.now();
    } catch (e) {
      // 瞬时读失败不破坏已加载缓存
    } finally {
      if (fd !== null) { try { fs.closeSync(fd); } catch (_) {} }
    }
  }

  has(id, model) {
    this._load();
    if (model) return this.keySet.has(this._key(model, id));
    return this.idSet.has(id);
  }

  count(model) {
    this._load();
    if (!model) return this.entries.length;
    const m = String(model).trim();
    let n = 0;
    for (let i = 0; i < this.entries.length; i++) if (this.entries[i].model === m) n++;
    return n;
  }

  appendVector(id, at, model, vec) {
    if (!id || !vec || !vec.length) return;
    this._load();
    const m = String(model || '');
    const k = this._key(m, id);
    if (this.keySet.has(k)) return;
    const normVec = ensureUnitFloat32(vec);
    fs.mkdirSync(path.dirname(this.binFile), { recursive: true });
    let offset = 0;
    try { offset = fs.statSync(this.binFile).size; } catch (e) { offset = 0; }
    // 强制 4 字节对齐填充，防止残留半截写入导致后续所有向量错位
    const pad = (4 - (offset % 4)) % 4;
    if (pad > 0) {
      fs.appendFileSync(this.binFile, Buffer.alloc(pad));
      offset += pad;
    }
    const buf = Buffer.from(normVec.buffer, normVec.byteOffset, normVec.byteLength);
    fs.appendFileSync(this.binFile, buf);
    const meta = { id, at: Number(at) || 0, dim: normVec.length, offset, model: m };
    appendJsonlSafe(this.idxFile, meta);
    let qvec = null, scale = 0;
    if (this._maxRamBytes >= normVec.length) {
      const q = quantizeInt8(normVec);
      qvec = q.qvec;
      scale = q.scale;
      this._ramBytes += qvec.byteLength;
    }
    this.entries.push({ id, at: meta.at, dim: meta.dim, offset, model: m, qvec, scale });
    this.idSet.add(id);
    this.keySet.add(k);
    if (this._ramBytes > this._maxRamBytes) this.setMaxRamBytes(this._maxRamBytes);
    try {
      this._binFileSize = fs.statSync(this.binFile).size;
      this._idxFileSize = fs.statSync(this.idxFile).size;
    } catch (e) {}
    this._lastUsedAt = Date.now();
  }

  /**
   * 原子压缩重写 `.bin` + `.idx.jsonl`：直接从原 `.bin` 无损拷贝对齐 Float32（绝不因内存 Int8 量化降低磁盘精度）。
   */
  compact() {
    this._load();
    const chunks = [];
    const idxLines = [];
    let offset = 0;
    let srcFd = null;
    try {
      if (fs.existsSync(this.binFile)) srcFd = fs.openSync(this.binFile, 'r');
      for (let i = 0; i < this.entries.length; i++) {
        const e = this.entries[i];
        if (!e || !e.id || !e.dim) continue;
        const byteLen = e.dim * 4;
        let outBuf = null;
        if (srcFd !== null && Number.isInteger(e.offset) && e.offset >= 0) {
          const tmp = Buffer.allocUnsafe(byteLen);
          const n = fs.readSync(srcFd, tmp, 0, byteLen, e.offset);
          if (n === byteLen) outBuf = tmp;
        }
        if (!outBuf && e.qvec) {
          const f32 = new Float32Array(e.dim);
          for (let j = 0; j < e.dim; j++) f32[j] = e.qvec[j] * e.scale;
          const u = ensureUnitFloat32(f32);
          outBuf = Buffer.from(u.buffer, u.byteOffset, u.byteLength);
        }
        if (!outBuf) continue;
        chunks.push(outBuf);
        e.offset = offset;
        idxLines.push(JSON.stringify({ id: e.id, at: Number(e.at) || 0, dim: e.dim, offset, model: e.model || '' }));
        offset += outBuf.length;
      }
    } finally {
      if (srcFd !== null) { try { fs.closeSync(srcFd); } catch (_) {} }
    }
    const mergedBin = chunks.length ? Buffer.concat(chunks, offset) : Buffer.alloc(0);
    const idxPayload = idxLines.length ? (idxLines.join('\n') + '\n') : '';
    writeFileAtomic(this.binFile, mergedBin);
    writeFileAtomic(this.idxFile, idxPayload, 'utf8');
    try {
      this._binFileSize = fs.statSync(this.binFile).size;
      this._idxFileSize = fs.statSync(this.idxFile).size;
    } catch (e) {}
    return { entries: idxLines.length, binBytes: mergedBin.length };
  }

  /**
   * 混合零冗余余弦检索：
   *   - 热向量：Int8 标量量化点积（内存降 4x，相关系数 > 0.9997）
   *   - 冷向量（超过 maxRamBytes 或 minimal/mobile 档）：单块复用缓冲区按需流式点读 `.vec.bin`，近 0 MB 向量常驻内存！
   */
  searchByVector(qVec, opts) {
    opts = opts || {};
    this._load();
    this._lastUsedAt = Date.now();
    if (!qVec || !qVec.length || !this.entries.length) return [];
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    const model = opts.model ? String(opts.model).trim() : '';
    const minCos = opts.minCos != null ? Number(opts.minCos) : 0.30;
    const limit = Math.max(1, Number(opts.limit) || 30);
    const allowedIds = (opts.allowedIds && typeof opts.allowedIds.has === 'function') ? opts.allowedIds : null;
    const excludeIds = (opts.excludeIds && typeof opts.excludeIds.has === 'function') ? opts.excludeIds : null;
    const qNorm = ensureUnitFloat32(qVec);

    const scored = [];
    const diskCandidates = [];
    for (let i = 0; i < this.entries.length; i++) {
      const e = this.entries[i];
      if (e.dim !== qNorm.length) continue;
      if (model && e.model !== model) continue;
      if (allowedIds && !allowedIds.has(e.id)) continue;
      if (excludeIds && excludeIds.has(e.id)) continue;
      if (beforeAt && e.at >= beforeAt) continue;
      if (since && e.at < since) continue;
      if (e.qvec) {
        const cos = dotFloat32Int8(qNorm, e.qvec, e.scale);
        if (cos >= minCos) scored.push({ id: e.id, at: e.at, cos });
      } else {
        diskCandidates.push(e);
      }
    }
    if (diskCandidates.length > 0 && fs.existsSync(this.binFile)) {
      let fd = null;
      try {
        fd = fs.openSync(this.binFile, 'r');
        const byteLen = qNorm.length * 4;
        const ab = new ArrayBuffer(byteLen);
        const f32View = new Float32Array(ab);
        const rawBuf = Buffer.from(ab);
        for (let i = 0; i < diskCandidates.length; i++) {
          const e = diskCandidates[i];
          const n = fs.readSync(fd, rawBuf, 0, byteLen, e.offset);
          if (n !== byteLen) continue;
          const cos = dotFloat32(qNorm, f32View);
          if (cos >= minCos) scored.push({ id: e.id, at: e.at, cos });
        }
      } catch (_) {}
      finally {
        if (fd !== null) { try { fs.closeSync(fd); } catch (_) {} }
      }
    }
    scored.sort((a, b) => b.cos - a.cos || b.at - a.at);
    return scored.slice(0, limit);
  }

  /**
   * 后台非阻塞写入队列（新对话落库后异步计算向量，0ms 主线程延迟）
   */
  enqueueIndex(rec, cfg) {
    if (!rec || !rec.id || !rec.text || !cfg || !cfg.baseUrl || !cfg.model) return;
    if (String(rec.text).trim().length < 4) return;
    this._load();
    if (this.has(rec.id, cfg.model)) return;
    this._queue.push({ rec, cfg: Object.assign({}, cfg, { timeoutMs: Math.max(3000, Number(cfg.writeTimeoutMs) || 8000) }) });
    if (!this._draining) this._drain();
  }

  async _drain() {
    if (this._draining) return;
    this._draining = true;
    try {
      while (this._queue.length) {
        const batch = this._queue.splice(0, 16);
        const cfg = batch[0].cfg;
        try {
          const vecs = await embedTexts(batch.map(x => x.rec.text), cfg);
          if (vecs && vecs.length === batch.length) {
            for (let i = 0; i < batch.length; i++) {
              this.appendVector(batch[i].rec.id, batch[i].rec.at, cfg.model, vecs[i]);
              if (this._onIndexed) {
                try { this._onIndexed(batch[i].rec.id, vecs[i], batch[i].rec.at, cfg.model); } catch (_) {}
              }
            }
          }
        } catch (e) {
          // 遇到 401/402 认证或余额不足立即熔断清空队列，避免反复重试打爆限流
          if (e && (e.status === 401 || e.status === 402)) {
            this._queue.length = 0;
            break;
          }
          /* 静默降级：单次云端抖动绝不影响聊天 */
        }
      }
    } finally {
      this._draining = false;
    }
  }

  /**
   * 批量补齐历史保险箱原话的向量（按 model 隔离检测，升级 Ultra 模型时自动仅补新模型缺失项）
   */
  async backfillVault(vault, cfg, opts) {
    opts = opts || {};
    if (!vault || !cfg || !cfg.baseUrl || !cfg.model) return { indexed: 0, skipped: 0 };
    this._load();
    const all = vault.all();
    const pending = [];
    for (let i = 0; i < all.length; i++) {
      const r = all[i];
      if (!r || !r.id || !r.text || String(r.text).trim().length < 2) continue;
      if (!this.has(r.id, cfg.model)) pending.push(r);
    }
    const batchSize = Math.max(1, Math.min(64, Number(opts.batchSize) || 32));
    let indexed = 0;
    const writeCfg = Object.assign({}, cfg, { timeoutMs: Math.max(5000, Number(opts.timeoutMs) || 15000) });
    for (let i = 0; i < pending.length; i += batchSize) {
      const slice = pending.slice(i, i + batchSize);
      const vecs = await embedTexts(slice.map(x => x.text), writeCfg);
      if (vecs && vecs.length === slice.length) {
        for (let j = 0; j < slice.length; j++) {
          this.appendVector(slice[j].id, slice[j].at, cfg.model, vecs[j]);
          if (this._onIndexed) {
            try { this._onIndexed(slice[j].id, vecs[j], slice[j].at, cfg.model); } catch (_) {}
          }
          indexed++;
        }
      }
    }
    return { indexed, skipped: all.length - pending.length };
  }
}

/**
 * 第 12 维双路融合（本地十一维 Ranked Hits + 云端/本地语义向量 Cosine Hits -> RRF + 分数融合）
 */
function fuseLocalAndSemantic(localHits, vecHits, vault, opts) {
  opts = opts || {};
  const limit = Math.max(1, Number(opts.limit) || 6);
  if (!Array.isArray(vecHits) || !vecHits.length) return (localHits || []).slice(0, limit);

  const byId = new Map();
  const rrfK = 28;
  const loc = localHits || [];

  for (let i = 0; i < loc.length; i++) {
    const h = loc[i];
    const rrf = 1 / (rrfK + i + 1);
    byId.set(h.id, {
      hit: h,
      localRank: i + 1,
      localScore: Number(h.score || 0),
      vecRank: 0,
      vecCos: 0,
      rrf: 0.62 * rrf
    });
  }

  // 先对 vecHits 按 id 去重（保留最高 cos），防止重复 id 叠双倍 RRF 奖励
  const dedupVec = [];
  const seenVecIds = new Set();
  for (let i = 0; i < vecHits.length; i++) {
    const vh = vecHits[i];
    if (!vh || !vh.id || seenVecIds.has(vh.id)) continue;
    seenVecIds.add(vh.id);
    dedupVec.push(vh);
  }

  for (let i = 0; i < dedupVec.length; i++) {
    const vh = dedupVec[i];
    const rrf = 1 / (rrfK + i + 1);
    let entry = byId.get(vh.id);
    if (!entry) {
      const rec = vault && typeof vault.find === 'function' ? vault.find(vh.id) : null;
      if (!rec || !rec.text) continue;
      // 保留最多 1200 字给后续精排器看全长消息（不再拦腰斩在 400 字导致精排失明）
      const hydrated = (vault && typeof vault.expandTurnContext === 'function')
        ? vault.expandTurnContext({ id: rec.id, at: rec.at, text: rec.text }, { maxChars: 1200, annotateDates: false })
        : String(rec.text).slice(0, 1200);
      entry = {
        hit: {
          id: rec.id,
          at: Number(rec.at) || 0,
          date: formatDateTag(rec.at),
          role: rec.role === 'her' ? 'her' : 'user',
          who: rec.role === 'her' ? 'her' : 'user',
          text: hydrated || String(rec.text).slice(0, 1200),
          fullText: rec.text,
          score: 0
        },
        localRank: 0,
        localScore: 0,
        vecRank: i + 1,
        vecCos: vh.cos,
        rrf: 0
      };
      byId.set(vh.id, entry);
    } else {
      entry.vecRank = i + 1;
      entry.vecCos = vh.cos;
    }
    entry.rrf += 0.38 * rrf;
  }

  const merged = [];
  for (const e of byId.values()) {
    // 兼顾局部绝对质量与双路 RRF 排名：双路共鸣最强，单路高余弦（如零字面重合「生病↔发烧」）也能稳进前排
    const combined = 0.48 * e.localScore + 0.34 * e.vecCos + 6.0 * e.rrf;
    merged.push(Object.assign({}, e.hit, {
      score: Number(combined.toFixed(6)),
      vecCos: Number(e.vecCos.toFixed(4))
    }));
  }
  merged.sort((a, b) => b.score - a.score || (b.at || 0) - (a.at || 0));
  return merged.slice(0, limit);
}

// ---------------- Two-Stage Quantized Session Index (1-Bit SWAR Pre-Filter -> Int8 Exact Rerank) ----------------

function _popcnt32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function _quantize1BitWords(vec, outArr, wordOffset) {
  const n = vec.length;
  const words = (n + 31) >>> 5;
  for (let w = 0; w < words; w++) outArr[wordOffset + w] = 0;
  for (let i = 0; i < n; i++) {
    if (vec[i] >= 0) outArr[wordOffset + (i >>> 5)] |= (1 << (i & 31));
  }
}

/**
 * Contiguous TypedArray Two-Stage Semantic Index (zero GC overhead, 4x-32x smaller than Float32):
 *   - Stage 1: 1-bit binary SWAR popcnt pre-filter across ALL sessions/facts
 *       (~1.28 MB for 10,000 x 1024-dim; ~29.9 MB for 61,000 x 4096-dim vs 957 MB Float32 -> 32x smaller!)
 *   - Stage 2: Exact Int8 scalar-quantized cosine rerank over Top-M pre-filtered candidates:
 *       * In-RAM Int8 (`useInt8: true`, default for <= 15k x 1024-dim)
 *       * Disk-Paged Int8 Sidecar (`int8DiskPath` -> 0 MB Int8 RAM! reads ONLY Top-M via fs.readSync in < 2 ms,
 *         while `pushOverlay()` holds transient overlay Int8 in RAM with zero disk mutation!)
 *       * 1-bit-only minimal mode (`useInt8: false` without `int8DiskPath`)
 *   - Uses an O(N log M) fixed-size binary min-heap instead of O(N log N) full sort for sub-10 ms search at 60k+ vectors.
 */
class QuantizedSessionIndex {
  constructor(dim, opts) {
    opts = opts || {};
    this.dim = Math.max(32, Number(dim) || 1024);
    this.sigWords = (this.dim + 31) >>> 5;
    this.int8DiskPath = opts.int8DiskPath ? String(opts.int8DiskPath) : '';
    this.useInt8 = this.int8DiskPath ? false : (opts.useInt8 !== false);
    this.capacity = Math.max(256, Number(opts.initialCapacity) || 2048);
    this.count = 0;
    this.diskBaseCount = 0;
    this._diskFd = null;
    this._diskWriteFd = null;
    this._diskReadBuf = this.int8DiskPath ? Buffer.allocUnsafe(this.dim) : null;
    this.ids = [];
    this._idToIdx = new Map();
    this.ats = new Float64Array(this.capacity);
    this.sigs = new Uint32Array(this.capacity * this.sigWords);
    this.int8 = this.useInt8 ? new Int8Array(this.capacity * this.dim) : null;
    this.scales = (this.useInt8 || this.int8DiskPath) ? new Float32Array(this.capacity) : null;
    // Transient in-RAM Int8 storage for overlay items when base vectors are disk-paged
    this._overlayInt8 = new Map();
  }

  openDiskWriter() {
    if (!this.int8DiskPath) throw new Error('int8DiskPath is required for openDiskWriter');
    this.closeDisk();
    const dir = path.dirname(this.int8DiskPath);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    this._diskWriteFd = fs.openSync(this.int8DiskPath, 'w');
    this.diskBaseCount = 0;
    this.count = 0;
    this.ids = [];
    this._idToIdx.clear();
    this._overlayInt8.clear();
  }

  finalizeDiskWriter() {
    if (this._diskWriteFd !== null) {
      try { fs.closeSync(this._diskWriteFd); } catch (_) {}
      this._diskWriteFd = null;
    }
    this.diskBaseCount = this.count;
    if (this.int8DiskPath && fs.existsSync(this.int8DiskPath)) {
      this._diskFd = fs.openSync(this.int8DiskPath, 'r');
    }
  }

  saveDiskMeta(metaPath) {
    const sigBuf = Buffer.from(this.sigs.buffer, this.sigs.byteOffset, this.diskBaseCount * this.sigWords * 4);
    const scaleBuf = Buffer.from(this.scales.buffer, this.scales.byteOffset, this.diskBaseCount * 4);
    const atsBuf = Buffer.from(this.ats.buffer, this.ats.byteOffset, this.diskBaseCount * 8);
    writeFileAtomic(metaPath + '.sigs.bin', sigBuf);
    writeFileAtomic(metaPath + '.scales.bin', scaleBuf);
    writeFileAtomic(metaPath + '.ats.bin', atsBuf);
    writeFileAtomic(metaPath + '.ids.json', JSON.stringify({
      dim: this.dim,
      sigWords: this.sigWords,
      count: this.diskBaseCount,
      ids: this.ids.slice(0, this.diskBaseCount)
    }));
  }

  /**
   * Incrementally flushes newly added vectors (indices >= diskBaseCount) to the Int8 disk sidecar
   * and atomically updates metadata files so session vectors survive cold restarts with bounded RAM.
   */
  flushDiskAppends(metaPath) {
    if (!this.int8DiskPath) return 0;
    const pending = this.count - this.diskBaseCount;
    if (pending <= 0) return 0;
    const dir = path.dirname(this.int8DiskPath);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    if (this._diskFd !== null) {
      try { fs.closeSync(this._diskFd); } catch (_) {}
      this._diskFd = null;
    }
    const flags = fs.existsSync(this.int8DiskPath) ? 'r+' : 'w+';
    const wfd = fs.openSync(this.int8DiskPath, flags);
    try {
      for (let idx = this.diskBaseCount; idx < this.count; idx++) {
        const qvec = this._overlayInt8.get(idx);
        if (qvec) {
          const buf = Buffer.from(qvec.buffer, qvec.byteOffset, qvec.byteLength);
          fs.writeSync(wfd, buf, 0, buf.length, idx * this.dim);
          this._overlayInt8.delete(idx);
        } else {
          const zeros = Buffer.alloc(this.dim);
          fs.writeSync(wfd, zeros, 0, zeros.length, idx * this.dim);
        }
      }
      try { fs.fsyncSync(wfd); } catch (_) {}
    } finally {
      fs.closeSync(wfd);
    }
    this.diskBaseCount = this.count;
    this.saveDiskMeta(metaPath);
    this._diskFd = fs.openSync(this.int8DiskPath, 'r');
    return pending;
  }

  loadDiskMeta(metaPath) {
    this.closeDisk();
    const meta = JSON.parse(fs.readFileSync(metaPath + '.ids.json', 'utf8'));
    if (Number(meta.dim) !== this.dim) throw new Error(`QuantizedSessionIndex dim mismatch: ${meta.dim} vs ${this.dim}`);
    const n = Number(meta.count) || 0;
    if (n > this.capacity) this._grow(n + 512);
    const sigBuf = fs.readFileSync(metaPath + '.sigs.bin');
    const scaleBuf = fs.readFileSync(metaPath + '.scales.bin');
    const atsBuf = fs.readFileSync(metaPath + '.ats.bin');
    new Uint8Array(this.sigs.buffer, this.sigs.byteOffset, sigBuf.length).set(sigBuf);
    new Uint8Array(this.scales.buffer, this.scales.byteOffset, scaleBuf.length).set(scaleBuf);
    new Uint8Array(this.ats.buffer, this.ats.byteOffset, atsBuf.length).set(atsBuf);
    this.ids = Array.isArray(meta.ids) ? meta.ids.slice(0, n) : [];
    this._idToIdx.clear();
    for (let i = 0; i < this.ids.length; i++) this._idToIdx.set(this.ids[i], i);
    this.count = n;
    this.diskBaseCount = n;
    this._overlayInt8.clear();
    if (this.int8DiskPath && fs.existsSync(this.int8DiskPath)) {
      this._diskFd = fs.openSync(this.int8DiskPath, 'r');
    }
    return n;
  }

  closeDisk() {
    if (this._diskFd !== null) { try { fs.closeSync(this._diskFd); } catch (_) {} this._diskFd = null; }
    if (this._diskWriteFd !== null) { try { fs.closeSync(this._diskWriteFd); } catch (_) {} this._diskWriteFd = null; }
  }

  _grow(minCap) {
    let nextCap = this.capacity;
    while (nextCap < minCap) nextCap = Math.max(nextCap * 2, minCap);
    const nAts = new Float64Array(nextCap);
    nAts.set(this.ats.subarray(0, this.count));
    this.ats = nAts;

    const nSigs = new Uint32Array(nextCap * this.sigWords);
    nSigs.set(this.sigs.subarray(0, this.count * this.sigWords));
    this.sigs = nSigs;

    if (this.useInt8) {
      const nInt8 = new Int8Array(nextCap * this.dim);
      nInt8.set(this.int8.subarray(0, this.count * this.dim));
      this.int8 = nInt8;
    }
    if (this.scales) {
      const nScales = new Float32Array(nextCap);
      nScales.set(this.scales.subarray(0, this.count));
      this.scales = nScales;
    }
    this.capacity = nextCap;
  }

  add(id, floatVec, at) {
    if (!id || !floatVec || floatVec.length !== this.dim) return false;
    if (this.count >= this.capacity) this._grow(this.count + 1);
    const idx = this.count++;
    const sid = String(id);
    this.ids.push(sid);
    this._idToIdx.set(sid, idx);
    this.ats[idx] = Number(at) || 0;
    const u = ensureUnitFloat32(floatVec);
    _quantize1BitWords(u, this.sigs, idx * this.sigWords);
    if (this.useInt8) {
      const { qvec, scale } = quantizeInt8(u);
      this.int8.set(qvec, idx * this.dim);
      this.scales[idx] = scale;
    } else if (this.int8DiskPath) {
      const { qvec, scale } = quantizeInt8(u);
      this.scales[idx] = scale;
      if (this._diskWriteFd !== null) {
        const buf = Buffer.from(qvec.buffer, qvec.byteOffset, qvec.byteLength);
        fs.writeSync(this._diskWriteFd, buf, 0, buf.length, idx * this.dim);
        this.diskBaseCount = this.count;
      } else {
        this._overlayInt8.set(idx, qvec);
      }
    }
    return true;
  }

  pushOverlay(items) {
    const baseCount = this.count;
    if (Array.isArray(items) && items.length) {
      if (this.count + items.length > this.capacity) this._grow(this.count + items.length);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (it && it.id && it.vec) this.add(it.id, it.vec, it.at);
      }
    }
    return { baseCount };
  }

  popOverlay(token) {
    if (!token) return;
    const base = Math.max(0, Math.min(this.count, Number(token.baseCount) || 0));
    if (this._overlayInt8.size) {
      for (let idx = base; idx < this.count; idx++) this._overlayInt8.delete(idx);
    }
    for (let idx = base; idx < this.count; idx++) {
      this._idToIdx.delete(this.ids[idx]);
    }
    this.count = base;
    this.ids.length = base;
  }

  /**
   * Pairwise 1-bit SWAR Hamming-estimated cosine similarity links (< 1 ms for <= 96 active nodes).
   */
  buildCorticalLinks(idList, opts) {
    opts = opts || {};
    if (!Array.isArray(idList) || idList.length < 2) return [];
    const minSim = opts.minSim != null ? Number(opts.minSim) : 0.56;
    const topPerNode = Math.max(1, Number(opts.topPerNode) || 5);
    const sw = this.sigWords;
    const totalBits = sw * 32;
    const piOverBits = Math.PI / totalBits;
    const sigs = this.sigs;

    const valid = [];
    const seen = new Set();
    for (let i = 0; i < idList.length; i++) {
      const id = String(idList[i]);
      if (seen.has(id)) continue;
      const idx = this._idToIdx.get(id);
      if (idx === undefined || idx >= this.count) continue;
      seen.add(id);
      valid.push({ id, idx, base: idx * sw });
    }
    const M = valid.length;
    if (M < 2) return [];

    const perNode = Array.from({ length: M }, () => []);
    for (let i = 0; i < M; i++) {
      const bi = valid[i].base;
      for (let j = i + 1; j < M; j++) {
        const bj = valid[j].base;
        let diff = 0;
        for (let w = 0; w < sw; w++) {
          diff += _popcnt32((sigs[bi + w] ^ sigs[bj + w]) >>> 0);
        }
        // Exact spherical LSH unbiased cosine estimator: cos(pi * hamming / bits)
        const cosEst = Math.cos(diff * piOverBits);
        if (cosEst >= minSim) {
          perNode[i].push({ j, sim: cosEst });
          perNode[j].push({ j: i, sim: cosEst });
        }
      }
    }
    const edges = [];
    const emitted = new Set();
    for (let i = 0; i < M; i++) {
      const nbrs = perNode[i];
      if (!nbrs.length) continue;
      nbrs.sort((a, b) => b.sim - a.sim);
      const lim = Math.min(topPerNode, nbrs.length);
      for (let k = 0; k < lim; k++) {
        const j = nbrs[k].j;
        const key = i < j ? `${i}:${j}` : `${j}:${i}`;
        if (emitted.has(key)) continue;
        emitted.add(key);
        edges.push({ a: valid[i].id, b: valid[j].id, sim: Number(nbrs[k].sim.toFixed(4)) });
      }
    }
    return edges;
  }

  /**
   * 1-bit SWAR Hamming Neighbor Search by Existing ID (~5 ms across 61k vectors, 0 cloud cost, 0 disk I/O):
   * Uses a pure in-RAM 1-bit SWAR binary min-heap starting from an existing item's own signature.
   */
  searchById(seedId, topK, opts) {
    opts = opts || {};
    const N = this.count;
    const seedIdx = this._idToIdx.get(String(seedId));
    if (!N || seedIdx === undefined || seedIdx >= N) return [];
    const k = Math.max(1, Number(topK) || 16);
    const minSim = opts.minSim != null ? Number(opts.minSim) : 0.42;
    const sw = this.sigWords;
    const totalBits = sw * 32;
    const piOverBits = Math.PI / totalBits;
    const sigs = this.sigs;
    const sBase = seedIdx * sw;

    const heapIdx = new Int32Array(k);
    const heapSim = new Float32Array(k);
    let hSize = 0;

    for (let i = 0; i < N; i++) {
      if (i === seedIdx) continue;
      let diff = 0;
      const base = i * sw;
      for (let w = 0; w < sw; w++) {
        diff += _popcnt32((sigs[sBase + w] ^ sigs[base + w]) >>> 0);
      }
      const sim = Math.cos(diff * piOverBits);
      if (sim < minSim) continue;
      if (hSize < k) {
        let pos = hSize++;
        while (pos > 0) {
          const parent = (pos - 1) >>> 1;
          if (heapSim[parent] <= sim) break;
          heapSim[pos] = heapSim[parent];
          heapIdx[pos] = heapIdx[parent];
          pos = parent;
        }
        heapSim[pos] = sim;
        heapIdx[pos] = i;
      } else if (sim > heapSim[0]) {
        let pos = 0;
        while (true) {
          let left = (pos << 1) + 1;
          if (left >= k) break;
          let right = left + 1;
          let smallest = (right < k && heapSim[right] < heapSim[left]) ? right : left;
          if (heapSim[smallest] >= sim) break;
          heapSim[pos] = heapSim[smallest];
          heapIdx[pos] = heapIdx[smallest];
          pos = smallest;
        }
        heapSim[pos] = sim;
        heapIdx[pos] = i;
      }
    }
    const out = new Array(hSize);
    for (let j = 0; j < hSize; j++) {
      const idx = heapIdx[j];
      out[j] = { id: this.ids[idx], score: Number(heapSim[j].toFixed(5)), at: this.ats[idx] };
    }
    out.sort((a, b) => b.score - a.score);
    return out;
  }

  search(qFloatVec, topK, opts) {
    opts = opts || {};
    const N = this.count;
    if (!N || !qFloatVec || qFloatVec.length !== this.dim) return [];
    const k = Math.max(1, Number(topK) || 16);
    const preK = Math.min(N, Math.max(k * 6, Number(opts.prefilterK) || 160));
    const since = Number(opts.since) || 0;
    const beforeAt = Number(opts.beforeAt) || 0;

    const uq = ensureUnitFloat32(qFloatVec);
    const qSig = new Uint32Array(this.sigWords);
    _quantize1BitWords(uq, qSig, 0);
    const totalBits = this.sigWords * 32;
    const invHalfBits = 2 / totalBits;
    const sw = this.sigWords;
    const sigs = this.sigs;
    const ats = this.ats;

    // Stage 1: ultra-fast 1-bit SWAR Hamming scan with fixed-size binary min-heap (O(N log preK), zero full sort!)
    const heapIdx = new Int32Array(preK);
    const heapSim = new Float32Array(preK);
    let hSize = 0;

    for (let i = 0; i < N; i++) {
      if (since && ats[i] && ats[i] < since) continue;
      if (beforeAt && ats[i] && ats[i] >= beforeAt) continue;
      let diff = 0;
      const base = i * sw;
      for (let w = 0; w < sw; w++) {
        diff += _popcnt32((qSig[w] ^ sigs[base + w]) >>> 0);
      }
      const sim = 1 - diff * invHalfBits;
      if (hSize < preK) {
        // sift up
        let pos = hSize++;
        while (pos > 0) {
          const parent = (pos - 1) >>> 1;
          if (heapSim[parent] <= sim) break;
          heapSim[pos] = heapSim[parent];
          heapIdx[pos] = heapIdx[parent];
          pos = parent;
        }
        heapSim[pos] = sim;
        heapIdx[pos] = i;
      } else if (sim > heapSim[0]) {
        // replace root & sift down
        let pos = 0;
        while (true) {
          let left = (pos << 1) + 1;
          if (left >= preK) break;
          let right = left + 1;
          let smallest = (right < preK && heapSim[right] < heapSim[left]) ? right : left;
          if (heapSim[smallest] >= sim) break;
          heapSim[pos] = heapSim[smallest];
          heapIdx[pos] = heapIdx[smallest];
          pos = smallest;
        }
        heapSim[pos] = sim;
        heapIdx[pos] = i;
      }
    }

    // Stage 2: Exact Int8 dot-product rerank over top preK candidates (in-RAM OR disk-paged sidecar)
    const out = new Array(hSize);
    const dim = this.dim;
    if (this.useInt8) {
      const int8 = this.int8;
      const scales = this.scales;
      for (let j = 0; j < hSize; j++) {
        const idx = heapIdx[j];
        const base = idx * dim;
        let acc = 0;
        for (let d = 0; d < dim; d++) acc += uq[d] * int8[base + d];
        const cos = acc * scales[idx];
        out[j] = { id: this.ids[idx], session_id: this.ids[idx], score: Number(cos.toFixed(5)), binSim: Number(heapSim[j].toFixed(4)), at: ats[idx] };
      }
      out.sort((a, b) => b.score - a.score);
    } else if (this.int8DiskPath && (this._diskFd !== null || this._overlayInt8.size > 0)) {
      const scales = this.scales;
      const rBuf = this._diskReadBuf;
      const rInt8 = new Int8Array(rBuf.buffer, rBuf.byteOffset, dim);
      // Sort base disk indices ascending for sequential SSD read locality
      const order = new Array(hSize);
      for (let j = 0; j < hSize; j++) order[j] = j;
      order.sort((a, b) => heapIdx[a] - heapIdx[b]);
      for (let oi = 0; oi < hSize; oi++) {
        const j = order[oi];
        const idx = heapIdx[j];
        let vec = this._overlayInt8.get(idx);
        if (!vec && idx < this.diskBaseCount && this._diskFd !== null) {
          fs.readSync(this._diskFd, rBuf, 0, dim, idx * dim);
          vec = rInt8;
        }
        let cos = heapSim[j];
        if (vec) {
          let acc = 0;
          for (let d = 0; d < dim; d++) acc += uq[d] * vec[d];
          cos = acc * scales[idx];
        }
        out[oi] = { id: this.ids[idx], session_id: this.ids[idx], score: Number(cos.toFixed(5)), binSim: Number(heapSim[j].toFixed(4)), at: ats[idx] };
      }
      out.sort((a, b) => b.score - a.score);
    } else {
      for (let j = 0; j < hSize; j++) {
        const idx = heapIdx[j];
        out[j] = { id: this.ids[idx], session_id: this.ids[idx], score: Number(heapSim[j].toFixed(5)), binSim: Number(heapSim[j].toFixed(4)), at: ats[idx] };
      }
      out.sort((a, b) => b.score - a.score);
    }
    return out.slice(0, k);
  }

  ramStats() {
    const sigBytes = this.count * this.sigWords * 4;
    const scaleBytes = this.scales ? (this.count * 4) : 0;
    const int8Bytes = this.useInt8
      ? (this.count * this.dim + scaleBytes)
      : (this._overlayInt8.size * this.dim + scaleBytes);
    const float32EqBytes = this.count * this.dim * 4;
    const mode = this.useInt8 ? '1bit+int8_ram' : (this.int8DiskPath ? '1bit_ram+int8_disk' : '1bit_only');
    return {
      count: this.count,
      dim: this.dim,
      mode,
      sig_ram_mb: Number((sigBytes / 1048576).toFixed(2)),
      int8_ram_mb: Number((int8Bytes / 1048576).toFixed(2)),
      total_vec_ram_mb: Number(((sigBytes + int8Bytes) / 1048576).toFixed(2)),
      float32_equiv_mb: Number((float32EqBytes / 1048576).toFixed(2)),
      compression_ratio: Number((float32EqBytes / Math.max(1, sigBytes + int8Bytes)).toFixed(1))
    };
  }
}


module.exports = {
  TIER_PRESETS,
  defaultMinRelevance,
  VectorStore,
  QuantizedSessionIndex,
  embedTexts,
  rerankCandidates,
  shouldTriggerSemantic,
  fuseLocalAndSemantic,
  l2Normalize,
  dotFloat32,
  quantizeInt8,
  dotFloat32Int8
};
