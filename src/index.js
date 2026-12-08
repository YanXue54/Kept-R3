'use strict';
/**
 * Kept R3 · Zero-Dependency Local Conversational Memory & Retrieval Stack
 *
 * Combines:
 *   1) ShardedBlockStore + ShardedPostingIndex (monthly .pack SSD paging, 256B Bloom,
 *      1-bit multi-centroid Zone Maps, streaming K-way compaction, bounded LRU RAM, atomic writes)
 *   2) Bilingual (ZH + EN) 11-dim cognitive reranker + optional 1-bit SWAR / Disk-Paged Int8 QuantizedSessionIndex
 *   3) R3 Materialized Views: EntityTimelineIndex (df-gated + deduplicated) + DomainPreferenceLedger (10 domains)
 *      + ProgramAidedVerifier (deterministic JS count / sum / calendar day-delta reconciliation)
 *   4) ARVB (Adaptive Role-Asymmetric Verbosity Budgeting, MIT-licensed in src/core/presentation.js)
 *
 * Licensing (Layered):
 *   - src/core/presentation.js (ARVB): MIT License (see LICENSE-ARVB-MIT)
 *   - Remaining Kept R1-R3 code: PolyForm Noncommercial License 1.0.0 (see LICENSE)
 */
const fs = require('fs');
const path = require('path');

const atomicFs = require('./core/atomic_fs');
const tokenize = require('./core/tokenize');
const memory = require('./core/memory');
const vault = require('./core/vault');
const evolution = require('./core/evolution');
const shardPostings = require('./core/shard_postings');
const vector = require('./core/vector');
const blockStore = require('./core/block_store');
const materializedViews = require('./core/materialized_views');
const presentation = require('./core/presentation');
const { isMainThread } = require('worker_threads');
const KeptR3WorkerClient = isMainThread ? require('./worker_client').KeptR3WorkerClient : null;

const PREF_INTENT_RE = /(?:recommend|suggest|advice|tips\b|gift\b|ideas?\b|prefer|favorite|favourite|what\s+should\s+i|where\s+should\s+i|推荐|建议|喜欢|偏好|爱好|习惯)/i;

function parseDateMs(dateOrMs, fallbackMs) {
  if (typeof dateOrMs === 'number' && Number.isFinite(dateOrMs)) return dateOrMs;
  if (typeof dateOrMs === 'string' && dateOrMs.trim()) {
    const s = dateOrMs.trim();
    const iso = /^\d{4}-\d{2}-\d{2}$/.test(s) ? (s + 'T12:00:00Z') : s;
    const ms = Date.parse(iso);
    if (Number.isFinite(ms)) return ms;
  }
  return Number.isFinite(fallbackMs) ? fallbackMs : Date.now();
}

function normalizeBaseUrl(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

function parseJsonArrayOrObject(raw) {
  const s = String(raw || '').trim();
  if (!s) return null;
  const fenced = s.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : s;
  try { return JSON.parse(candidate); } catch (_) {}
  const sObj = candidate.indexOf('{');
  const eObj = candidate.lastIndexOf('}');
  if (sObj >= 0 && eObj > sObj) {
    try { return JSON.parse(candidate.slice(sObj, eObj + 1)); } catch (_) {}
  }
  const sArr = candidate.indexOf('[');
  const eArr = candidate.lastIndexOf(']');
  if (sArr >= 0 && eArr > sArr) {
    try { return JSON.parse(candidate.slice(sArr, eArr + 1)); } catch (_) {}
  }
  return null;
}

/**
 * Built-in zero-dependency OpenAI-compatible write-path atomic fact extractor (Node >= 18 native fetch).
 * Implements per-session chunking (anti-truncation) and strict source_turn_ids provenance anchoring.
 */
function createOpenAiExtractor(cfg) {
  cfg = cfg || {};
  const baseUrl = normalizeBaseUrl(cfg.baseUrl || 'https://api.openai.com/v1');
  const model = String(cfg.model || 'gpt-4o-mini').trim();
  const apiKey = cfg.apiKey ? String(cfg.apiKey).trim() : '';
  const timeoutMs = Math.max(2000, Number(cfg.timeoutMs) || 30000);
  const maxCharsPerChunk = Math.max(2000, Number(cfg.maxCharsPerChunk) || 12000);

  return async function extractSessionFacts(payload) {
    const turns = Array.isArray(payload && payload.turns) ? payload.turns : [];
    const sessionId = String((payload && payload.sessionId) || '');
    const sessionDate = String((payload && payload.date) || '');
    if (!turns.length) return [];

    // Split long sessions into bounded chunks so LLM output never truncates mid-JSON
    const chunks = [];
    let cur = [];
    let curChars = 0;
    for (let i = 0; i < turns.length; i++) {
      const t = turns[i];
      const line = `[${t.id}] (${t.date || sessionDate}) ${t.role}: ${String(t.text || '').trim()}`;
      if (cur.length && curChars + line.length > maxCharsPerChunk) {
        chunks.push(cur);
        cur = [];
        curChars = 0;
      }
      cur.push({ turn: t, line });
      curChars += line.length + 1;
    }
    if (cur.length) chunks.push(cur);

    const url = /\/chat\/completions$/i.test(baseUrl) ? baseUrl : `${baseUrl}/chat/completions`;
    const headers = { 'Content-Type': 'application/json' };
    if (apiKey) headers['Authorization'] = `Bearer ${apiKey}`;

    const allFacts = [];
    for (const ch of chunks) {
      const validIds = new Set(ch.map(x => String(x.turn.id)));
      const transcript = ch.map(x => x.line).join('\n');
      const systemPrompt = [
        'Extract concise atomic personal facts and user preferences from the conversation transcript.',
        'Return STRICT JSON: {"facts":[{"fact":"...","kind":"fact"|"preference","event_date":"YYYY-MM-DD","entities":["..."],"source_turn_ids":["..."]}]}.',
        'Every fact MUST cite exact source_turn_ids copied verbatim from the bracketed turn IDs in the transcript.',
        'Resolve relative dates using the turn date when unambiguous. Omit filler chatter.'
      ].join(' ');

      const resp = await fetch(url, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model,
          temperature: 0,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: `Session: ${sessionId} (${sessionDate})\n\n${transcript}` }
          ]
        }),
        signal: AbortSignal.timeout(timeoutMs)
      });
      if (!resp.ok) throw new Error(`Extractor HTTP ${resp.status}`);
      const json = await resp.json();
      const rawContent = json && json.choices && json.choices[0] && json.choices[0].message
        ? json.choices[0].message.content
        : '';
      const parsed = parseJsonArrayOrObject(rawContent);
      const rows = Array.isArray(parsed) ? parsed : (parsed && Array.isArray(parsed.facts) ? parsed.facts : []);
      for (const row of rows) {
        if (!row || !row.fact) continue;
        const cited = Array.isArray(row.source_turn_ids)
          ? row.source_turn_ids.map(String).filter(id => validIds.has(id))
          : [];
        allFacts.push({
          fact: String(row.fact).trim(),
          kind: row.kind === 'preference' ? 'preference' : 'fact',
          sessionId,
          date: sessionDate,
          eventDate: /^\d{4}-\d{2}-\d{2}$/.test(String(row.event_date || '')) ? String(row.event_date) : sessionDate,
          entities: Array.isArray(row.entities) ? row.entities.map(e => String(e || '').trim()).filter(Boolean) : [],
          sourceTurnIds: cited.length ? cited : ch.map(x => String(x.turn.id)).slice(0, 2)
        });
      }
    }
    return allFacts;
  };
}

class KeptR3 {
  /**
   * @param {object} [opts]
   * @param {string} [opts.dataDir] Directory for monthly .pack shards, postings, vectors, and facts ledger
   * @param {number} [opts.blockSize=200] Micro-block seal threshold
   * @param {number} [opts.selectiveMaxDf=42] Max corpus df for EntityTimelineIndex expansion
   * @param {number} [opts.maxFactsPerEntity=32] Max retained chronological facts per entity
   * @param {number} [opts.embeddingDim] Optional embedding dimension to enable disk-paged QuantizedSessionIndex
   * @param {Function} [opts.embedder] Optional async `(texts: string[]) => Promise<Array<Float32Array | number[]>>`
   * @param {Function} [opts.extractor] Optional async write-path fact extractor for `ingestSession()`
   */
  constructor(opts) {
    opts = opts || {};
    this.dataDir = path.resolve(opts.dataDir || path.join(process.cwd(), '.kept-r3-data'));
    fs.mkdirSync(this.dataDir, { recursive: true });

    this.store = new blockStore.ShardedBlockStore(path.join(this.dataDir, 'blocks'), {
      blockSize: opts.blockSize || 200,
      maxCachedBlocks: opts.maxCachedBlocks,
      usePostingIndex: opts.usePostingIndex !== false,
      preserveChronology: opts.preserveChronology !== false
    });

    this.timelines = new materializedViews.EntityTimelineIndex({
      selectiveMaxDf: opts.selectiveMaxDf || 42,
      maxFactsPerEntity: opts.maxFactsPerEntity || 32
    });
    this.preferences = new materializedViews.DomainPreferenceLedger();
    this.factsFile = path.join(this.dataDir, 'facts.jsonl');
    this.facts = [];
    this._factSeq = 1;

    // Optional QuantizedSessionIndex (1-bit SWAR in RAM + disk-paged Int8 sidecar)
    this.vectorsDir = path.join(this.dataDir, 'vectors');
    this.vectorMetaBase = path.join(this.vectorsDir, 'sessions');
    this.vectorInt8Path = path.join(this.vectorsDir, 'sessions.int8.bin');
    this.embeddingDim = opts.embeddingDim ? Math.max(32, Number(opts.embeddingDim)) : 0;
    this.embedder = typeof opts.embedder === 'function' ? opts.embedder : null;
    this.extractor = typeof opts.extractor === 'function' ? opts.extractor : null;
    this.sessionVectors = null;

    this._hydrateFactsFromDisk();
    this._hydrateVectorsFromDisk();
  }

  _hydrateFactsFromDisk() {
    if (!fs.existsSync(this.factsFile)) return;
    const raw = fs.readFileSync(this.factsFile, 'utf8');
    const parsed = atomicFs.parseJsonlSafe(raw);
    const rows = Array.isArray(parsed) ? parsed : (parsed && Array.isArray(parsed.items) ? parsed.items : []);
    for (let i = 0; i < rows.length; i++) {
      const f = rows[i];
      if (!f || !(f.fact || f.text)) continue;
      this.facts.push(f);
      this.timelines.addBaseFact(f);
      if (f.kind === 'preference') this.preferences.addBaseFact(f);
    }
    this.timelines.finalizeBase();
    this.preferences.finalizeBase();
    this._factSeq = this.facts.length + 1;
  }

  _hydrateVectorsFromDisk() {
    const idsPath = this.vectorMetaBase + '.ids.json';
    if (fs.existsSync(idsPath)) {
      try {
        const meta = JSON.parse(fs.readFileSync(idsPath, 'utf8'));
        const dim = Number(meta && meta.dim) || this.embeddingDim;
        if (dim >= 32) {
          this.embeddingDim = dim;
          this.sessionVectors = new vector.QuantizedSessionIndex(dim, { int8DiskPath: this.vectorInt8Path });
          this.sessionVectors.loadDiskMeta(this.vectorMetaBase);
          return;
        }
      } catch (_) {}
    }
    if (this.embeddingDim >= 32) {
      this.sessionVectors = new vector.QuantizedSessionIndex(this.embeddingDim, { int8DiskPath: this.vectorInt8Path });
    }
  }

  _ensureSessionVectors(dim) {
    const d = Math.max(32, Number(dim) || this.embeddingDim || 0);
    if (d < 32) return null;
    if (!this.sessionVectors) {
      this.embeddingDim = d;
      this.sessionVectors = new vector.QuantizedSessionIndex(d, { int8DiskPath: this.vectorInt8Path });
    }
    return this.sessionVectors;
  }

  /**
   * Indexes a session-level embedding into the disk-paged QuantizedSessionIndex (1-bit SWAR + Int8).
   */
  indexSessionVector(sessionId, vec, at, opts) {
    if (!sessionId || !vec || vec.length < 32) return false;
    const idx = this._ensureSessionVectors(vec.length);
    if (!idx || vec.length !== idx.dim) return false;
    const ok = idx.add(String(sessionId), vec, parseDateMs(at, Date.now()));
    if (ok && (!opts || opts.flush !== false)) {
      idx.flushDiskAppends(this.vectorMetaBase);
    }
    return ok;
  }

  /**
   * Appends a single verbatim conversational turn to the local sharded block store.
   */
  addTurn(turn, opts) {
    return this.addTurns([turn], opts);
  }

  /**
   * Batch-ingests verbatim conversational turns into monthly .pack micro-blocks + sharded BM25 index.
   * If turns include precomputed `vec` arrays and `sessionId`, also updates session-level QuantizedSessionIndex.
   */
  addTurns(turns, opts) {
    opts = opts || {};
    const list = Array.isArray(turns) ? turns : [turns];
    const normalized = [];
    const sessVecAccum = new Map(); // sid -> { sum: Float32Array, n, at }

    for (let i = 0; i < list.length; i++) {
      const t = list[i];
      if (!t || !t.text) continue;
      const at = parseDateMs(t.at != null ? t.at : t.date, Date.now());
      const date = t.date || tokenize.formatDateTag(at);
      const sid = t.sessionId || t.session_id;
      normalized.push({
        id: t.id,
        session_id: sid,
        at,
        date,
        role: (t.role === 'assistant' || t.role === 'her') ? 'assistant' : 'user',
        kind: t.kind || 'turn',
        domain: t.domain,
        text: String(t.text),
        entities: Array.isArray(t.entities) ? t.entities : undefined,
        S: t.S,
        E: t.E,
        valence: t.valence,
        vec: t.vec
      });
      if (sid && t.vec && t.vec.length >= 32) {
        let acc = sessVecAccum.get(String(sid));
        if (!acc) {
          acc = { sum: new Float32Array(t.vec.length), n: 0, at };
          sessVecAccum.set(String(sid), acc);
        }
        if (acc.sum.length === t.vec.length) {
          for (let d = 0; d < t.vec.length; d++) acc.sum[d] += Number(t.vec[d]) || 0;
          acc.n++;
          if (at > acc.at) acc.at = at;
        }
      }
    }

    const res = this.store.ingest(normalized, { flush: opts.flush !== false });
    if (sessVecAccum.size > 0) {
      let addedVecs = 0;
      for (const [sid, acc] of sessVecAccum.entries()) {
        if (acc.n <= 0) continue;
        const avg = vector.l2Normalize(acc.sum);
        if (this.indexSessionVector(sid, avg, acc.at, { flush: false })) addedVecs++;
      }
      if (addedVecs > 0 && opts.flush !== false && this.sessionVectors) {
        this.sessionVectors.flushDiskAppends(this.vectorMetaBase);
      }
    }
    return res;
  }

  _normalizeFact(factObj) {
    if (!factObj || !(factObj.fact || factObj.text)) return null;
    const at = parseDateMs(factObj.at != null ? factObj.at : (factObj.eventDate || factObj.event_date || factObj.date), Date.now());
    const dateTag = factObj.date || tokenize.formatDateTag(at);
    return {
      id: String(factObj.id || `f_${at.toString(36)}_${this._factSeq++}`),
      fact: String(factObj.fact || factObj.text).trim(),
      kind: factObj.kind || 'fact',
      session_id: String(factObj.sessionId || factObj.session_id || ''),
      event_date: String(factObj.eventDate || factObj.event_date || dateTag),
      recorded_date: String(factObj.recordedDate || factObj.recorded_date || dateTag),
      recorded_at: at,
      entities: Array.isArray(factObj.entities) ? factObj.entities : [],
      source_turn_ids: Array.isArray(factObj.sourceTurnIds || factObj.source_turn_ids)
        ? (factObj.sourceTurnIds || factObj.source_turn_ids) : []
    };
  }

  _indexFactInMemory(entry) {
    this.facts.push(entry);
    this.timelines.addBaseFact(entry);
    if (entry.kind === 'preference') {
      this.preferences.addBaseFact(entry);
    }
  }

  /**
   * Records a single atomic fact or user preference using incremental dirty-key sorting.
   */
  addFact(factObj, opts) {
    opts = opts || {};
    const entry = this._normalizeFact(factObj);
    if (!entry) return null;
    this._indexFactInMemory(entry);
    this.timelines.finalizeDirty();
    if (entry.kind === 'preference') this.preferences.finalizeDirty();
    if (opts.persist !== false) {
      atomicFs.appendJsonlSafe(this.factsFile, entry);
    }
    return entry;
  }

  /**
   * High-throughput batch ingestion for structured facts & preferences:
   *   - Indexes all facts into memory first;
   *   - Sorts ONLY the entity/domain buckets touched by this batch (one pass);
   *   - Performs ONE single crash-safe `appendJsonlSafe` write for the entire batch.
   */
  addFacts(facts, opts) {
    opts = opts || {};
    const list = Array.isArray(facts) ? facts : [facts];
    const entries = [];
    for (let i = 0; i < list.length; i++) {
      const entry = this._normalizeFact(list[i]);
      if (!entry) continue;
      this._indexFactInMemory(entry);
      entries.push(entry);
    }
    if (!entries.length) return entries;
    this.timelines.finalizeDirty();
    this.preferences.finalizeDirty();
    if (opts.persist !== false) {
      atomicFs.appendJsonlSafe(this.factsFile, entries);
    }
    return entries;
  }

  /**
   * Full write-path session ingestion:
   *   1) Stores verbatim turns into monthly `.pack` micro-blocks with deterministic turn IDs;
   *   2) Optionally computes & persists a session-level embedding via `opts.embedder || this.embedder`;
   *   3) Optionally runs `opts.extractor || this.extractor` to materialize L2 atomic facts & preferences
   *      with strict `source_turn_ids` provenance anchoring.
   */
  async ingestSession(turns, opts) {
    opts = opts || {};
    const rawList = Array.isArray(turns) ? turns : [turns];
    const sessionId = String(opts.sessionId || (rawList[0] && (rawList[0].sessionId || rawList[0].session_id)) || `sess_${Date.now().toString(36)}`);
    const fallbackAt = parseDateMs(opts.date || opts.at, Date.now());
    const sessionDate = opts.date || tokenize.formatDateTag(fallbackAt);

    const prepared = [];
    for (let i = 0; i < rawList.length; i++) {
      const t = rawList[i];
      if (!t || !t.text) continue;
      const at = parseDateMs(t.at != null ? t.at : (t.date || fallbackAt), fallbackAt);
      const date = t.date || tokenize.formatDateTag(at);
      prepared.push({
        id: String(t.id || `${sessionId}_t${i}`),
        sessionId,
        at,
        date,
        role: (t.role === 'assistant' || t.role === 'her') ? 'assistant' : 'user',
        kind: t.kind || 'turn',
        domain: t.domain,
        text: String(t.text),
        entities: Array.isArray(t.entities) ? t.entities : undefined,
        S: t.S,
        E: t.E,
        valence: t.valence,
        vec: t.vec
      });
    }
    if (!prepared.length) {
      return { sessionId, ingested: 0, blocksSealed: 0, factsAdded: 0, vectorIndexed: false, facts: [] };
    }

    const turnRes = this.addTurns(prepared, { flush: opts.flush !== false });

    let vectorIndexed = false;
    const embedFn = typeof opts.embedder === 'function' ? opts.embedder : this.embedder;
    if (embedFn) {
      const summaryText = prepared.map(t => `${t.role}: ${t.text}`).join('\n').slice(0, 3200);
      const vecs = await embedFn([summaryText], { isQuery: false, sessionId });
      if (Array.isArray(vecs) && vecs[0] && vecs[0].length >= 32) {
        vectorIndexed = this.indexSessionVector(sessionId, vecs[0], prepared[prepared.length - 1].at, { flush: opts.flush !== false });
      }
    }

    let addedFacts = [];
    const extractFn = typeof opts.extractor === 'function' ? opts.extractor : this.extractor;
    if (extractFn) {
      const extracted = await extractFn({ sessionId, date: sessionDate, turns: prepared });
      const validIds = new Set(prepared.map(t => t.id));
      const sanitized = [];
      for (const f of (Array.isArray(extracted) ? extracted : [])) {
        if (!f || !(f.fact || f.text)) continue;
        const src = Array.isArray(f.sourceTurnIds || f.source_turn_ids)
          ? (f.sourceTurnIds || f.source_turn_ids).map(String).filter(id => validIds.has(id))
          : [];
        sanitized.push(Object.assign({}, f, {
          sessionId: f.sessionId || f.session_id || sessionId,
          date: f.date || sessionDate,
          sourceTurnIds: src
        }));
      }
      if (sanitized.length) {
        addedFacts = this.addFacts(sanitized, { persist: opts.persist !== false });
      }
    }

    return {
      sessionId,
      ingested: turnRes.ingested,
      blocksSealed: turnRes.blocksSealed,
      factsAdded: addedFacts.length,
      vectorIndexed,
      facts: addedFacts
    };
  }

  /**
   * Logical tombstone: suppresses revoked/superseded record IDs without destructive pack rewrites.
   */
  tombstone(ids) {
    return this.store.tombstone(ids);
  }

  /**
   * Compacts posting segments via O(K) streaming K-way merge and physically reclaims tombstoned records.
   */
  compact() {
    return this.store.compactPostings();
  }

  /**
   * Returns corpus-wide speaker length-skew stats matching ARVB Paper Eq. (1).
   */
  getRoleStats(opts) {
    return this.store.getRoleStats(opts);
  }

  /**
   * Flushes all open write buffers, Zone Map headers, BM25 posting shards, and session vector sidecars to disk.
   */
  flush() {
    const sealed = this.store.flush();
    if (this.sessionVectors) {
      this.sessionVectors.flushDiskAppends(this.vectorMetaBase);
    }
    return sealed;
  }

  /**
   * Releases all cached read-only file descriptors across `.pack`, posting segments, and Int8 vector sidecars.
   */
  close() {
    this.store.close();
    if (this.sessionVectors && typeof this.sessionVectors.closeDisk === 'function') {
      this.sessionVectors.closeDisk();
    }
  }

  /**
   * End-to-end synchronous R3 + ARVB retrieval pipeline:
   *   ShardedBlockStore (4-Key + optional QuantizedSessionIndex dense hits + 11-dim ranker)
   *   -> EntityTimelineIndex (deduplicated) -> DomainPreferenceLedger
   *   -> ARVB token-cap budgeting (with corpus-wide roleStats) -> Deterministic Calendar Math scaffold.
   */
  retrieve(query, opts) {
    opts = opts || {};
    const t0 = process.hrtime.bigint();
    const q = String(query || '').trim();
    const budgetTokens = Math.max(400, Number(opts.budgetTokens || opts.maxTokens) || 3600);
    const limit = Math.max(4, Number(opts.limit) || 18);
    const refMs = parseDateMs(opts.nowMs || opts.refDate, Date.now());

    // Optional Key 2C Hybrid Dense Session Channel via local QuantizedSessionIndex
    let denseSessionHits = Array.isArray(opts.denseSessionHits) ? opts.denseSessionHits : null;
    if (!denseSessionHits && opts.queryVec && this.sessionVectors && this.sessionVectors.count > 0) {
      const topSess = Math.max(4, Number(opts.denseTopSessions) || 16);
      denseSessionHits = this.sessionVectors.search(opts.queryVec, topSess, {
        prefilterK: opts.densePrefilterK
      });
    }

    // 1. Sharded 4-Key local retrieval + optional dense session hits + 11-dim cognitive reranking
    const qRes = this.store.query(q, {
      limit,
      nowMs: refMs,
      maxBlocks: opts.maxBlocks || 8,
      fallbackBlocks: opts.fallbackBlocks || 20,
      useGravity: opts.useGravity !== false,
      gravityWeight: opts.gravityWeight != null ? opts.gravityWeight : 0.30,
      ranker: opts.ranker || 'full11',
      qVec: opts.queryVec,
      denseSessionHits: denseSessionHits || undefined,
      denseGate: opts.denseGate
    });
    const hits = Array.isArray(qRes && qRes.hits) ? qRes.hits : [];

    // 2. R3 Pillar 1: Selective df-gated Entity Timeline Expansion (with duplicate block elimination)
    const seedFacts = hits.slice(0, 6).map(h => ({
      id: h.id,
      fact: h.text,
      entities: h.entities || [],
      combScore: h.score || h._objScore || 0.5
    }));
    const tl = this.timelines.expandForQuery(q, seedFacts, {
      refMs,
      maxSiblings: opts.maxSiblings || 16,
      maxBlocks: opts.maxTimelineBlocks || 4
    });

    // 3. R3 Pillar 2: Life-Domain Preference Ledger (on preference intent or explicit flag)
    const wantPrefs = opts.includePreferences === true || (opts.includePreferences !== false && PREF_INTENT_RE.test(q));
    const prefRes = wantPrefs
      ? this.preferences.retrieveDomainCandidates(q, refMs, { limit: opts.maxPreferences || 10 })
      : { domains: [], candidates: [] };
    const prefCandidates = Array.isArray(prefRes) ? prefRes : (prefRes && prefRes.candidates ? prefRes.candidates : []);

    // 4. Group retrieved turns into session buckets and apply ARVB budgeting with corpus-wide roleStats
    const bySession = new Map();
    for (let i = 0; i < hits.length; i++) {
      const h = hits[i];
      const sid = h.session_id || h.date || h.blockId || `s_${i}`;
      let bucket = bySession.get(sid);
      if (!bucket) {
        bucket = { session_id: sid, date: h.date || tokenize.formatDateTag(h.at), score: h.score || 0.5, turns: [] };
        bySession.set(sid, bucket);
      }
      bucket.score = Math.max(bucket.score, h.score || 0.5);
      bucket.turns.push({ role: h.role || 'user', text: h.text, at: h.at });
    }
    const sessions = Array.from(bySession.values()).sort((a, b) => b.score - a.score);
    const turnBudget = Math.max(300, Math.round(budgetTokens * 0.68));
    const corpusRoleStats = opts.roleStats || this.store.getRoleStats({
      minTurnsPerRole: opts.minTurnsPerRole,
      minRho: opts.minRho,
      minAsstMean: opts.minAsstMean
    });
    const hasCorpusStats = corpusRoleStats && (corpusRoleStats.userTurns + corpusRoleStats.asstTurns) > 0;
    const packed = presentation.packBudgetedTurns(sessions, q, {
      maxTokens: turnBudget,
      overflowPolicy: opts.overflowPolicy || 'skip',
      roleStats: hasCorpusStats ? corpusRoleStats : undefined,
      forceArvb: opts.forceArvb,
      enableArvb: opts.enableArvb,
      minTurnsPerRole: opts.minTurnsPerRole
    });

    // 5. Assemble clean final context (Materialized Timelines + Preferences + ARVB Turns + Calendar Math)
    const prefBlock = prefCandidates.length
      ? '[Domain Preference Ledger]\n' + prefCandidates.slice(0, 8).map(p => `  * [${p.date || p.recorded_date || ''}] ${p.fact}`).join('\n')
      : '';
    const timelineBlock = tl.timelineBlocks.length ? tl.timelineBlocks.join('\n\n') : '';
    const datedItems = [
      ...tl.siblingFacts.map(f => ({ date: f.date || f.recorded_date, text: f.fact })),
      ...hits.map(h => ({ date: h.date || tokenize.formatDateTag(h.at), text: h.text }))
    ];
    const calendarMathObj = presentation.compilePairwiseCalendarMath
      ? presentation.compilePairwiseCalendarMath(q, datedItems, refMs)
      : { text: '', pairs: [], events: [] };
    const calendarMath = calendarMathObj && calendarMathObj.text ? String(calendarMathObj.text) : '';

    const assembled = presentation.assembleLeanContext({
      profilePrefix: prefBlock,
      spinePrefix: timelineBlock,
      midBlocks: [packed.text],
      computedMath: calendarMath
    }, { maxTokens: budgetTokens });

    const elapsedMs = Number((Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2));
    return {
      context: assembled.text,
      tokensEst: assembled.tokens_est,
      hits,
      timelines: tl.timelineBlocks,
      siblingFacts: tl.siblingFacts,
      matchedEntities: tl.matchedEntities,
      preferences: prefCandidates,
      packedTurns: packed,
      calendarMath,
      denseSessionHits: denseSessionHits || [],
      elapsedMs
    };
  }

  /**
   * Async retrieval helper: computes `queryVec` automatically via `opts.embedder || this.embedder`
   * when configured, then executes the full hybrid R3 + ARVB `retrieve()` pipeline.
   */
  async retrieveAsync(query, opts) {
    opts = opts || {};
    let queryVec = opts.queryVec || null;
    const embedFn = typeof opts.embedder === 'function' ? opts.embedder : this.embedder;
    if (!queryVec && embedFn && this.sessionVectors && this.sessionVectors.count > 0) {
      const vecs = await embedFn([String(query || '')], { isQuery: true });
      if (Array.isArray(vecs) && vecs[0] && vecs[0].length === this.sessionVectors.dim) {
        queryVec = vecs[0];
      }
    }
    return this.retrieve(query, Object.assign({}, opts, { queryVec }));
  }

  /**
   * R3 Pillar 3: Deterministic JS verification & arithmetic reconciliation for structured model output.
   */
  verifyAnswer(rawModelOutput) {
    return materializedViews.reconcileProgramAidedAnswer(rawModelOutput);
  }

  stats() {
    const bs = this.store.stats();
    return {
      dataDir: this.dataDir,
      blocks: bs.blocks,
      records: bs.records,
      packBytes: bs.pack_bytes,
      tombstones: bs.tombstones,
      roleStats: this.store.getRoleStats(),
      factsIndexed: this.facts.length,
      timelines: this.timelines.stats(),
      preferencesDomains: this.preferences.baseByDomain.size,
      totalPreferences: this.preferences.totalBasePrefs,
      sessionVectors: this.sessionVectors ? this.sessionVectors.ramStats() : null
    };
  }
}

module.exports = {
  KeptR3,
  KeptR3WorkerClient,
  createOpenAiExtractor,
  // Low-level core modules for custom pipelines & academic reproduction
  ShardedBlockStore: blockStore.ShardedBlockStore,
  DynamicMemoryGovernor: blockStore.DynamicMemoryGovernor,
  ShardedPostingIndex: shardPostings.ShardedPostingIndex,
  VectorStore: vector.VectorStore,
  QuantizedSessionIndex: vector.QuantizedSessionIndex,
  Vault: vault.Vault,
  VaultIndex: vault.VaultIndex,
  EntityTimelineIndex: materializedViews.EntityTimelineIndex,
  DomainPreferenceLedger: materializedViews.DomainPreferenceLedger,
  parseStructuredVerificationJson: materializedViews.parseStructuredVerificationJson,
  reconcileProgramAidedAnswer: materializedViews.reconcileProgramAidedAnswer,
  packBudgetedTurns: presentation.packBudgetedTurns,
  assembleLeanContext: presentation.assembleLeanContext,
  computeCorpusRoleSkew: presentation.computeCorpusRoleSkew,
  rankVaultCandidates: memory.rankVaultCandidates,
  // Full namespace modules
  core: {
    atomicFs,
    tokenize,
    memory,
    vault,
    evolution,
    shardPostings,
    vector,
    blockStore,
    materializedViews,
    presentation
  }
};
