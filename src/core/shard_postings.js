'use strict';
/**
 * Kept R2 · M4 Disk-Paged Sparse-Fence Posting Index (Zero External Dependencies)
 *
 * Eliminates BOTH:
 *   1) Monolithic RAM Collapse (O(N) JS inverted index exploding to ~1 GB at 100k verbose turns)
 *   2) Cross-Turn Bloom Union Dilution (200-turn micro-block Bloom union letting scattered distractor
 *      words outscore genuine single-turn multi-term co-occurrence)
 *
 * Architecture (LSM-style Immutable Segments + RocksDB-style Sparse Fence Lexicon):
 *   - On SSD (`<baseDir>/postings/`):
 *       * `seg_<id>.post`   : Tight 8-byte binary posting entries [u32 blockIdx, u16 localIdx, u8 tf, u8 meta]
 *       * `seg_<id>.lex`    : Sorted UTF-8 lexicon blocks (64 terms/block: `term\tpostOff\tpostCount\n`)
 *       * `seg_<id>.fences` : Tiny sparse fence index (1 entry per 64 terms: `firstTerm\toff\tlen\n`)
 *       * `segments.json`   : Segment manifest & global corpus stats (totalDocs, totalWordLen)
 *   - In RAM:
 *       * ONLY the sparse fence arrays (~150-250 KB at 100,000 verbose turns, O(V/64) — NEVER O(N) postings!)
 *   - At Query Time:
 *       * Binary-search sparse fences in RAM (0.002 ms) -> fs.readSync ONLY the ~1 KB lexicon block per query token
 *         -> fs.readSync ONLY the exact binary posting slice per query token -> tight TypedArray Okapi BM25 scoring
 *         -> returns exact Top-K (blockIdx, localIdx) records + exact corpus-wide dfMap in ~3-8 ms!
 */
const fs = require('fs');
const path = require('path');
const { tokenizeBilingual, annotateRelativeDates } = require('./tokenize');
const { writeJsonAtomic, writeFileAtomic } = require('./atomic_fs');

const FENCE_STRIDE = 64;
const ENTRY_BYTES = 8; // u32LE blockIdx + u16LE localIdx + u8 tf + u8 meta
const MAX_SEGMENTS_BEFORE_COMPACT = 8;
const STREAM_CHUNK_BYTES = 64 * 1024;
const MAX_CACHED_SEG_FDS = 16;

/**
 * UTF-8-safe bounded-RAM streaming reader for sorted `.lex` files (`term\toff\tcnt\n`).
 * Splits strictly on 0x0A newline bytes before decoding UTF-8, guaranteeing zero multi-byte splits.
 */
class LexStreamReader {
  constructor(filePath) {
    this.fd = fs.openSync(filePath, 'r');
    this.buf = Buffer.allocUnsafe(STREAM_CHUNK_BYTES);
    this.leftover = Buffer.alloc(0);
    this.eof = false;
    this.queue = [];
    this.qIdx = 0;
    this.current = null;
    this.advance();
  }

  _refill() {
    while (this.qIdx >= this.queue.length && !this.eof) {
      const n = fs.readSync(this.fd, this.buf, 0, STREAM_CHUNK_BYTES, null);
      if (n <= 0) {
        this.eof = true;
        if (this.leftover.length > 0) {
          const line = this.leftover.toString('utf8');
          this.leftover = Buffer.alloc(0);
          if (line) {
            this.queue = [line];
            this.qIdx = 0;
          }
        }
        return;
      }
      const chunk = this.leftover.length > 0
        ? Buffer.concat([this.leftover, this.buf.subarray(0, n)])
        : this.buf.subarray(0, n);
      const lastNl = chunk.lastIndexOf(0x0A);
      if (lastNl < 0) {
        this.leftover = Buffer.from(chunk);
        continue;
      }
      const complete = chunk.subarray(0, lastNl).toString('utf8');
      this.leftover = lastNl + 1 < chunk.length ? Buffer.from(chunk.subarray(lastNl + 1)) : Buffer.alloc(0);
      this.queue = complete.split('\n');
      this.qIdx = 0;
    }
  }

  advance() {
    while (true) {
      if (this.qIdx >= this.queue.length) {
        this._refill();
        if (this.qIdx >= this.queue.length) {
          this.current = null;
          return null;
        }
      }
      const ln = this.queue[this.qIdx++];
      if (!ln) continue;
      const p1 = ln.indexOf('\t');
      const p2 = p1 >= 0 ? ln.indexOf('\t', p1 + 1) : -1;
      if (p1 < 0 || p2 < 0) continue;
      this.current = {
        term: ln.slice(0, p1),
        off: Number(ln.slice(p1 + 1, p2)),
        cnt: Number(ln.slice(p2 + 1))
      };
      return this.current;
    }
  }

  close() {
    if (this.fd !== null) {
      try { fs.closeSync(this.fd); } catch (_) {}
      this.fd = null;
    }
  }
}

class BufferedFdWriter {
  constructor(filePath, capBytes) {
    this.filePath = filePath;
    this.fd = fs.openSync(filePath, 'w');
    this.buf = Buffer.allocUnsafe(capBytes || (256 * 1024));
    this.pos = 0;
    this.totalBytes = 0;
  }

  writeBuffer(src, start, len) {
    let s = start || 0;
    let rem = len != null ? len : (src.length - s);
    while (rem > 0) {
      const avail = this.buf.length - this.pos;
      if (rem <= avail) {
        src.copy(this.buf, this.pos, s, s + rem);
        this.pos += rem;
        this.totalBytes += rem;
        return;
      }
      if (avail > 0) {
        src.copy(this.buf, this.pos, s, s + avail);
        this.pos += avail;
        this.totalBytes += avail;
        s += avail;
        rem -= avail;
      }
      this.flush();
      if (rem >= this.buf.length) {
        fs.writeSync(this.fd, src, s, rem);
        this.totalBytes += rem;
        return;
      }
    }
  }

  flush() {
    if (this.pos > 0) {
      fs.writeSync(this.fd, this.buf, 0, this.pos);
      this.pos = 0;
    }
  }

  closeAndSync() {
    this.flush();
    try { fs.fsyncSync(this.fd); } catch (_) {}
    fs.closeSync(this.fd);
    this.fd = null;
  }

  abort() {
    if (this.fd !== null) {
      try { fs.closeSync(this.fd); } catch (_) {}
      this.fd = null;
    }
    try { fs.unlinkSync(this.filePath); } catch (_) {}
  }
}

// Precomputed 128-entry log-quantized document length LUT (avoids Math.pow inside hot scoring loops)
const DL_LUT = new Float32Array(128);
for (let i = 0; i < 128; i++) {
  DL_LUT[i] = Math.max(1, Math.pow(2, i / 12) - 1);
}

function encodeMeta(isUser, wordLen) {
  const dlBucket = Math.min(127, Math.max(0, Math.round(Math.log2(1 + Math.max(0, wordLen)) * 12)));
  return ((dlBucket & 0x7F) << 1) | (isUser ? 1 : 0);
}

function binarySearchFence(fences, term) {
  let lo = 0;
  let hi = fences.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const fTerm = fences[mid].t;
    if (fTerm <= term) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function extractRecordIndexTokens(rec) {
  const toks = tokenizeBilingual(String(rec.text || ''));
  if (rec.at) {
    const rel = annotateRelativeDates(rec.text, rec.at);
    if (rel && rel.dateTokens && rel.dateTokens.length) {
      for (let i = 0; i < rel.dateTokens.length; i++) toks.push(rel.dateTokens[i]);
    }
  }
  if (Array.isArray(rec.entities) && rec.entities.length) {
    for (let i = 0; i < rec.entities.length; i++) {
      const ek = String(rec.entities[i] || '').trim().toLowerCase();
      if (ek.length >= 2) toks.push(ek);
    }
  }
  return toks;
}

function loadFenceFile(fencePath) {
  if (!fs.existsSync(fencePath)) return [];
  const raw = fs.readFileSync(fencePath, 'utf8');
  const lines = raw.split('\n');
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (!ln) continue;
    const p1 = ln.indexOf('\t');
    if (p1 < 0) continue;
    const p2 = ln.indexOf('\t', p1 + 1);
    if (p2 < 0) continue;
    out.push({
      t: ln.slice(0, p1),
      off: Number(ln.slice(p1 + 1, p2)),
      len: Number(ln.slice(p2 + 1))
    });
  }
  return out;
}

function writeSegmentFiles(dir, segId, sortedTerms, postingsMap) {
  fs.mkdirSync(dir, { recursive: true });
  const postFile = `seg_${segId}.post`;
  const lexFile = `seg_${segId}.lex`;
  const fenceFile = `seg_${segId}.fences`;
  const postPath = path.join(dir, postFile);
  const lexPath = path.join(dir, lexFile);
  const fencePath = path.join(dir, fenceFile);

  // Calculate exact posting bytes upfront for single clean write
  let totalEntries = 0;
  for (let i = 0; i < sortedTerms.length; i++) {
    totalEntries += (postingsMap.get(sortedTerms[i]).length >>> 2);
  }
  const postBuf = Buffer.allocUnsafe(totalEntries * ENTRY_BYTES);
  const lexChunks = [];
  const fences = [];
  const fenceLines = [];

  let postOff = 0;
  let lexOff = 0;
  let curLexLines = [];
  let curFirstTerm = '';

  const flushLexBlock = () => {
    if (!curLexLines.length) return;
    const blkBuf = Buffer.from(curLexLines.join('\n') + '\n', 'utf8');
    lexChunks.push(blkBuf);
    fences.push({ t: curFirstTerm, off: lexOff, len: blkBuf.length });
    fenceLines.push(`${curFirstTerm}\t${lexOff}\t${blkBuf.length}`);
    lexOff += blkBuf.length;
    curLexLines = [];
    curFirstTerm = '';
  };

  for (let i = 0; i < sortedTerms.length; i++) {
    const term = sortedTerms[i];
    const arr = postingsMap.get(term); // flat quads: [blockIdx, localIdx, tf, meta, ...]
    const count = arr.length >>> 2;
    const startPostOff = postOff;

    for (let j = 0; j < arr.length; j += 4) {
      postBuf.writeUInt32LE(arr[j] >>> 0, postOff);
      postBuf.writeUInt16LE(arr[j + 1] & 0xFFFF, postOff + 4);
      postBuf[postOff + 6] = Math.min(255, Math.max(1, arr[j + 2]));
      postBuf[postOff + 7] = arr[j + 3] & 0xFF;
      postOff += ENTRY_BYTES;
    }

    if (!curLexLines.length) curFirstTerm = term;
    curLexLines.push(`${term}\t${startPostOff}\t${count}`);
    if (curLexLines.length >= FENCE_STRIDE) flushLexBlock();
  }
  flushLexBlock();

  writeFileAtomic(postPath, postBuf);
  const lexBuf = lexChunks.length ? Buffer.concat(lexChunks) : Buffer.alloc(0);
  writeFileAtomic(lexPath, lexBuf);
  writeFileAtomic(fencePath, fenceLines.length ? (fenceLines.join('\n') + '\n') : '', 'utf8');

  return {
    meta: {
      id: segId,
      postFile,
      lexFile,
      fenceFile,
      termCount: sortedTerms.length,
      entryCount: totalEntries,
      postBytes: postBuf.length,
      lexBytes: lexBuf.length,
      fenceCount: fences.length
    },
    fences
  };
}

class ShardedPostingIndex {
  constructor(dir) {
    this.dir = path.resolve(dir);
    this.manifestFile = path.join(this.dir, 'segments.json');
    this.nextSegId = 1;
    this.totalDocs = 0;
    this.totalWordLen = 0;
    this.segments = []; // [{ meta, fences, dir, blockIdxOffset }]
    this._overlays = []; // mounted read-only external segments
    this._overlayDocs = 0;
    this._overlayWordLen = 0;
    this._loaded = false;

    // Pending write buffer (flushed into immutable segment on flush() or threshold)
    this._pending = new Map(); // term -> [blockIdx, localIdx, tf, meta, ...]
    this._pendingDocs = 0;
    this._pendingWordLen = 0;
    this._pendingBlocks = 0;
    this._fdPool = new Map(); // `${dir}::${id}` -> { lexFd, postFd }
  }

  _segPoolKey(seg) {
    return `${seg.dir}::${seg.meta.id}`;
  }

  _getSegFds(seg) {
    const key = this._segPoolKey(seg);
    let pair = this._fdPool.get(key);
    if (pair) {
      this._fdPool.delete(key);
      this._fdPool.set(key, pair);
      return pair;
    }
    while (this._fdPool.size >= MAX_CACHED_SEG_FDS) {
      const oldestKey = this._fdPool.keys().next().value;
      const old = this._fdPool.get(oldestKey);
      this._fdPool.delete(oldestKey);
      if (old) {
        try { fs.closeSync(old.lexFd); } catch (_) {}
        try { fs.closeSync(old.postFd); } catch (_) {}
      }
    }
    const lexFd = fs.openSync(path.join(seg.dir, seg.meta.lexFile), 'r');
    let postFd;
    try {
      postFd = fs.openSync(path.join(seg.dir, seg.meta.postFile), 'r');
    } catch (e) {
      try { fs.closeSync(lexFd); } catch (_) {}
      throw e;
    }
    pair = { lexFd, postFd };
    this._fdPool.set(key, pair);
    return pair;
  }

  _closeSegFds(segs) {
    for (const seg of (segs || [])) {
      const key = this._segPoolKey(seg);
      const pair = this._fdPool.get(key);
      if (pair) {
        this._fdPool.delete(key);
        try { fs.closeSync(pair.lexFd); } catch (_) {}
        try { fs.closeSync(pair.postFd); } catch (_) {}
      }
    }
  }

  /**
   * Releases all cached read-only segment file descriptors (safe to call before shutdown or directory cleanup).
   */
  close() {
    for (const pair of this._fdPool.values()) {
      try { fs.closeSync(pair.lexFd); } catch (_) {}
      try { fs.closeSync(pair.postFd); } catch (_) {}
    }
    this._fdPool.clear();
  }

  _cleanupOrphanFiles() {
    try {
      if (!fs.existsSync(this.dir)) return;
      const activeFiles = new Set(['segments.json']);
      for (const s of this.segments) {
        if (s && s.meta) {
          activeFiles.add(s.meta.postFile);
          activeFiles.add(s.meta.lexFile);
          activeFiles.add(s.meta.fenceFile);
        }
      }
      for (const name of fs.readdirSync(this.dir)) {
        if (activeFiles.has(name)) continue;
        if (/^seg_\d+\.(?:post|lex|fences)(?:\.tmp.*)?$/i.test(name) || /\.tmp\.\d+\.\d+$/i.test(name)) {
          try { fs.unlinkSync(path.join(this.dir, name)); } catch (_) {}
        }
      }
    } catch (_) {}
  }

  _ensureLoaded() {
    if (this._loaded) return;
    this._loaded = true;
    try {
      if (!fs.existsSync(this.manifestFile)) return;
      const raw = JSON.parse(fs.readFileSync(this.manifestFile, 'utf8'));
      if (!raw || typeof raw !== 'object') return;
      this.nextSegId = Number(raw.nextSegId) || 1;
      this.totalDocs = Number(raw.totalDocs) || 0;
      this.totalWordLen = Number(raw.totalWordLen) || 0;
      if (Array.isArray(raw.segments)) {
        for (const m of raw.segments) {
          if (!m || !m.fenceFile) continue;
          const fences = loadFenceFile(path.join(this.dir, m.fenceFile));
          this.segments.push({ meta: m, fences, dir: this.dir, blockIdxOffset: 0 });
        }
      }
      this._cleanupOrphanFiles();
    } catch (_) {}
  }

  _saveManifest() {
    fs.mkdirSync(this.dir, { recursive: true });
    writeJsonAtomic(this.manifestFile, {
      schema: 'kept-r2-postings-v1',
      nextSegId: this.nextSegId,
      totalDocs: this.totalDocs,
      totalWordLen: this.totalWordLen,
      segments: this.segments.map(s => s.meta)
    });
  }

  segmentCount() {
    this._ensureLoaded();
    return this.segments.length + this._overlays.length;
  }

  /**
   * Indexes one sealed micro-block's records into the pending write buffer.
   * Auto-flushes every 80 blocks (~16,000 turns) so ingest RAM remains strictly bounded even at 1M records.
   */
  addSealedBlock(blockIdx, records) {
    this._ensureLoaded();
    if (!Array.isArray(records) || !records.length) return;
    for (let localIdx = 0; localIdx < records.length; localIdx++) {
      const rec = records[localIdx];
      if (!rec || !rec.text) continue;
      const toks = extractRecordIndexTokens(rec);
      const wordLen = toks.length;
      const isUser = !(rec.role === 'assistant' || rec.role === 'her');
      const meta = encodeMeta(isUser, wordLen);
      this._pendingDocs++;
      this._pendingWordLen += wordLen;

      if (!wordLen) continue;
      const tfMap = new Map();
      for (let i = 0; i < wordLen; i++) {
        const tk = toks[i];
        if (tk.length < 2 || tk.length > 48) continue;
        tfMap.set(tk, (tfMap.get(tk) || 0) + 1);
      }
      for (const [term, tf] of tfMap.entries()) {
        let arr = this._pending.get(term);
        if (!arr) { arr = []; this._pending.set(term, arr); }
        arr.push(blockIdx, localIdx, Math.min(255, tf), meta);
      }
    }
    this._pendingBlocks++;
    if (this._pendingBlocks >= 80) {
      this.flush();
    }
  }

  flush() {
    this._ensureLoaded();
    if (this._pendingDocs === 0 && this._pending.size === 0) return false;
    const sortedTerms = Array.from(this._pending.keys()).sort();
    const segId = this.nextSegId++;
    const built = writeSegmentFiles(this.dir, segId, sortedTerms, this._pending);
    this.segments.push({ meta: built.meta, fences: built.fences, dir: this.dir, blockIdxOffset: 0 });
    this.totalDocs += this._pendingDocs;
    this.totalWordLen += this._pendingWordLen;
    this._pending.clear();
    this._pendingDocs = 0;
    this._pendingWordLen = 0;
    this._pendingBlocks = 0;

    if (this.segments.length > MAX_SEGMENTS_BEFORE_COMPACT) {
      this.compact();
    } else {
      this._saveManifest();
    }
    return true;
  }

  /**
   * Streaming K-Way Merge Compaction (O(K) RAM, never loads full .lex or .post into heap!):
   *   - Streams sorted `.lex` files from all K base segments in 64 KB chunks;
   *   - Streams raw 8-byte `.post` slices in 64 KB chunks directly into `.tmp` output buffers;
   *   - Optionally reclaims tombstoned records (`opts.isDropped(blockIdx, localIdx)` or `opts.dropKeys` Set)
   *     and updates `totalDocs` / `totalWordLen` accurately;
   *   - Calls `fsyncSync` + atomic rename + atomic `segments.json` swap before unlinking old segments.
   */
  compact(opts) {
    this._ensureLoaded();
    opts = opts || {};
    const dropSet = opts.dropKeys instanceof Set && opts.dropKeys.size > 0 ? opts.dropKeys : null;
    const isDropped = typeof opts.isDropped === 'function'
      ? opts.isDropped
      : (dropSet ? ((bIdx, lIdx) => dropSet.has(bIdx * 65536 + lIdx)) : null);
    if (this.segments.length <= 1 && !isDropped) return false;
    if (!this.segments.length) return false;

    const oldSegs = this.segments.slice();
    this._closeSegFds(oldSegs);

    const segId = this.nextSegId++;
    const postFile = `seg_${segId}.post`;
    const lexFile = `seg_${segId}.lex`;
    const fenceFile = `seg_${segId}.fences`;
    const tmpTag = `.tmp.${process.pid}.${segId}`;
    const postTmp = path.join(this.dir, postFile + tmpTag);
    const lexTmp = path.join(this.dir, lexFile + tmpTag);
    const fenceTmp = path.join(this.dir, fenceFile + tmpTag);
    const postFinal = path.join(this.dir, postFile);
    const lexFinal = path.join(this.dir, lexFile);
    const fenceFinal = path.join(this.dir, fenceFile);

    fs.mkdirSync(this.dir, { recursive: true });
    const cursors = [];
    const postWriter = new BufferedFdWriter(postTmp, 256 * 1024);
    const lexWriter = new BufferedFdWriter(lexTmp, 64 * 1024);
    const ioBuf = Buffer.allocUnsafe(STREAM_CHUNK_BYTES);
    const filterBuf = isDropped ? Buffer.allocUnsafe(STREAM_CHUNK_BYTES) : null;
    const droppedDocDl = isDropped ? new Map() : null;

    const fences = [];
    const fenceLines = [];
    let curLexLines = [];
    let curFirstTerm = '';
    let lexOff = 0;
    let termCount = 0;
    let totalEntries = 0;

    const flushLexBlock = () => {
      if (!curLexLines.length) return;
      const blkBuf = Buffer.from(curLexLines.join('\n') + '\n', 'utf8');
      lexWriter.writeBuffer(blkBuf, 0, blkBuf.length);
      fences.push({ t: curFirstTerm, off: lexOff, len: blkBuf.length });
      fenceLines.push(`${curFirstTerm}\t${lexOff}\t${blkBuf.length}`);
      lexOff += blkBuf.length;
      curLexLines = [];
      curFirstTerm = '';
    };

    try {
      for (const seg of oldSegs) {
        const lexPath = path.join(seg.dir, seg.meta.lexFile);
        const postPath = path.join(seg.dir, seg.meta.postFile);
        if (!fs.existsSync(lexPath) || !fs.existsSync(postPath)) continue;
        const reader = new LexStreamReader(lexPath);
        const postFd = fs.openSync(postPath, 'r');
        cursors.push({ reader, postFd });
      }

      while (true) {
        let minTerm = null;
        for (let i = 0; i < cursors.length; i++) {
          const cur = cursors[i].reader.current;
          if (cur && (minTerm === null || cur.term < minTerm)) {
            minTerm = cur.term;
          }
        }
        if (minTerm === null) break;

        const startPostOff = postWriter.totalBytes;
        let emittedCount = 0;

        for (let i = 0; i < cursors.length; i++) {
          const c = cursors[i];
          while (c.reader.current && c.reader.current.term === minTerm) {
            const { off, cnt } = c.reader.current;
            let remBytes = cnt * ENTRY_BYTES;
            let filePos = off;
            while (remBytes > 0) {
              const want = Math.min(remBytes, Math.floor(STREAM_CHUNK_BYTES / ENTRY_BYTES) * ENTRY_BYTES);
              const nRead = fs.readSync(c.postFd, ioBuf, 0, want, filePos);
              if (nRead <= 0) break;
              const validBytes = Math.floor(nRead / ENTRY_BYTES) * ENTRY_BYTES;
              if (!isDropped) {
                postWriter.writeBuffer(ioBuf, 0, validBytes);
                emittedCount += (validBytes / ENTRY_BYTES);
              } else {
                let fPos = 0;
                for (let p = 0; p < validBytes; p += ENTRY_BYTES) {
                  const bIdx = ioBuf.readUInt32LE(p);
                  const lIdx = ioBuf.readUInt16LE(p + 4);
                  if (isDropped(bIdx, lIdx)) {
                    const dk = bIdx * 65536 + lIdx;
                    if (!droppedDocDl.has(dk)) {
                      droppedDocDl.set(dk, Math.round(DL_LUT[ioBuf[p + 7] >>> 1]));
                    }
                    continue;
                  }
                  ioBuf.copy(filterBuf, fPos, p, p + ENTRY_BYTES);
                  fPos += ENTRY_BYTES;
                  emittedCount++;
                }
                if (fPos > 0) postWriter.writeBuffer(filterBuf, 0, fPos);
              }
              filePos += validBytes;
              remBytes -= validBytes;
            }
            c.reader.advance();
          }
        }

        if (emittedCount > 0) {
          if (!curLexLines.length) curFirstTerm = minTerm;
          curLexLines.push(`${minTerm}\t${startPostOff}\t${emittedCount}`);
          if (curLexLines.length >= FENCE_STRIDE) flushLexBlock();
          termCount++;
          totalEntries += emittedCount;
        }
      }

      flushLexBlock();
      postWriter.closeAndSync();
      lexWriter.closeAndSync();
      const fenceText = fenceLines.length ? (fenceLines.join('\n') + '\n') : '';
      const fFd = fs.openSync(fenceTmp, 'w');
      try {
        fs.writeSync(fFd, fenceText, 0, 'utf8');
        try { fs.fsyncSync(fFd); } catch (_) {}
      } finally {
        fs.closeSync(fFd);
      }

      for (const c of cursors) {
        c.reader.close();
        try { fs.closeSync(c.postFd); } catch (_) {}
      }

      fs.renameSync(postTmp, postFinal);
      fs.renameSync(lexTmp, lexFinal);
      fs.renameSync(fenceTmp, fenceFinal);

      if (opts.liveTotalDocs != null && Number.isFinite(Number(opts.liveTotalDocs))) {
        this.totalDocs = Math.max(0, Number(opts.liveTotalDocs));
        if (opts.liveTotalWordLen != null && Number.isFinite(Number(opts.liveTotalWordLen))) {
          this.totalWordLen = Math.max(0, Number(opts.liveTotalWordLen));
        }
      } else if (droppedDocDl && droppedDocDl.size > 0) {
        let dlSub = 0;
        for (const dl of droppedDocDl.values()) dlSub += dl;
        this.totalDocs = Math.max(0, this.totalDocs - droppedDocDl.size);
        this.totalWordLen = Math.max(0, this.totalWordLen - dlSub);
      }

      this.segments = [{
        meta: {
          id: segId,
          postFile,
          lexFile,
          fenceFile,
          termCount,
          entryCount: totalEntries,
          postBytes: postWriter.totalBytes,
          lexBytes: lexWriter.totalBytes,
          fenceCount: fences.length
        },
        fences,
        dir: this.dir,
        blockIdxOffset: 0
      }];
      this._saveManifest();

      for (const seg of oldSegs) {
        for (const f of [seg.meta.postFile, seg.meta.lexFile, seg.meta.fenceFile]) {
          try { fs.unlinkSync(path.join(seg.dir, f)); } catch (_) {}
        }
      }
      return true;
    } catch (err) {
      for (const c of cursors) {
        try { c.reader.close(); } catch (_) {}
        try { fs.closeSync(c.postFd); } catch (_) {}
      }
      postWriter.abort();
      lexWriter.abort();
      try { fs.unlinkSync(fenceTmp); } catch (_) {}
      throw err;
    }
  }

  /**
   * Mounts a read-only external ShardedPostingIndex (e.g. isolated per-question overlay or secondary archive)
   * with a blockIdx offset. Zero mutation to base segment files!
   */
  mountOverlay(otherIdx, blockIdxOffset) {
    this._ensureLoaded();
    if (!otherIdx) return null;
    otherIdx._ensureLoaded();
    const offset = Number(blockIdxOffset) || 0;
    const handle = {
      segs: otherIdx.segments.map(s => ({
        meta: s.meta,
        fences: s.fences,
        dir: s.dir,
        blockIdxOffset: offset
      })),
      totalDocs: otherIdx.totalDocs,
      totalWordLen: otherIdx.totalWordLen
    };
    for (const s of handle.segs) this._overlays.push(s);
    this._overlayDocs += handle.totalDocs;
    this._overlayWordLen += handle.totalWordLen;
    return handle;
  }

  unmountOverlay(handle) {
    if (!handle || !Array.isArray(handle.segs)) return;
    this._closeSegFds(handle.segs);
    const set = new Set(handle.segs);
    this._overlays = this._overlays.filter(s => !set.has(s));
    this._overlayDocs = Math.max(0, this._overlayDocs - (handle.totalDocs || 0));
    this._overlayWordLen = Math.max(0, this._overlayWordLen - (handle.totalWordLen || 0));
  }

  /**
   * Exact Record-Level Disk-Paged Okapi BM25 + Coverage Search across ALL sealed blocks (100k-10M records):
   *   - Reads ONLY the ~1 KB lexicon block and binary posting slice for each query token!
   *   - Returns exact Top-K `{ blockIdx, localIdx, score, bm25, coverage, matchedTerms }` + exact corpus `dfMap`.
   */
  search(queryTokens, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const qToks = Array.from(new Set((Array.isArray(queryTokens) ? queryTokens : []).filter(t => t && t.length >= 2)));
    const allSegs = this._overlays.length ? this.segments.concat(this._overlays) : this.segments;
    let N = this.totalDocs + this._overlayDocs;
    let totalW = this.totalWordLen + this._overlayWordLen;
    if (opts.extraDocs) N += Number(opts.extraDocs);
    if (opts.extraWordLen) totalW += Number(opts.extraWordLen);
    if (!qToks.length || !allSegs.length || N <= 0) {
      return { hits: [], dfMap: new Map(), N, avgdl: 20, diskReadBytes: 0, segmentsScanned: 0 };
    }

    const avgdl = Math.max(1, totalW / Math.max(1, N));
    const topK = Math.max(8, Number(opts.topK) || 64);
    const blockFilter = typeof opts.blockFilter === 'function' ? opts.blockFilter : null;
    const k1 = 1.5;
    const b = 0.75;

    // Reuse bounded read-only FD pool for immutable segments (zero open/close churn per query)
    const opened = [];
    let diskReadBytes = 0;
    for (let si = 0; si < allSegs.length; si++) {
      const seg = allSegs[si];
      if (!seg.fences || !seg.fences.length) continue;
      const pair = this._getSegFds(seg);
      opened.push({ seg, lexFd: pair.lexFd, postFd: pair.postFd });
    }
    if (!opened.length) {
      return { hits: [], dfMap: new Map(), N, avgdl, diskReadBytes: 0, segmentsScanned: 0 };
    }

    // Phase 1: Look up exact (postOff, postCount) in every segment's sparse fence lexicon
    const dfMap = new Map();
    const termLookups = []; // [{ term, totalDf, slices: [{ op, off, count }] }]
    let maxPossibleIdf = 0;

    for (let qi = 0; qi < qToks.length; qi++) {
      const term = qToks[qi];
      let totalDf = 0;
      const slices = [];
      for (let oi = 0; oi < opened.length; oi++) {
        const op = opened[oi];
        const fi = binarySearchFence(op.seg.fences, term);
        if (fi < 0) continue;
        const fence = op.seg.fences[fi];
        const lBuf = Buffer.allocUnsafe(fence.len);
        const nRead = fs.readSync(op.lexFd, lBuf, 0, fence.len, fence.off);
        diskReadBytes += nRead;
        const lines = lBuf.subarray(0, nRead).toString('utf8').split('\n');
        for (let li = 0; li < lines.length; li++) {
          const ln = lines[li];
          if (!ln) continue;
          const p1 = ln.indexOf('\t');
          if (p1 < 0) continue;
          const tStr = ln.slice(0, p1);
          if (tStr === term) {
            const p2 = ln.indexOf('\t', p1 + 1);
            if (p2 > p1) {
              const pOff = Number(ln.slice(p1 + 1, p2));
              const pCnt = Number(ln.slice(p2 + 1));
              if (pCnt > 0) {
                totalDf += pCnt;
                slices.push({ op, off: pOff, count: pCnt });
              }
            }
            break;
          }
          if (tStr > term) break;
        }
      }
      dfMap.set(term, totalDf);
      const idf = Math.log(1 + (N - totalDf + 0.5) / (totalDf + 0.5));
      maxPossibleIdf += idf;
      if (totalDf > 0) termLookups.push({ term, totalDf, idf, slices });
    }

    if (!termLookups.length) {
      return { hits: [], dfMap, N, avgdl, diskReadBytes, segmentsScanned: opened.length };
    }

    // Phase 2: Read ONLY the exact binary posting slices for query tokens and score records in a tight loop!
    const bm25Scores = new Map();
    const matchedCnt = new Map();

    for (let ti = 0; ti < termLookups.length; ti++) {
      const tl = termLookups[ti];
      const idf = tl.idf;
      for (let si = 0; si < tl.slices.length; si++) {
        const sl = tl.slices[si];
        const byteLen = sl.count * ENTRY_BYTES;
        const pBuf = Buffer.allocUnsafe(byteLen);
        let got = 0;
        while (got < byteLen) {
          const n = fs.readSync(sl.op.postFd, pBuf, got, byteLen - got, sl.off + got);
          if (n <= 0) break;
          got += n;
        }
        diskReadBytes += got;
        const blkOff = sl.op.seg.blockIdxOffset || 0;
        const entries = Math.floor(got / ENTRY_BYTES);

        for (let e = 0, p = 0; e < entries; e++, p += ENTRY_BYTES) {
          const blockIdx = pBuf.readUInt32LE(p) + blkOff;
          if (blockFilter && !blockFilter(blockIdx)) continue;
          const localIdx = pBuf.readUInt16LE(p + 4);
          const tf = pBuf[p + 6];
          const meta = pBuf[p + 7];
          const dl = DL_LUT[meta >>> 1];
          const sc = idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl))));
          const key = blockIdx * 65536 + localIdx;
          bm25Scores.set(key, (bm25Scores.get(key) || 0) + sc);
          matchedCnt.set(key, (matchedCnt.get(key) || 0) + 1);
        }
      }
    }

    if (!bm25Scores.size) {
      return { hits: [], dfMap, N, avgdl, diskReadBytes, segmentsScanned: opened.length };
    }

    const bm25Scale = Math.max(1.5, maxPossibleIdf * 1.45);
    const qLen = qToks.length;
    const scored = [];
    for (const [key, rawBm25] of bm25Scores.entries()) {
      const normBm25 = Math.min(1, rawBm25 / bm25Scale);
      const cov = (matchedCnt.get(key) || 0) / qLen;
      const score = 0.80 * normBm25 + 0.20 * cov;
      const localIdx = key & 0xFFFF;
      const blockIdx = (key - localIdx) / 65536;
      scored.push({ blockIdx, localIdx, score, bm25: rawBm25, normBm25, coverage: cov });
    }
    scored.sort((a, b2) => b2.score - a.score || b2.bm25 - a.bm25);
    return {
      hits: scored.slice(0, topK),
      dfMap,
      N,
      avgdl,
      diskReadBytes,
      segmentsScanned: opened.length
    };
  }

  stats() {
    this._ensureLoaded();
    let postBytes = 0, lexBytes = 0, fenceEntries = 0, terms = 0;
    for (const s of this.segments) {
      postBytes += s.meta.postBytes || 0;
      lexBytes += s.meta.lexBytes || 0;
      fenceEntries += s.fences.length;
      terms += s.meta.termCount || 0;
    }
    return {
      segments: this.segments.length,
      total_docs: this.totalDocs,
      total_terms: terms,
      fence_entries: fenceEntries,
      est_fence_ram_kb: Math.round((fenceEntries * 96) / 1024),
      post_disk_mb: Number((postBytes / 1048576).toFixed(2)),
      lex_disk_kb: Math.round(lexBytes / 1024)
    };
  }
}

module.exports = {
  ShardedPostingIndex,
  extractRecordIndexTokens
};
