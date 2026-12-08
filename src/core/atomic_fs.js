'use strict';
/**
 * Kept R2 · Zero-dependency Windows-NTFS-safe atomic persistence & crash-safe JSONL helpers.
 * Protects JSON snapshots against half-written corruption and protects append-only JSONL logs
 * against fused tail lines after sudden power loss or process kills.
 */
const fs = require('fs');
const path = require('path');

let _tmpSeq = 0;

const _sleepI32 = (typeof SharedArrayBuffer === 'function' && typeof Atomics === 'object')
  ? new Int32Array(new SharedArrayBuffer(4))
  : null;

function _sleepNs(ms) {
  const waitMs = Math.max(1, Math.round(ms));
  if (_sleepI32) {
    try {
      Atomics.wait(_sleepI32, 0, 0, waitMs);
      return;
    } catch (_) {}
  }
  const waitNs = BigInt(waitMs * 1000000);
  const t0 = process.hrtime.bigint();
  while (process.hrtime.bigint() - t0 < waitNs) {}
}

/**
 * Atomically writes UTF-8 text or Buffer to `filePath` via temp file + rename
 * with Windows NTFS/Defender EPERM/EBUSY/EACCES exponential backoff retries.
 */
function writeFileAtomic(filePath, content, encoding) {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  _tmpSeq = (_tmpSeq + 1) & 0x7fffffff;
  const tmp = `${filePath}.tmp.${process.pid}.${_tmpSeq}`;
  if (Buffer.isBuffer(content)) {
    fs.writeFileSync(tmp, content);
  } else {
    fs.writeFileSync(tmp, String(content == null ? '' : content), encoding || 'utf8');
  }
  for (let attempt = 0; attempt < 15; attempt++) {
    try {
      fs.renameSync(tmp, filePath);
      return;
    } catch (e) {
      if (e && (e.code === 'EPERM' || e.code === 'EBUSY' || e.code === 'EACCES') && attempt < 14) {
        _sleepNs(2 + attempt * 2);
        continue;
      }
      try { fs.unlinkSync(tmp); } catch (_) {}
      throw e;
    }
  }
}

function writeJsonAtomic(filePath, obj, indent) {
  const payload = indent ? JSON.stringify(obj, null, indent) : JSON.stringify(obj);
  writeFileAtomic(filePath, payload, 'utf8');
}

function safeReadJson(filePath, fallback) {
  try {
    if (fs.existsSync(filePath)) {
      const raw = fs.readFileSync(filePath, 'utf8');
      if (raw && raw.trim()) return JSON.parse(raw);
    }
  } catch (e) {}
  return fallback;
}

/**
 * Checks whether an existing file ends with `\n` (0x0A).
 * If a previous append crashed mid-line, returns true so the next append prefixes `\n`
 * and never fuses a valid new JSONL record onto a broken tail line.
 */
function _needsLeadingNewline(filePath) {
  let fd = null;
  try {
    const st = fs.statSync(filePath);
    if (!st.size) return false;
    fd = fs.openSync(filePath, 'r');
    const tail = Buffer.alloc(1);
    const n = fs.readSync(fd, tail, 0, 1, st.size - 1);
    return n === 1 && tail[0] !== 0x0A;
  } catch (e) {
    return false;
  } finally {
    if (fd !== null) {
      try { fs.closeSync(fd); } catch (_) {}
    }
  }
}

/**
 * Crash-safe JSONL append: accepts pre-serialized line strings or plain objects.
 * Automatically inserts a leading `\n` if the existing file ended in a crashed partial line.
 */
function appendJsonlSafe(filePath, items) {
  const arr = Array.isArray(items) ? items : [items];
  const lines = [];
  for (let i = 0; i < arr.length; i++) {
    const it = arr[i];
    if (it == null) continue;
    const s = (typeof it === 'string') ? it.replace(/\r?\n/g, ' ').trim() : JSON.stringify(it);
    if (s) lines.push(s);
  }
  if (!lines.length) return 0;
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const prefix = _needsLeadingNewline(filePath) ? '\n' : '';
  fs.appendFileSync(filePath, prefix + lines.join('\n') + '\n', 'utf8');
  return lines.length;
}

/**
 * Fault-tolerant JSONL parser: skips malformed/truncated crash lines and reports exact count.
 */
function parseJsonlSafe(rawText) {
  const items = [];
  let corruptedLines = 0;
  const lines = String(rawText || '').split('\n');
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i].trim();
    if (!ln) continue;
    try {
      const parsed = JSON.parse(ln);
      if (parsed !== null && parsed !== undefined) items.push(parsed);
    } catch (e) {
      corruptedLines++;
    }
  }
  return { items, corruptedLines };
}

module.exports = {
  writeFileAtomic,
  writeJsonAtomic,
  safeReadJson,
  appendJsonlSafe,
  parseJsonlSafe
};
