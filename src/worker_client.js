'use strict';
/**
 * Kept R3 · Non-Blocking Worker-Thread Client (Zero External Dependencies)
 *
 * Offloads synchronous embedded disk I/O (ShardedBlockStore + ShardedPostingIndex)
 * off the main Node.js event loop for HTTP/WebSocket servers using built-in `worker_threads`.
 */
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');

const ALLOWED_METHODS = new Set([
  'addTurn',
  'addTurns',
  'addFact',
  'addFacts',
  'indexSessionVector',
  'retrieve',
  'verifyAnswer',
  'tombstone',
  'compact',
  'getRoleStats',
  'flush',
  'stats',
  'close'
]);

if (!isMainThread) {
  const { KeptR3 } = require('./index');
  const instance = new KeptR3(workerData || {});
  parentPort.on('message', (msg) => {
    if (!msg || typeof msg.id !== 'number') return;
    const { id, method, args } = msg;
    if (!ALLOWED_METHODS.has(method) || typeof instance[method] !== 'function') {
      parentPort.postMessage({ id, error: `Unsupported worker method: ${method}` });
      return;
    }
    try {
      const result = instance[method].apply(instance, Array.isArray(args) ? args : []);
      parentPort.postMessage({ id, result });
    } catch (err) {
      parentPort.postMessage({ id, error: err && err.message ? err.message : String(err) });
    }
  });
}

class KeptR3WorkerClient {
  /**
   * @param {object} [opts] Serializable KeptR3 constructor options (`dataDir`, `blockSize`, `embeddingDim`, etc.)
   */
  constructor(opts) {
    const cleanOpts = Object.assign({}, opts || {});
    delete cleanOpts.embedder;
    delete cleanOpts.extractor;
    this._worker = new Worker(__filename, { workerData: cleanOpts });
    this._seq = 1;
    this._pending = new Map();
    this._closed = false;

    this._worker.on('message', (msg) => {
      if (!msg || typeof msg.id !== 'number') return;
      const entry = this._pending.get(msg.id);
      if (!entry) return;
      this._pending.delete(msg.id);
      if (msg.error) entry.reject(new Error(msg.error));
      else entry.resolve(msg.result);
    });

    this._worker.on('error', (err) => {
      for (const entry of this._pending.values()) entry.reject(err);
      this._pending.clear();
    });
  }

  _call(method, args) {
    if (this._closed) return Promise.reject(new Error('KeptR3WorkerClient is closed'));
    const id = this._seq++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this._worker.postMessage({ id, method, args });
    });
  }

  addTurn(turn, opts) { return this._call('addTurn', [turn, opts]); }
  addTurns(turns, opts) { return this._call('addTurns', [turns, opts]); }
  addFact(fact, opts) { return this._call('addFact', [fact, opts]); }
  addFacts(facts, opts) { return this._call('addFacts', [facts, opts]); }
  indexSessionVector(sessionId, vec, at, opts) { return this._call('indexSessionVector', [sessionId, vec, at, opts]); }
  retrieve(query, opts) { return this._call('retrieve', [query, opts]); }
  verifyAnswer(rawModelOutput) { return this._call('verifyAnswer', [rawModelOutput]); }
  tombstone(ids) { return this._call('tombstone', [ids]); }
  compact() { return this._call('compact', []); }
  getRoleStats(opts) { return this._call('getRoleStats', [opts]); }
  flush() { return this._call('flush', []); }
  stats() { return this._call('stats', []); }

  async close() {
    if (this._closed) return;
    try { await this._call('close', []); } catch (_) {}
    this._closed = true;
    await this._worker.terminate();
  }
}

module.exports = { KeptR3WorkerClient };
