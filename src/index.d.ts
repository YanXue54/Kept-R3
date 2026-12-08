export type EmbedderFn = (
  texts: string[],
  opts?: { isQuery?: boolean; sessionId?: string }
) => Promise<Array<Float32Array | number[]>>;

export type SessionExtractorFn = (payload: {
  sessionId: string;
  date: string;
  turns: Array<TurnInput & { id: string; sessionId: string; at: number; date: string; role: 'user' | 'assistant' }>;
}) => Promise<FactInput[]>;

export interface KeptR3Options {
  dataDir?: string;
  blockSize?: number;
  maxCachedBlocks?: number;
  usePostingIndex?: boolean;
  preserveChronology?: boolean;
  selectiveMaxDf?: number;
  maxFactsPerEntity?: number;
  embeddingDim?: number;
  embedder?: EmbedderFn;
  extractor?: SessionExtractorFn;
}

export interface TurnInput {
  id?: string;
  sessionId?: string;
  session_id?: string;
  at?: number;
  date?: string;
  role?: 'user' | 'assistant';
  kind?: string;
  domain?: string;
  text: string;
  entities?: string[];
  S?: number;
  E?: number;
  valence?: number;
  vec?: number[] | Float32Array;
}

export interface FactInput {
  id?: string;
  fact?: string;
  text?: string;
  kind?: 'fact' | 'preference' | string;
  sessionId?: string;
  session_id?: string;
  date?: string;
  eventDate?: string;
  event_date?: string;
  recordedDate?: string;
  recorded_date?: string;
  at?: number;
  entities?: string[];
  sourceTurnIds?: string[];
  source_turn_ids?: string[];
}

export interface FactRecord {
  id: string;
  fact: string;
  kind: string;
  session_id: string;
  event_date: string;
  recorded_date: string;
  recorded_at: number;
  entities: string[];
  source_turn_ids: string[];
}

export interface RetrievedTurnHit {
  id: string;
  session_id?: string;
  at: number;
  date: string;
  domain?: string;
  role: 'user' | 'assistant' | string;
  kind?: string;
  text: string;
  entities?: string[];
  blockId?: string;
  score: number;
  _objScore?: number;
  _salScore?: number;
  _source?: string;
  _channel?: string;
  _r11?: number;
}

export interface CorpusRoleSkew {
  muUser: number;
  muAsst: number;
  rho: number;
  userTurns: number;
  asstTurns: number;
  minTurnsPerRole: number;
  isForwardSkew: boolean;
  isReverseSkew: boolean;
}

export interface PackBudgetedTurnsResult {
  text: string;
  tokens_est: number;
  arvb_active: boolean;
  payload_aware_active: boolean;
  bypass_reason: string;
  score_norm_mode: string;
  score_span: number;
  deictic_paired: number;
  skipped_oversize: number;
  items_packed: number;
  role_stats: CorpusRoleSkew;
}

export interface QuantizedSearchHit {
  id: string;
  score: number;
  at: number;
}

export interface RetrieveOptions {
  budgetTokens?: number;
  maxTokens?: number;
  limit?: number;
  nowMs?: number;
  refDate?: string | number;
  maxBlocks?: number;
  fallbackBlocks?: number;
  maxSiblings?: number;
  maxTimelineBlocks?: number;
  maxPreferences?: number;
  includePreferences?: boolean;
  useGravity?: boolean;
  gravityWeight?: number;
  ranker?: 'full11' | 'fast';
  overflowPolicy?: 'skip' | 'break';
  roleStats?: CorpusRoleSkew;
  forceArvb?: boolean;
  enableArvb?: boolean;
  minTurnsPerRole?: number;
  minRho?: number;
  minAsstMean?: number;
  queryVec?: number[] | Float32Array;
  denseSessionHits?: QuantizedSearchHit[];
  denseTopSessions?: number;
  densePrefilterK?: number;
  denseGate?: 'selective' | 'always';
  embedder?: EmbedderFn;
}

export interface RetrieveResult {
  context: string;
  tokensEst: number;
  hits: RetrievedTurnHit[];
  timelines: string[];
  siblingFacts: Array<FactRecord & { date: string; timelineEntity: string; combScore: number }>;
  matchedEntities: Array<{ key: string; df: number }>;
  preferences: Array<FactRecord & { date: string }>;
  packedTurns: PackBudgetedTurnsResult;
  calendarMath: string;
  denseSessionHits: QuantizedSearchHit[];
  elapsedMs: number;
}

export interface IngestSessionOptions {
  sessionId?: string;
  date?: string;
  at?: number;
  flush?: boolean;
  persist?: boolean;
  embedder?: EmbedderFn;
  extractor?: SessionExtractorFn;
}

export interface IngestSessionResult {
  sessionId: string;
  ingested: number;
  blocksSealed: number;
  factsAdded: number;
  vectorIndexed: boolean;
  facts: FactRecord[];
}

export interface VerificationResult {
  answer: string;
  reconciled: boolean;
  op: string | null;
  uniqueRows: number;
  jsVal: number | null;
}

export interface KeptR3Stats {
  dataDir: string;
  blocks: number;
  records: number;
  packBytes: number;
  tombstones: number;
  roleStats: CorpusRoleSkew;
  factsIndexed: number;
  timelines: {
    total_base_facts: number;
    selective_entities: number;
    total_unique_entities: number;
  };
  preferencesDomains: number;
  totalPreferences: number;
  sessionVectors: {
    count: number;
    dim: number;
    mode: string;
    sig_ram_mb: number;
    int8_ram_mb: number;
    total_vec_ram_mb: number;
    float32_equiv_mb: number;
    compression_ratio: number;
  } | null;
}

export interface OpenAiExtractorConfig {
  baseUrl?: string;
  apiKey?: string;
  model?: string;
  timeoutMs?: number;
  maxCharsPerChunk?: number;
}

export function createOpenAiExtractor(cfg?: OpenAiExtractorConfig): SessionExtractorFn;

export class KeptR3 {
  constructor(opts?: KeptR3Options);
  addTurn(turn: TurnInput, opts?: { flush?: boolean }): { ingested: number; blocksSealed: number };
  addTurns(turns: TurnInput[], opts?: { flush?: boolean }): { ingested: number; blocksSealed: number };
  addFact(fact: FactInput, opts?: { persist?: boolean }): FactRecord | null;
  addFacts(facts: FactInput[], opts?: { persist?: boolean }): FactRecord[];
  indexSessionVector(sessionId: string, vec: number[] | Float32Array, at?: number | string, opts?: { flush?: boolean }): boolean;
  ingestSession(turns: TurnInput[], opts?: IngestSessionOptions): Promise<IngestSessionResult>;
  retrieve(query: string, opts?: RetrieveOptions): RetrieveResult;
  retrieveAsync(query: string, opts?: RetrieveOptions): Promise<RetrieveResult>;
  verifyAnswer(rawModelOutput: string): VerificationResult;
  tombstone(ids: string | string[]): number;
  compact(): boolean;
  getRoleStats(opts?: { minTurnsPerRole?: number; minRho?: number; minAsstMean?: number }): CorpusRoleSkew;
  flush(): number;
  close(): void;
  stats(): KeptR3Stats;
}

export class KeptR3WorkerClient {
  constructor(opts?: Omit<KeptR3Options, 'embedder' | 'extractor'>);
  addTurn(turn: TurnInput, opts?: { flush?: boolean }): Promise<{ ingested: number; blocksSealed: number }>;
  addTurns(turns: TurnInput[], opts?: { flush?: boolean }): Promise<{ ingested: number; blocksSealed: number }>;
  addFact(fact: FactInput, opts?: { persist?: boolean }): Promise<FactRecord | null>;
  addFacts(facts: FactInput[], opts?: { persist?: boolean }): Promise<FactRecord[]>;
  indexSessionVector(sessionId: string, vec: number[] | Float32Array, at?: number | string, opts?: { flush?: boolean }): Promise<boolean>;
  retrieve(query: string, opts?: Omit<RetrieveOptions, 'embedder'>): Promise<RetrieveResult>;
  verifyAnswer(rawModelOutput: string): Promise<VerificationResult>;
  tombstone(ids: string | string[]): Promise<number>;
  compact(): Promise<boolean>;
  getRoleStats(opts?: { minTurnsPerRole?: number; minRho?: number; minAsstMean?: number }): Promise<CorpusRoleSkew>;
  flush(): Promise<number>;
  stats(): Promise<KeptR3Stats>;
  close(): Promise<void>;
}

export const ShardedBlockStore: any;
export const DynamicMemoryGovernor: any;
export const ShardedPostingIndex: any;
export const VectorStore: any;
export const QuantizedSessionIndex: any;
export const Vault: any;
export const VaultIndex: any;
export const EntityTimelineIndex: any;
export const DomainPreferenceLedger: any;
export function parseStructuredVerificationJson(raw: string): any;
export function reconcileProgramAidedAnswer(raw: string): VerificationResult;
export function packBudgetedTurns(sessions: any[], query: string, opts?: Record<string, any>): PackBudgetedTurnsResult;
export function assembleLeanContext(parts: Record<string, any>, opts?: { maxTokens?: number }): { text: string; tokens_est: number; blocks_kept: number };
export function computeCorpusRoleSkew(sessions: any[], opts?: { minTurnsPerRole?: number; minRho?: number; minAsstMean?: number }): CorpusRoleSkew;
export function rankVaultCandidates(candidates: any[], ctx?: Record<string, any>, opts?: Record<string, any>): any[];
export const core: Record<string, any>;
