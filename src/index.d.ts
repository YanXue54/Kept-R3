export interface TurnInput {
  id?: string;
  sessionId?: string;
  session_id?: string;
  role: 'user' | 'assistant';
  text: string;
  date?: string;
  at?: number | string;
  domain?: string;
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
  recordedDate?: string;
  at?: number | string;
  entities?: string[];
  sourceTurnIds?: string[];
}

export interface KeptR3Options {
  dataDir?: string;
  blockSize?: number;
  maxCachedBlocks?: number;
  selectiveMaxDf?: number;
  maxFactsPerEntity?: number;
  usePostingIndex?: boolean;
  preserveChronology?: boolean;
}

export interface RetrieveOptions {
  budgetTokens?: number;
  maxTokens?: number;
  limit?: number;
  nowMs?: number | string;
  refDate?: string;
  maxBlocks?: number;
  fallbackBlocks?: number;
  useGravity?: boolean;
  gravityWeight?: number;
  ranker?: 'full11' | 'fast';
  includePreferences?: boolean;
  overflowPolicy?: 'skip' | 'break';
}

export interface RetrieveResult {
  context: string;
  tokensEst: number;
  hits: Array<{ rec: any; score: number; objScore: number }>;
  timelines: string[];
  siblingFacts: any[];
  matchedEntities: Array<{ key: string; df: number }>;
  preferences: any[];
  packedTurns: any;
  calendarMath: string;
  elapsedMs: number;
}

export interface VerificationResult {
  answer: string;
  reconciled: boolean;
  op: string;
  uniqueRows: number;
  jsVal: number | null;
}

export class KeptR3 {
  constructor(opts?: KeptR3Options);
  addTurn(turn: TurnInput, opts?: { flush?: boolean }): { ingested: number; blocksSealed: number };
  addTurns(turns: TurnInput[], opts?: { flush?: boolean }): { ingested: number; blocksSealed: number };
  addFact(fact: FactInput, opts?: { persist?: boolean }): any;
  addFacts(facts: FactInput[], opts?: { persist?: boolean }): any[];
  flush(): number;
  retrieve(query: string, opts?: RetrieveOptions): RetrieveResult;
  verifyAnswer(rawModelOutput: string): VerificationResult;
  stats(): Record<string, any>;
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
export function packBudgetedTurns(sessions: any[], query: string, opts?: Record<string, any>): any;
export function assembleLeanContext(parts: Record<string, any>, opts?: { maxTokens?: number }): { text: string; tokens_est: number; blocks_kept: number };
export function computeCorpusRoleSkew(sessions: any[], opts?: Record<string, any>): Record<string, any>;
export function rankVaultCandidates(candidates: any[], ctx?: Record<string, any>, opts?: Record<string, any>): any[];
export const core: Record<string, any>;
