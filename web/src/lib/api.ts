// Next.js rewrites /api/* → FastAPI :8000 (see next.config.js)
const API = process.env.NEXT_PUBLIC_API_URL || "/api";

export type HitEvidence = {
  matched_lines: string[];
  match_reason: string;
  full_chunk: string;
};

export type Hit = {
  user_id: string;
  chunk_id?: string;
  message_id?: string;
  score: number;
  vector_score?: number;
  bm25_score?: number;
  rrf_score?: number;
  rerank_score?: number;
  topics: string;
  lenders: string;
  match_reason?: string;
  contamination_flags?: string[];
  evidence: HitEvidence | string;
};

export type UserInsight = {
  user_id: string;
  rank: number;
  confidence: string;
  why_matched: string[];
  topics: string[];
  lenders: string[];
  sentiment: string;
  snippets: string[];
  signals: string[];
  risk: string;
  last_active?: string;
};

export type DrilldownRow = {
  user_id: string;
  rank: number;
  latest_score: number | null;
  risk: string;
  lender: string;
  topics: string;
  last_activity: string;
  reopen_count: number;
  sentiment: string;
  why_matched: string;
  why_matched_tooltip?: string;
  evidence_preview: string;
  confidence: string;
};

export type AnalystReport = {
  mode: string;
  query_type?: string;
  query_mode?: string;
  engine?: string;
  zero_hit?: boolean;
  total_user_count?: number;
  analytics?: { description?: string; filters?: unknown[]; sql?: string };
  sql_preview?: string;
  executive_summary: string;
  narrative?: string;
  kpis?: Record<string, number | string | null>;
  metrics: Record<string, number | string | null>;
  insights?: string[];
  query_hint?: string;
  query_vague?: boolean;
  cohorts: Record<string, { name: string; count: number; user_ids?: string[] }[]>;
  breakdowns?: Record<string, { name: string; count: number }[]>;
  distributions?: { name: string; count: number }[];
  drilldown_table?: DrilldownRow[];
  user_table?: DrilldownRow[];
  users: UserInsight[];
};

export type DecompositionFilters = {
  topics: string[];
  lenders: string[];
  sentiment: string | null;
  qualifiers: string[];
  date_range: string | null;
  must_cooccur: boolean;
};

export type PromptSubtask = {
  id: number;
  label: string;
  semantic_query: string;
  task_type?: string;
  users_matched?: number;
};

export type PromptDecomposition = {
  decomposed: boolean;
  reason: string;
  combine_mode: string;
  subtasks: PromptSubtask[];
  decomposer: string;
  llm_raw?: string;
  subtask_stats?: PromptSubtask[];
};

export type DecompositionResult = {
  original_query: string;
  planner: "gemini" | "heuristic";
  semantic_query: string;
  script_language: string;
  user_intent_type: string;
  filters: DecompositionFilters;
  engine: string;
  sql_preview: string | null;
  warnings: string[];
  skip_rerank: boolean;
  prompt_decomposition?: PromptDecomposition;
};

export type SemanticSubQuery = {
  id: number;
  query: string;
  weight: number;
  dimension: string;
  hits_count: number;
};

export type SemanticDecomposition = {
  original_query: string;
  language: string;
  intent_summary: string;
  threshold: number;
  sub_queries: SemanticSubQuery[];
  metadata_filters?: { lender?: string; lenders?: string[]; topics?: string[] };
  min_similarity_threshold?: number;
  fusion_mode?: string;
  retrieval_profile?: string;
  retrieval_debug?: Record<string, unknown>;
};

export type MatchExplanation = {
  intent?: string | null;
  topics?: string[];
  sub_queries_matched?: { sub_query_id: number; score: number; weight: number }[];
  lender_alias?: string | null;
  confidence?: string;
  semantic_score?: number;
  rerank_score?: number | null;
  lexical_contribution?: number;
  retrieval_backend?: string;
  fusion_mode?: string;
  stage?: string;
  summary?: string;
};

export type SemanticUser = {
  user_id: string;
  final_score: number;
  best_turn_text: string;
  sub_queries_matched: { sub_query_id: number; score: number; weight: number }[];
  match_count: number;
  rerank_score?: number;
  match_explanation?: MatchExplanation;
  lender?: string;
};

export function isSemanticDecomposition(d: unknown): d is SemanticDecomposition {
  return (
    typeof d === "object" &&
    d !== null &&
    "intent_summary" in d &&
    "sub_queries" in d &&
    !("planner" in d)
  );
}

export type QueryResponse = {
  query: string;
  plan: Record<string, unknown>;
  answer: string;
  narrative?: string;
  date_warning?: string;
  query_hint?: string;
  decomposition?: DecompositionResult | SemanticDecomposition;
  total_user_count: number | null;
  zero_hit?: boolean;
  metadata_filters?: { lender?: string; lenders?: string[] };
  report?: AnalystReport;
  results: Hit[];
  users?: SemanticUser[];
};

export async function postQuery(
  query: string,
  usePlanner = true,
  mode: "executive" | "analyst" | "investigation" = "executive"
): Promise<QueryResponse> {
  const r = await fetch(`${API}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, use_planner: usePlanner, mode }),
  });
  const text = await r.text();
  if (!r.ok) throw new Error(text.slice(0, 200));
  try {
    return JSON.parse(text);
  } catch {
    throw new Error("API returned HTML — is FastAPI running on :8000? (./scripts/run_api.sh)");
  }
}

export async function getUser(userId: string) {
  const r = await fetch(`${API}/users/${userId}`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
