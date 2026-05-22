// Next.js rewrites /api/* → FastAPI :8000 (see next.config.js)
const API = process.env.NEXT_PUBLIC_API_URL || "/api";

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
  contamination_flags?: string[];
  evidence: string;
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
  evidence_preview: string;
  confidence: string;
};

export type AnalystReport = {
  mode: string;
  query_type?: string;
  query_mode?: string;
  engine?: string;
  analytics?: { description?: string; filters?: unknown[]; sql?: string };
  sql_preview?: string;
  executive_summary: string;
  kpis?: Record<string, number | string | null>;
  metrics: Record<string, number | string | null>;
  insights?: string[];
  cohorts: Record<string, { name: string; count: number; user_ids?: string[] }[]>;
  breakdowns?: Record<string, { name: string; count: number }[]>;
  distributions?: { name: string; count: number }[];
  drilldown_table?: DrilldownRow[];
  user_table?: DrilldownRow[];
  users: UserInsight[];
};

export type QueryResponse = {
  query: string;
  plan: Record<string, unknown>;
  answer: string;
  total_user_count: number | null;
  report?: AnalystReport;
  results: Hit[];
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

export async function postDebug(query: string, system = "auto"): Promise<Record<string, unknown>> {
  const r = await fetch(`${API}/retrieve/debug`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, system, use_planner: true }),
  });
  const text = await r.text();
  if (!r.ok) throw new Error(text.slice(0, 200));
  return JSON.parse(text);
}

export async function getEvalQueries(): Promise<string[]> {
  const r = await fetch(`${API}/eval/queries`);
  if (!r.ok) throw new Error(await r.text());
  return (await r.json()).query_ids;
}

export async function getEvalPool(queryId: string, annotator: string) {
  const r = await fetch(`${API}/eval/pool?query_id=${queryId}&annotator=${encodeURIComponent(annotator)}`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function submitEval(annotator: string, queryId: string, labels: Record<string, { grade: number }>) {
  const r = await fetch(`${API}/eval/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ annotator, query_id: queryId, labels }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function getUser(userId: string) {
  const r = await fetch(`${API}/users/${userId}`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
