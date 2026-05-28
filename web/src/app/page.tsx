"use client";
import { useState, type ReactNode } from "react";
import { postQuery, type AnalystReport, type DecompositionResult, type SemanticDecomposition, isSemanticDecomposition } from "@/lib/api";
import { useQueryStore } from "@/store/query-store";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { AnalystWorkbench } from "@/components/analyst-workbench";

type Mode = "executive" | "analyst" | "investigation";

const BORDER_T = "var(--color-border-tertiary, hsl(var(--border)))";
const BORDER_S = "var(--color-border-secondary, hsl(var(--border)))";
const TEXT_SEC = "var(--color-text-secondary, hsl(var(--muted-foreground)))";
const TEXT_PRI = "var(--color-text-primary, hsl(var(--foreground)))";
const BG_SEC = "var(--color-background-secondary, hsl(var(--muted)))";

function Pill({ label, color }: { label: string; color: string }) {
  return (
    <span
      style={{
        fontSize: 11,
        padding: "2px 8px",
        borderRadius: 20,
        border: `0.5px solid ${color}`,
        background: "transparent",
        color,
        display: "inline-block",
        marginRight: 4,
        marginBottom: 4,
      }}
    >
      {label}
    </span>
  );
}

function DecompRow({
  label,
  labelColor,
  borderColor,
  isLast,
  children,
}: {
  label: string;
  labelColor?: string;
  borderColor?: string;
  isLast?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      style={{
        display: "flex",
        gap: 16,
        padding: "5px 0",
        borderBottom: isLast ? "none" : `0.5px solid ${BORDER_T}`,
        borderLeft: `2px solid ${borderColor || BORDER_S}`,
        paddingLeft: 12,
      }}
    >
      <div style={{ width: 110, flexShrink: 0, fontSize: 12, color: labelColor || TEXT_SEC }}>{label}</div>
      <div style={{ flex: 1, minWidth: 0 }}>{children}</div>
    </div>
  );
}

function QueryDecompositionPanel({
  decomposition,
  expanded,
  onToggle,
}: {
  decomposition: DecompositionResult;
  expanded: boolean;
  onToggle: () => void;
}) {
  const f = decomposition.filters;
  const hasFilters =
    f.topics.length > 0 ||
    f.lenders.length > 0 ||
    Boolean(f.sentiment) ||
    f.qualifiers.length > 0 ||
    f.must_cooccur;

  const pd = decomposition.prompt_decomposition;
  const hasPromptDecomp = Boolean(pd && pd.decomposer === "gemini");
  const statsById = new Map((pd?.subtask_stats || []).map((s) => [s.id, s.users_matched]));

  const hasSql = Boolean(decomposition.sql_preview);
  const hasWarnings = decomposition.warnings.length > 0;
  const tailRows = (hasPromptDecomp ? 1 : 0) + (hasSql ? 1 : 0) + (hasWarnings ? 1 : 0);

  const rows: ReactNode[] = [
    <DecompRow key="rewritten" label="Query rewritten as">
      <div style={{ fontFamily: "monospace", fontSize: 13, color: TEXT_PRI, wordBreak: "break-word" }}>
        {decomposition.semantic_query}
      </div>
      <div style={{ fontSize: 12, color: TEXT_SEC, marginTop: 2 }}>
        {decomposition.script_language} · {decomposition.user_intent_type}
      </div>
    </DecompRow>,

    <DecompRow key="planner" label="Planner">
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
        {decomposition.planner === "gemini" ? (
          <span
            style={{
              fontSize: 11,
              padding: "2px 10px",
              borderRadius: 20,
              background: "#7c3aed",
              color: "#fff",
              fontWeight: 500,
            }}
          >
            Gemini 2.0 Flash
          </span>
        ) : (
          <span
            style={{
              fontSize: 11,
              padding: "2px 10px",
              borderRadius: 20,
              background: "#d97706",
              color: "#fff",
              fontWeight: 500,
            }}
          >
            Heuristic fallback (no API)
          </span>
        )}
      </div>
      {decomposition.skip_rerank && (
        <div style={{ fontSize: 12, color: "#d97706", marginTop: 4 }}>skip_rerank: true</div>
      )}
    </DecompRow>,

    <DecompRow key="filters" label="Filters applied">
      {hasFilters ? (
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center" }}>
          {f.topics.map((t) => (
            <Pill key={`t-${t}`} label={t} color="#6b7280" />
          ))}
          {f.lenders.map((l) => (
            <Pill key={`l-${l}`} label={l} color="#2563eb" />
          ))}
          {f.sentiment && (
            <Pill label={f.sentiment} color={f.sentiment === "negative" ? "#dc2626" : "#16a34a"} />
          )}
          {f.qualifiers.map((q) => (
            <Pill key={`q-${q}`} label={q} color="#7c3aed" />
          ))}
          {f.must_cooccur && <Pill label="⚑ must co-occur" color="#d97706" />}
        </div>
      ) : (
        <span style={{ fontSize: 13, color: TEXT_SEC, fontStyle: "italic" }}>None — semantic search only</span>
      )}
    </DecompRow>,

    <DecompRow key="date" label="Date range">
      <span style={{ fontSize: 13, color: TEXT_PRI }}>{f.date_range || "All available data"}</span>
    </DecompRow>,

    <DecompRow key="engine" label="Engine" isLast={tailRows === 0}>
      <span style={{ fontFamily: "monospace", fontSize: 13, color: TEXT_PRI }}>{decomposition.engine}</span>
    </DecompRow>,
  ];

  if (hasPromptDecomp && pd) {
    rows.push(
      <DecompRow
        key="prompt-decomp"
        label="Prompt decomposition"
        borderColor={pd.decomposed ? "#7c3aed" : BORDER_S}
        isLast={!hasSql && !hasWarnings}
      >
        <div style={{ fontSize: 12, color: TEXT_SEC, marginBottom: pd.decomposed ? 8 : 0 }}>
          {pd.decomposed ? (
            <>
              <span style={{ color: "#7c3aed", fontWeight: 500 }}>Multi-step retrieval</span>
              {" · "}
              combine: <span style={{ fontFamily: "monospace" }}>{pd.combine_mode}</span>
              {pd.decomposer !== "none" && <> · via {pd.decomposer}</>}
              {pd.reason && <> — {pd.reason}</>}
            </>
          ) : (
            <>{pd.reason || "Single-step — LLM chose not to decompose"}</>
          )}
        </div>
        {!pd.decomposed && pd.subtasks?.[0]?.semantic_query && (
          <div
            style={{
              fontFamily: "monospace",
              fontSize: 11,
              color: TEXT_SEC,
              marginTop: 6,
              wordBreak: "break-word",
            }}
          >
            {pd.subtasks[0].semantic_query}
          </div>
        )}
        {pd.decomposed &&
          (pd.subtasks || []).map((st) => (
            <div
              key={st.id}
              style={{
                marginBottom: 6,
                padding: "6px 8px",
                border: `0.5px solid ${BORDER_T}`,
                borderRadius: 6,
                background: BG_SEC,
              }}
            >
              <div style={{ fontSize: 12, fontWeight: 500, color: TEXT_PRI }}>
                {st.id}. {st.label}
                {statsById.has(st.id) && (
                  <span style={{ color: TEXT_SEC, fontWeight: 400 }}>
                    {" "}
                    · {statsById.get(st.id)} users matched
                  </span>
                )}
              </div>
              <div
                style={{
                  fontFamily: "monospace",
                  fontSize: 11,
                  color: TEXT_SEC,
                  marginTop: 4,
                  wordBreak: "break-word",
                }}
              >
                {st.semantic_query}
              </div>
            </div>
          ))}
        {pd.llm_raw && (
          <pre
            style={{
              fontFamily: "monospace",
              fontSize: 10,
              background: BG_SEC,
              border: `0.5px solid ${BORDER_T}`,
              borderRadius: 6,
              padding: "6px 8px",
              marginTop: 8,
              overflowX: "auto",
              maxHeight: "6em",
              whiteSpace: "pre-wrap",
              color: TEXT_SEC,
            }}
          >
            {pd.llm_raw}
          </pre>
        )}
      </DecompRow>
    );
  }

  if (hasSql) {
    rows.push(
      <DecompRow key="sql" label="SQL filter" isLast={!hasWarnings}>
        <pre
          style={{
            fontFamily: "monospace",
            fontSize: 11,
            background: BG_SEC,
            border: `0.5px solid ${BORDER_T}`,
            borderRadius: 6,
            padding: "6px 10px",
            overflowX: "auto",
            maxHeight: "4.5em",
            margin: 0,
            whiteSpace: "pre-wrap",
            wordBreak: "break-all",
            color: TEXT_PRI,
          }}
        >
          {decomposition.sql_preview}
        </pre>
      </DecompRow>
    );
  }

  if (hasWarnings) {
    rows.push(
      <DecompRow key="warnings" label="Warnings" labelColor="#EF9F27" borderColor="#EF9F27" isLast>
        {decomposition.warnings.map((w, i) => (
          <div key={i} style={{ fontSize: 12, color: "#EF9F27", lineHeight: 1.5 }}>
            {w}
          </div>
        ))}
      </DecompRow>
    );
  }

  return (
    <div
      style={{
        border: `0.5px solid ${BORDER_T}`,
        borderRadius: 8,
        padding: "0.75rem 1rem",
        marginBottom: "1rem",
        background: "transparent",
      }}
    >
      <button
        type="button"
        onClick={onToggle}
        style={{
          border: "none",
          background: "transparent",
          color: TEXT_SEC,
          fontSize: 12,
          textAlign: "left",
          width: "100%",
          cursor: "pointer",
          padding: 0,
          marginBottom: expanded ? 8 : 0,
        }}
        onMouseEnter={(e) => {
          e.currentTarget.style.color = TEXT_PRI;
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.color = TEXT_SEC;
        }}
      >
        {expanded ? "↑" : "↓"} How was this query understood?
        {pd?.decomposed && pd.subtasks?.length > 1 && !expanded && (
          <span style={{ color: "#7c3aed" }}> ({pd.subtasks.length} subtasks)</span>
        )}
      </button>
      {expanded && <div>{rows}</div>}
    </div>
  );
}

function languageLabel(lang: string): string {
  const m: Record<string, string> = {
    english: "English",
    hindi: "Hindi",
    hinglish: "Hinglish",
    telugu: "Telugu",
    mixed: "Mixed",
  };
  return m[lang.toLowerCase()] || lang;
}

function SemanticQueryDecompositionPanel({
  decomposition,
  totalFound,
  subExpanded,
  onToggleSub,
}: {
  decomposition: SemanticDecomposition;
  totalFound: number;
  subExpanded: boolean;
  onToggleSub: () => void;
}) {
  return (
    <div
      style={{
        border: `0.5px solid ${BORDER_T}`,
        borderRadius: 8,
        padding: "0.75rem 1rem",
        marginBottom: "1rem",
        background: "transparent",
      }}
    >
      <div style={{ fontSize: 12, color: TEXT_SEC, marginBottom: 6 }}>Query understood as</div>
      <div style={{ fontSize: 14, color: TEXT_PRI, marginBottom: 8 }}>{decomposition.intent_summary}</div>
      <div>
        <span
          style={{
            fontSize: 11,
            padding: "2px 8px",
            borderRadius: 20,
            border: `0.5px solid ${BORDER_S}`,
            color: TEXT_SEC,
            marginRight: 8,
          }}
        >
          {languageLabel(decomposition.language)}
        </span>
        <span style={{ fontSize: 12, color: TEXT_SEC }}>
          Similarity threshold: {decomposition.threshold.toFixed(2)}
          {decomposition.min_similarity_threshold != null
            ? ` (floor ${decomposition.min_similarity_threshold.toFixed(2)})`
            : ""}
          {decomposition.fusion_mode ? ` · fusion: ${decomposition.fusion_mode}` : ""}
          {decomposition.retrieval_profile ? ` · profile: ${decomposition.retrieval_profile}` : ""}
        </span>
        {decomposition.metadata_filters?.lenders?.length ? (
          <span
            style={{
              fontSize: 11,
              padding: "2px 8px",
              borderRadius: 20,
              border: `0.5px solid ${BORDER_S}`,
              color: TEXT_SEC,
              marginLeft: 8,
            }}
          >
            Lender filter: {decomposition.metadata_filters.lenders.join(", ")}
          </span>
        ) : null}
      </div>

      <button
        type="button"
        onClick={onToggleSub}
        style={{
          border: "none",
          background: "transparent",
          color: TEXT_SEC,
          fontSize: 12,
          textAlign: "left",
          width: "100%",
          cursor: "pointer",
          padding: 0,
          marginTop: 12,
          marginBottom: subExpanded ? 8 : 0,
        }}
        onMouseEnter={(e) => {
          e.currentTarget.style.color = TEXT_PRI;
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.color = TEXT_SEC;
        }}
      >
        {subExpanded ? "↑" : "↓"} Sub-queries searched
      </button>

      {subExpanded && (
        <div>
          {decomposition.sub_queries.map((sq, idx) => {
            const pct = Math.round(sq.weight * 100);
            let badgeColor = TEXT_SEC;
            let badgeText = `${sq.hits_count} users found`;
            if (sq.hits_count === 0) {
              badgeColor = "#dc2626";
              badgeText = "0 — too specific";
            } else if (sq.hits_count > 50) {
              badgeColor = "#d97706";
              badgeText = `${sq.hits_count} — consider raising threshold`;
            }
            return (
              <div
                key={sq.id}
                style={{
                  display: "flex",
                  gap: 12,
                  alignItems: "flex-start",
                  padding: "8px 0",
                  borderBottom: idx < decomposition.sub_queries.length - 1 ? `0.5px solid ${BORDER_T}` : "none",
                }}
              >
                <div style={{ width: 72, flexShrink: 0 }}>
                  <div
                    style={{
                      width: 120,
                      maxWidth: 120,
                      height: 4,
                      background: BORDER_T,
                      borderRadius: 2,
                      overflow: "hidden",
                    }}
                  >
                    <div style={{ width: `${pct}%`, height: "100%", background: TEXT_PRI }} />
                  </div>
                  <div style={{ fontSize: 11, color: TEXT_SEC, marginTop: 4 }}>{pct}%</div>
                </div>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontFamily: "monospace", fontSize: 12, color: TEXT_PRI, wordBreak: "break-word" }}>
                    {sq.query}
                  </div>
                  <div style={{ fontSize: 11, color: TEXT_SEC, marginTop: 2 }}>{sq.dimension}</div>
                </div>
                <div style={{ fontSize: 11, color: badgeColor, flexShrink: 0, textAlign: "right", maxWidth: 140 }}>
                  {badgeText}
                </div>
              </div>
            );
          })}
          <div style={{ fontSize: 12, color: totalFound === 0 ? "#dc2626" : TEXT_SEC, marginTop: 8 }}>
            {totalFound === 0
              ? "No users passed weighted fusion + rerank thresholds."
              : `Showing ${totalFound} users ranked by weighted semantic fusion (union) + rerank`}
          </div>
        </div>
      )}
    </div>
  );
}

export default function HomePage() {
  const [q, setQ] = useState("Find users whose credit score is less than 500");
  const [mode, setMode] = useState<Mode>("executive");
  const [decompExpanded, setDecompExpanded] = useState(false);
  const [subExpanded, setSubExpanded] = useState(true);
  const { loading, error, response, selectedUserId, setSelectedUserId, setResponse, setLoading, setError } =
    useQueryStore();

  async function run() {
    setLoading(true);
    setError(null);
    setSelectedUserId(null);
    setDecompExpanded(false);
    setSubExpanded(true);
    try {
      setResponse(await postQuery(q, true, mode));
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  const report = response?.report as AnalystReport | undefined;
  const semanticDecomp =
    response?.decomposition && isSemanticDecomposition(response.decomposition)
      ? response.decomposition
      : null;

  return (
    <div className="space-y-4 max-w-6xl">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Conversation Analytics</h1>
        <select
          className="border rounded h-9 px-2 text-sm"
          value={mode}
          onChange={(e) => setMode(e.target.value as Mode)}
        >
          <option value="executive">Executive</option>
          <option value="analyst">Analyst</option>
          <option value="investigation">Investigation</option>
        </select>
      </div>
      <div className="flex gap-2">
        <div className="relative flex-1 min-w-0">
          <Input
            className="pr-9"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && run()}
            placeholder="Ask about users, loans, credit scores, sentiment…"
          />
          {q.length > 0 && (
            <button
              type="button"
              onClick={() => setQ("")}
              disabled={loading}
              aria-label="Clear query"
              className="absolute right-2 top-1/2 -translate-y-1/2 rounded-sm p-1 text-muted-foreground hover:text-foreground hover:bg-muted disabled:opacity-50"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
        <Button onClick={run} disabled={loading}>
          {loading ? "Analyzing…" : "Analyze"}
        </Button>
      </div>
      {error && <p className="text-red-600 text-sm">{error}</p>}
      {response?.date_warning && (
        <p className="text-amber-800 bg-amber-50 border border-amber-200 rounded-md px-3 py-2 text-sm">
          {response.date_warning}
        </p>
      )}
      {response?.query_hint && (
        <p className="text-blue-800 bg-blue-50 border border-blue-200 rounded-md px-3 py-2 text-sm">
          {response.query_hint}
        </p>
      )}
      {response?.narrative && (
        <p className="text-sm text-muted-foreground border-l-2 border-primary/40 pl-3">{response.narrative}</p>
      )}
      {semanticDecomp && (
        <SemanticQueryDecompositionPanel
          decomposition={semanticDecomp}
          totalFound={response?.total_user_count ?? response?.users?.length ?? 0}
          subExpanded={subExpanded}
          onToggleSub={() => setSubExpanded((v) => !v)}
        />
      )}
      {response?.decomposition && !semanticDecomp && (
        <QueryDecompositionPanel
          decomposition={response.decomposition as DecompositionResult}
          expanded={decompExpanded}
          onToggle={() => setDecompExpanded((v) => !v)}
        />
      )}
      {report && (
        <AnalystWorkbench
          report={report}
          sqlPreview={report.sql_preview || (response?.plan?.sql_preview as string)}
          selectedUserId={selectedUserId}
          onSelectUser={setSelectedUserId}
          showSql={mode === "analyst"}
        />
      )}
    </div>
  );
}
