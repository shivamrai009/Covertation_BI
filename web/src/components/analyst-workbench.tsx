"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { EvidenceDrawer } from "@/components/evidence-drawer";
import type { AnalystReport } from "@/lib/api";

type Row = AnalystReport["drilldown_table"] extends (infer R)[] | undefined ? R : never;

function Kpi({ label, value }: { label: string; value: string | number | null | undefined }) {
  return (
    <Card>
      <CardContent className="p-3">
        <p className="text-xs text-muted-foreground">{label}</p>
        <p className="text-xl font-semibold tabular-nums">{value ?? "—"}</p>
      </CardContent>
    </Card>
  );
}

function BarChart({ items, title }: { items: { name: string; count: number }[]; title: string }) {
  const max = Math.max(1, ...items.map((i) => i.count));
  if (!items.some((i) => i.count)) return null;
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-2">
        {items.map((d) => (
          <div key={d.name} className="flex items-center gap-2 text-sm">
            <span className="w-24 shrink-0 text-muted-foreground truncate">{d.name}</span>
            <div className="flex-1 h-5 bg-muted rounded overflow-hidden">
              <div className="h-full bg-primary/70 rounded" style={{ width: `${(d.count / max) * 100}%` }} />
            </div>
            <span className="w-8 text-right font-medium">{d.count}</span>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

export function AnalystWorkbench({
  report,
  sqlPreview,
  selectedUserId,
  onSelectUser,
  showSql,
}: {
  report: AnalystReport;
  sqlPreview?: string;
  selectedUserId: string | null;
  onSelectUser: (id: string) => void;
  showSql?: boolean;
}) {
  const kpis = report.kpis || report.metrics || {};
  const table = report.drilldown_table || report.user_table || [];
  const matching =
    kpis.matching_users ?? kpis.total_matching_users ?? report.total_user_count ?? table.length;
  const isEmpty = matching === 0 || (report as { zero_hit?: boolean }).zero_hit === true;
  const isStructured = ["ANALYTICAL", "AGGREGATION", "BEHAVIORAL", "COMPARISON"].includes(
    report.query_type || ""
  );
  const selected = table.find((r) => r.user_id === selectedUserId);

  if (isEmpty) {
    return (
      <div className="space-y-4">
        <Card className="border-dashed border-muted-foreground/40">
          <CardContent className="py-12 text-center space-y-3">
            <p className="text-lg font-medium">No conversations match all criteria</p>
            <p className="text-sm text-muted-foreground max-w-lg mx-auto">
              Semantic search found no users above the similarity threshold
              {report.query_type === "COMPARATIVE" ? " for comparison" : ""}.
              Try a broader query or relax filters in your environment configuration.
            </p>
            {report.insights?.length ? (
              <ul className="text-sm text-muted-foreground text-left max-w-md mx-auto list-disc pl-5">
                {report.insights.map((line, i) => (
                  <li key={i}>{line}</li>
                ))}
              </ul>
            ) : null}
          </CardContent>
        </Card>
        {report.executive_summary ? (
          <Card className="border-primary/20 bg-muted/20">
            <CardContent
              className="pt-4 text-sm prose prose-sm max-w-none"
              dangerouslySetInnerHTML={{ __html: mdLite(report.executive_summary) }}
            />
          </Card>
        ) : null}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <Card className="border-primary/20 bg-muted/20">
        <CardContent className="pt-4 text-sm prose prose-sm max-w-none" dangerouslySetInnerHTML={{ __html: mdLite(report.executive_summary) }} />
      </Card>

      <div className="flex flex-wrap gap-2 items-center">
        <Badge variant={isStructured ? "default" : "secondary"}>{report.query_type || "QUERY"}</Badge>
        <Badge variant="outline">{report.engine || report.query_mode}</Badge>
        {isStructured && <span className="text-xs text-emerald-700">Structured analytics</span>}
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-2">
        <Kpi label="Matching users" value={kpis.matching_users ?? kpis.total_matching_users} />
        <Kpi label="High risk" value={kpis.high_risk_users ?? kpis.escalation_risk} />
        <Kpi label="Avg score" value={kpis.avg_score} />
        <Kpi label="Median score" value={kpis.median_score} />
        <Kpi label="Negative sentiment" value={kpis.negative_sentiment} />
        <Kpi label="In view" value={kpis.users_in_view ?? kpis.users_shown} />
      </div>

      {report.insights?.length ? (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-sm">Insights</CardTitle></CardHeader>
          <CardContent className="text-sm space-y-1">
            {report.insights.map((line, i) => <p key={i}>• {line}</p>)}
          </CardContent>
        </Card>
      ) : null}

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
        <BarChart items={report.breakdowns?.by_score_bucket || report.distributions || []} title="Score buckets" />
        <BarChart items={report.breakdowns?.by_lender || report.cohorts?.by_lender || []} title="By lender" />
        <BarChart items={report.breakdowns?.by_risk || report.cohorts?.by_risk || []} title="By risk" />
      </div>

      {showSql && sqlPreview && (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-xs text-muted-foreground">SQL</CardTitle></CardHeader>
          <CardContent><pre className="text-xs font-mono overflow-auto bg-muted p-2 rounded">{sqlPreview}</pre></CardContent>
        </Card>
      )}

      <Card>
        <CardHeader className="pb-2"><CardTitle className="text-sm">Drilldown</CardTitle></CardHeader>
        <CardContent className="p-0 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-muted-foreground text-xs">
                <th className="p-2">#</th>
                <th className="p-2">User</th>
                <th className="p-2">Score</th>
                <th className="p-2">Risk</th>
                <th className="p-2">Lender</th>
                <th className="p-2">Reopens</th>
                <th className="p-2">Why matched</th>
              </tr>
            </thead>
            <tbody>
              {(table as Row[]).map((row) => (
                <tr
                  key={row.user_id}
                  className={`border-b cursor-pointer hover:bg-muted/50 ${selectedUserId === row.user_id ? "bg-muted" : ""}`}
                  onClick={() => onSelectUser(row.user_id)}
                >
                  <td className="p-2">{row.rank}</td>
                  <td className="p-2 font-mono text-xs">{row.user_id.slice(0, 12)}…</td>
                  <td className="p-2 font-semibold">{row.latest_score ?? "—"}</td>
                  <td className="p-2"><Badge variant={row.risk === "high" ? "destructive" : "secondary"}>{row.risk}</Badge></td>
                  <td className="p-2">{row.lender}</td>
                  <td className="p-2">{row.reopen_count ?? 0}</td>
                  <td className="p-2 text-xs max-w-xs truncate" title={row.why_matched_tooltip || undefined}>
                    {row.why_matched}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {!table.length && <p className="p-4 text-muted-foreground text-sm">No matching users.</p>}
        </CardContent>
      </Card>

      <EvidenceDrawer userId={selectedUserId} preview={selected?.evidence_preview} />
    </div>
  );
}

function mdLite(s: string) {
  return s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>");
}
