"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

type Dist = { name: string; count: number };
type Row = {
  user_id: string;
  rank: number;
  score: number | null;
  risk: string;
  sentiment: string;
  confidence: string;
  why_matched: string;
  has_evidence: boolean;
};

export function AnalyticsDashboard({
  report,
  onSelectUser,
  expandedUser,
}: {
  report: {
    query_mode?: string;
    analytics?: { description?: string; sql?: string };
    sql_preview?: string;
    distributions?: Dist[];
    user_table?: Row[];
    metrics: Record<string, number | string | null>;
  };
  onSelectUser: (id: string) => void;
  expandedUser: string | null;
}) {
  if (report.query_mode !== "analytical") return null;
  const dist = report.distributions || [];
  const max = Math.max(1, ...dist.map((d) => d.count));
  const table = report.user_table || [];

  return (
    <div className="space-y-4">
      <Card className="border-emerald-500/30 bg-emerald-500/5">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium">Analytical result</CardTitle>
        </CardHeader>
        <CardContent className="text-sm space-y-1">
          <p>
            Filter: <strong>{String(report.metrics.analytical_filter || report.analytics?.description || "")}</strong>
          </p>
          <p className="text-xs text-muted-foreground font-mono break-all">
            {report.sql_preview || report.analytics?.sql || ""}
          </p>
        </CardContent>
      </Card>

      {dist.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Score distribution (matched cohort)</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            {dist.map((d) => (
              <div key={d.name} className="flex items-center gap-3 text-sm">
                <span className="w-20 shrink-0 text-muted-foreground">{d.name}</span>
                <div className="flex-1 h-6 bg-muted rounded overflow-hidden">
                  <div
                    className="h-full bg-primary/70 rounded"
                    style={{ width: `${(d.count / max) * 100}%`, minWidth: d.count ? 4 : 0 }}
                  />
                </div>
                <span className="w-10 text-right font-medium">{d.count}</span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Matching customers</CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-muted-foreground">
                  <th className="p-2">#</th>
                  <th className="p-2">User</th>
                  <th className="p-2">Score</th>
                  <th className="p-2">Risk</th>
                  <th className="p-2">Why matched</th>
                  <th className="p-2"></th>
                </tr>
              </thead>
              <tbody>
                {table.map((row) => (
                  <tr
                    key={row.user_id}
                    className={`border-b hover:bg-muted/50 cursor-pointer ${expandedUser === row.user_id ? "bg-muted/60" : ""}`}
                    onClick={() => onSelectUser(row.user_id)}
                  >
                    <td className="p-2">{row.rank}</td>
                    <td className="p-2 font-mono text-xs">{row.user_id.slice(0, 14)}…</td>
                    <td className="p-2 font-semibold">{row.score ?? "—"}</td>
                    <td className="p-2">
                      <Badge variant={row.risk === "high" ? "destructive" : "secondary"}>{row.risk}</Badge>
                    </td>
                    <td className="p-2 text-xs max-w-md truncate">{row.why_matched}</td>
                    <td className="p-2 text-xs text-primary">Evidence</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!table.length && (
            <p className="p-4 text-sm text-muted-foreground">No customers match this analytical filter in extracted facts.</p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
