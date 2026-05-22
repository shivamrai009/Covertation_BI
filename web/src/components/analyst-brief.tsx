"use client";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

type Report = {
  executive_summary: string;
  metrics: Record<string, number | string | null>;
  cohorts: Record<string, { name: string; count: number }[]>;
};

export function AnalystBrief({ report }: { report: Report }) {
  return (
    <div className="space-y-4">
      <Card className="border-primary/20 bg-muted/30">
        <CardHeader>
          <CardTitle className="text-base font-medium">Executive summary</CardTitle>
        </CardHeader>
        <CardContent className="text-sm prose prose-sm max-w-none" dangerouslySetInnerHTML={{ __html: mdLite(report.executive_summary) }} />
      </Card>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {Object.entries(report.metrics).map(([k, v]) => (
          <Card key={k}>
            <CardContent className="p-3">
              <p className="text-xs text-muted-foreground capitalize">{k.replace(/_/g, " ")}</p>
              <p className="text-lg font-semibold">{v ?? "—"}</p>
            </CardContent>
          </Card>
        ))}
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        {Object.entries(report.cohorts).map(([group, items]) =>
          items?.length ? (
            <Card key={group}>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm capitalize">{group.replace(/_/g, " ")}</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-wrap gap-2">
                {items.slice(0, 6).map((c) => (
                  <Badge key={c.name}>{c.name} ({c.count})</Badge>
                ))}
              </CardContent>
            </Card>
          ) : null
        )}
      </div>
    </div>
  );
}

function mdLite(s: string) {
  return s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>");
}
