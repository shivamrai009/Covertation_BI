"use client";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { Hit } from "@/lib/api";

export function EvidencePanel({ hit, plan }: { hit: Hit | null; plan: Record<string, unknown> | null }) {
  if (!hit) return <Card><CardContent className="p-4 text-sm text-muted-foreground">Select a row</CardContent></Card>;
  return (
    <Card className="h-full">
      <CardHeader>
        <CardTitle className="text-sm font-mono">{hit.user_id}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        <div className="flex flex-wrap gap-2 text-xs">
          <span>score {hit.score?.toFixed(3)}</span>
          {hit.bm25_score != null && <span>bm25 {hit.bm25_score.toFixed(3)}</span>}
          {hit.rrf_score != null && <span>rrf {hit.rrf_score.toFixed(3)}</span>}
          {hit.rerank_score != null && <span>rerank {hit.rerank_score.toFixed(3)}</span>}
        </div>
        {plan && (
          <pre className="bg-muted p-2 rounded text-xs overflow-auto max-h-32">{JSON.stringify(plan.filters, null, 2)}</pre>
        )}
        <pre className="whitespace-pre-wrap text-xs border rounded p-3 max-h-96 overflow-auto" dir="auto">
          {hit.evidence}
        </pre>
      </CardContent>
    </Card>
  );
}
