"use client";
import { useState } from "react";
import { postDebug } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

function TraceTable({ title, rows }: { title: string; rows: { message_id?: string; score: number }[] }) {
  return (
    <Card>
      <CardHeader><CardTitle className="text-sm">{title}</CardTitle></CardHeader>
      <CardContent className="max-h-48 overflow-auto text-xs font-mono">
        {rows?.length ? rows.map((r, i) => (
          <div key={i} className="flex justify-between border-b py-1">
            <span className="truncate max-w-[200px]">{r.message_id}</span>
            <span>{r.score?.toFixed(4)}</span>
          </div>
        )) : <span className="text-muted-foreground">—</span>}
      </CardContent>
    </Card>
  );
}

export default function DebugPage() {
  const [q, setQ] = useState("Find users discussing settlement offers");
  const [trace, setTrace] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    try {
      setTrace(await postDebug(q));
    } catch (e) {
      setTrace({ error: String(e) });
    } finally {
      setLoading(false);
    }
  }

  const turns = (trace?.turns as Record<string, unknown>[]) || [];

  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Retrieval Debugger</h1>
      <div className="flex gap-2">
        <Input className="flex-1" value={q} onChange={(e) => setQ(e.target.value)} />
        <Button onClick={run} disabled={loading}>Trace</Button>
      </div>
      {trace && (
        <>
          <p className="text-xs">system={String(trace.system)} · filter={String(trace.filter_mode)} · candidates={String(trace.n_candidates ?? "—")}</p>
          <div className="grid md:grid-cols-4 gap-3">
            <TraceTable title="BM25" rows={trace.bm25 as { message_id: string; score: number }[]} />
            <TraceTable title="Dense" rows={trace.dense as { message_id: string; score: number }[]} />
            <TraceTable title="RRF" rows={trace.rrf as { message_id: string; score: number }[]} />
            <TraceTable title="Rerank" rows={trace.rerank as { message_id: string; score: number }[]} />
          </div>
          <Card>
            <CardHeader><CardTitle className="text-sm">Turn traces</CardTitle></CardHeader>
            <CardContent className="overflow-auto max-h-64 text-xs">
              <table className="w-full">
                <thead><tr><th className="text-left p-1">user</th><th>bm25</th><th>dense</th><th>rrf</th><th>rerank</th><th>flags</th><th>kept</th></tr></thead>
                <tbody>
                  {turns.map((t, i) => (
                    <tr key={i} className="border-t">
                      <td className="p-1 font-mono truncate max-w-[120px]">{String(t.user_id)}</td>
                      <td>{Number(t.bm25_score).toFixed(2)}</td>
                      <td>{Number(t.dense_score).toFixed(2)}</td>
                      <td>{Number(t.rrf_score).toFixed(3)}</td>
                      <td>{Number(t.rerank_score).toFixed(2)}</td>
                      <td>{(t.contamination_flags as string[])?.join(", ")}</td>
                      <td>{t.kept ? "✓" : "✗"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
