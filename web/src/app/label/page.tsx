"use client";
import { useEffect, useCallback } from "react";
import { getEvalPool, getEvalQueries, submitEval } from "@/lib/api";
import { useLabelStore } from "@/store/label-store";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const GRADES = [
  { g: 0, l: "Irrelevant" },
  { g: 1, l: "Weak" },
  { g: 2, l: "Relevant" },
  { g: 3, l: "Highly relevant" },
];

export default function LabelPage() {
  const { annotator, queryIds, queryId, idx, labels, pool, setAnnotator, setQueryIds, setQueryId, setIdx, setLabels, setPool } =
    useLabelStore();

  const loadPool = useCallback(async (qid: string) => {
    const data = await getEvalPool(qid, annotator);
    setPool({ query: data.query, candidates: data.candidates, total: data.total });
    const merged: Record<string, { grade: number }> = {};
    for (const [sid, lab] of Object.entries(data.labels || {})) {
      merged[sid] = { grade: (lab as { grade: number }).grade };
    }
    setLabels(merged);
  }, [annotator, setPool, setLabels]);

  useEffect(() => {
    getEvalQueries().then((ids) => {
      setQueryIds(ids);
      if (ids.length && !queryId) setQueryId(ids[0]);
    });
  }, [setQueryIds, setQueryId, queryId]);

  useEffect(() => {
    if (queryId) loadPool(queryId);
  }, [queryId, loadPool]);

  const cand = pool?.candidates?.[idx];
  const labeled = Object.keys(labels).length;

  async function save() {
    if (!queryId) return;
    await submitEval(annotator, queryId, labels);
  }

  function setGrade(g: number) {
    if (!cand) return;
    setLabels({ ...labels, [cand.slot_id]: { grade: g } });
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key >= "0" && e.key <= "3") setGrade(Number(e.key));
      if (e.key === "n") setIdx(Math.min(idx + 1, (pool?.candidates.length ?? 1) - 1));
      if (e.key === "p") setIdx(Math.max(idx - 1, 0));
      if (e.key === "s") save();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="space-y-4 max-w-3xl">
      <h1 className="text-xl font-semibold">Human Labeling (blind)</h1>
      <div className="flex gap-2 flex-wrap">
        <Input className="w-40" value={annotator} onChange={(e) => setAnnotator(e.target.value)} placeholder="Annotator" />
        <select className="border rounded h-9 px-2 text-sm" value={queryId} onChange={(e) => { setQueryId(e.target.value); setIdx(0); }}>
          {queryIds.map((id) => (
            <option key={id} value={id}>{id}</option>
          ))}
        </select>
        <span className="text-sm self-center">{labeled}/{pool?.total ?? 0} labeled · keys 0-3 n p s</span>
      </div>
      {pool && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">{queryId}</CardTitle>
            <p className="text-sm font-normal">{pool.query}</p>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="text-xs text-muted-foreground">Candidate {idx + 1}/{pool.candidates.length} · {cand?.slot_id}</p>
            <pre className="whitespace-pre-wrap text-sm border rounded p-4 min-h-[120px]" dir="auto">
              {cand?.evidence}
            </pre>
            <div className="flex gap-2 flex-wrap">
              {GRADES.map(({ g, l }) => (
                <Button
                  key={g}
                  variant={labels[cand?.slot_id ?? ""]?.grade === g ? "default" : "outline"}
                  onClick={() => setGrade(g)}
                >
                  {g}: {l}
                </Button>
              ))}
            </div>
            <div className="flex gap-2">
              <Button variant="outline" onClick={() => setIdx(Math.max(0, idx - 1))}>Prev</Button>
              <Button variant="outline" onClick={() => setIdx(Math.min(pool.candidates.length - 1, idx + 1))}>Next</Button>
              <Button onClick={save}>Save query</Button>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
