"use client";
import { useState } from "react";
import { postQuery, type AnalystReport } from "@/lib/api";
import { useQueryStore } from "@/store/query-store";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { AnalystWorkbench } from "@/components/analyst-workbench";

type Mode = "executive" | "analyst" | "investigation";

export default function QueryPage() {
  const [q, setQ] = useState("Find users whose credit score is less than 500");
  const [mode, setMode] = useState<Mode>("executive");
  const { loading, error, response, selectedUserId, setSelectedUserId, setResponse, setLoading, setError } = useQueryStore();

  async function run() {
    setLoading(true);
    setError(null);
    setSelectedUserId(null);
    try {
      setResponse(await postQuery(q, true, mode));
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  const report = response?.report as AnalystReport | undefined;

  return (
    <div className="space-y-4 max-w-6xl">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Conversation Analytics</h1>
        <select className="border rounded h-9 px-2 text-sm" value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
          <option value="executive">Executive</option>
          <option value="analyst">Analyst</option>
          <option value="investigation">Investigation</option>
        </select>
      </div>
      <div className="flex gap-2">
        <Input className="flex-1" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && run()} placeholder="Ask an analytical or discovery question…" />
        <Button onClick={run} disabled={loading}>{loading ? "Analyzing…" : "Analyze"}</Button>
      </div>
      {error && <p className="text-red-600 text-sm">{error}</p>}
      {report && (
        <AnalystWorkbench
          report={report}
          sqlPreview={report.sql_preview || response?.plan?.sql_preview as string}
          selectedUserId={selectedUserId}
          onSelectUser={setSelectedUserId}
          showSql={mode === "analyst"}
        />
      )}
    </div>
  );
}
