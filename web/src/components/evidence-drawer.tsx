"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { getUser } from "@/lib/api";
import { useEffect, useState } from "react";

export function EvidenceDrawer({ userId, preview }: { userId: string | null; preview?: string }) {
  const [data, setData] = useState<{ chunks: { chunk_text: string; start_ts: string; topics: string }[] } | null>(null);

  useEffect(() => {
    if (!userId) {
      setData(null);
      return;
    }
    getUser(userId).then(setData).catch(() => setData(null));
  }, [userId]);

  if (!userId) return null;

  return (
    <Card className="border-l-4 border-l-primary">
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-mono">Evidence · {userId.slice(0, 16)}…</CardTitle>
      </CardHeader>
      <CardContent className="text-sm space-y-3 max-h-80 overflow-y-auto">
        {preview && <p className="text-muted-foreground italic border-l-2 pl-2">{preview}</p>}
        {data?.chunks?.slice(0, 4).map((c, i) => (
          <div key={i}>
            <p className="text-xs text-muted-foreground">{c.start_ts} · {c.topics}</p>
            <pre className="whitespace-pre-wrap text-xs mt-1">{c.chunk_text.slice(0, 600)}</pre>
          </div>
        ))}
        {!data?.chunks?.length && <p className="text-muted-foreground">Loading conversation…</p>}
      </CardContent>
    </Card>
  );
}
