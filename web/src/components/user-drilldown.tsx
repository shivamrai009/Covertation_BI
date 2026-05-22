"use client";
import { useEffect, useState } from "react";
import { getUser } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function UserDrilldown({ userId }: { userId: string | null }) {
  const [data, setData] = useState<{ chunks: { chunk_text: string; start_ts: string; topics: string }[]; messages: { sender: string; text: string; timestamp: string }[] } | null>(null);

  useEffect(() => {
    if (!userId) return setData(null);
    getUser(userId).then(setData).catch(() => setData(null));
  }, [userId]);

  if (!userId || !data) return null;
  return (
    <Card>
      <CardHeader><CardTitle className="text-sm font-mono">User {userId}</CardTitle></CardHeader>
      <CardContent className="text-xs max-h-48 overflow-auto space-y-2">
        {data.chunks.slice(0, 3).map((c, i) => (
          <div key={i}><span className="text-muted-foreground">{c.start_ts}</span> · {c.topics}<pre className="mt-1 whitespace-pre-wrap">{c.chunk_text.slice(0, 400)}</pre></div>
        ))}
      </CardContent>
    </Card>
  );
}
