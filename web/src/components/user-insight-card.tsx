"use client";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export type UserInsight = {
  user_id: string;
  rank: number;
  confidence: string;
  why_matched: string[];
  topics: string[];
  lenders: string[];
  sentiment: string;
  snippets: string[];
  signals: string[];
  risk: string;
  last_active?: string;
};

export function UserInsightCard({ user, onSelect }: { user: UserInsight; onSelect?: (id: string) => void }) {
  const riskColor =
    user.risk === "high" ? "bg-red-50 text-red-800" : user.risk === "medium" ? "bg-amber-50 text-amber-800" : "bg-green-50 text-green-800";
  return (
    <Card className="cursor-pointer hover:border-primary/40" onClick={() => onSelect?.(user.user_id)}>
      <CardHeader className="pb-2 flex-row items-center justify-between">
        <CardTitle className="text-sm font-mono">#{user.rank} {user.user_id.slice(0, 12)}…</CardTitle>
        <div className="flex gap-1">
          <Badge className={riskColor}>{user.risk} risk</Badge>
          <Badge variant="outline">{user.confidence}</Badge>
        </div>
      </CardHeader>
      <CardContent className="text-sm space-y-2">
        <div>
          <p className="text-xs font-medium text-muted-foreground mb-1">Why matched</p>
          <ul className="list-disc pl-4 text-xs space-y-0.5">
            {user.why_matched.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
        {(user.topics.length > 0 || user.lenders.length > 0) && (
          <p className="text-xs">
            {user.topics.join(", ")} {user.lenders.length ? `· ${user.lenders.join(", ")}` : ""}
          </p>
        )}
        <div>
          <p className="text-xs font-medium text-muted-foreground mb-1">Evidence</p>
          {user.snippets.map((s, i) => (
            <blockquote key={i} className="border-l-2 pl-2 text-xs italic text-foreground/90 mb-1" dir="auto">
              {s}
            </blockquote>
          ))}
        </div>
        {user.signals.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {user.signals.map((s) => (
              <Badge key={s} className="text-[10px]">
                {s.replace(/_/g, " ")}
              </Badge>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
