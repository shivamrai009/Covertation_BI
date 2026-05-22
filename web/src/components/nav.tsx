"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";

const links = [
  { href: "/query", label: "Insights" },
  { href: "/debug", label: "Debugger" },
  { href: "/label", label: "Labeling" },
];

export function Nav() {
  const path = usePathname();
  return (
    <nav className="flex gap-4 border-b border-border px-6 py-3 text-sm">
      <span className="font-semibold mr-4">Conversation BI</span>
      {links.map((l) => (
        <Link key={l.href} href={l.href} className={cn(path === l.href && "font-medium underline")}>
          {l.label}
        </Link>
      ))}
    </nav>
  );
}
