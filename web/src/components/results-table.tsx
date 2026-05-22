"use client";
import {
  ColumnDef,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { useMemo, useState } from "react";
import type { Hit } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";

function exportCsv(rows: Hit[]) {
  const header = ["user_id", "score", "topics", "lenders", "bm25", "rrf", "rerank"];
  const lines = rows.map((r) =>
    [r.user_id, r.score, r.topics, r.lenders, r.bm25_score ?? "", r.rrf_score ?? "", r.rerank_score ?? ""]
      .map((c) => `"${String(c).replace(/"/g, '""')}"`)
      .join(",")
  );
  const blob = new Blob([[header.join(","), ...lines].join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "results.csv";
  a.click();
}

export function ResultsTable({ data, onRowClick }: { data: Hit[]; onRowClick?: (id: string) => void }) {
  const [filter, setFilter] = useState("");
  const columns = useMemo<ColumnDef<Hit>[]>(
    () => [
      { accessorKey: "user_id", header: "User", cell: (c) => <span className="font-mono text-xs">{c.getValue() as string}</span> },
      { accessorKey: "score", header: "Score" },
      { accessorKey: "bm25_score", header: "BM25" },
      { accessorKey: "rrf_score", header: "RRF" },
      { accessorKey: "rerank_score", header: "Rerank" },
      { accessorKey: "topics", header: "Topics" },
      {
        id: "flags",
        header: "Flags",
        cell: ({ row }) =>
          (row.original.contamination_flags || []).map((f) => (
            <Badge key={f} className="mr-1 bg-amber-50">
              {f}
            </Badge>
          )),
      },
    ],
    []
  );

  const table = useReactTable({
    data,
    columns,
    state: { globalFilter: filter },
    onGlobalFilterChange: setFilter,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    initialState: { pagination: { pageSize: 15 } },
  });

  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input placeholder="Filter…" value={filter} onChange={(e) => setFilter(e.target.value)} className="max-w-xs" />
        <Button variant="outline" onClick={() => exportCsv(table.getFilteredRowModel().rows.map((r) => r.original))}>
          Export CSV
        </Button>
      </div>
      <div className="border rounded-md overflow-auto">
        <table className="w-full text-sm">
          <thead className="bg-muted">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((h) => (
                  <th key={h.id} className="text-left p-2 cursor-pointer" onClick={h.column.getToggleSortingHandler()}>
                    {flexRender(h.column.columnDef.header, h.getContext())}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody>
            {table.getRowModel().rows.map((row) => (
              <tr
                key={row.id}
                className="border-t hover:bg-muted/50 cursor-pointer"
                onClick={() => onRowClick?.(row.original.user_id)}
              >
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="p-2">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex gap-2">
        <Button variant="outline" disabled={!table.getCanPreviousPage()} onClick={() => table.previousPage()}>
          Prev
        </Button>
        <Button variant="outline" disabled={!table.getCanNextPage()} onClick={() => table.nextPage()}>
          Next
        </Button>
        <span className="text-xs text-muted-foreground self-center">
          Page {table.getState().pagination.pageIndex + 1} / {table.getPageCount()}
        </span>
      </div>
    </div>
  );
}
