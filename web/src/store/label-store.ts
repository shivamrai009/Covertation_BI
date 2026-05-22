import { create } from "zustand";

type LabelState = {
  annotator: string;
  queryIds: string[];
  queryId: string;
  idx: number;
  labels: Record<string, { grade: number }>;
  pool: { query: string; candidates: { slot_id: string; evidence: string; position: number }[]; total: number } | null;
  setAnnotator: (a: string) => void;
  setQueryIds: (ids: string[]) => void;
  setQueryId: (id: string) => void;
  setIdx: (i: number) => void;
  setLabels: (l: Record<string, { grade: number }>) => void;
  setPool: (p: LabelState["pool"]) => void;
};

export const useLabelStore = create<LabelState>((set) => ({
  annotator: "annotator_1",
  queryIds: [],
  queryId: "",
  idx: 0,
  labels: {},
  pool: null,
  setAnnotator: (a) => set({ annotator: a }),
  setQueryIds: (ids) => set({ queryIds: ids }),
  setQueryId: (id) => set({ queryId: id }),
  setIdx: (i) => set({ idx: i }),
  setLabels: (l) => set({ labels: l }),
  setPool: (p) => set({ pool: p }),
}));
