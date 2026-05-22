import { create } from "zustand";
import type { Hit, QueryResponse } from "@/lib/api";

type State = {
  loading: boolean;
  error: string | null;
  response: QueryResponse | null;
  selectedUserId: string | null;
  setSelectedUserId: (id: string | null) => void;
  setResponse: (r: QueryResponse | null) => void;
  setLoading: (v: boolean) => void;
  setError: (e: string | null) => void;
};

export const useQueryStore = create<State>((set) => ({
  loading: false,
  error: null,
  response: null,
  selectedUserId: null,
  setSelectedUserId: (id) => set({ selectedUserId: id }),
  setResponse: (r) => set({ response: r }),
  setLoading: (v) => set({ loading: v }),
  setError: (e) => set({ error: e }),
}));

export function resultsRows(response: QueryResponse | null): Hit[] {
  return response?.results ?? [];
}
