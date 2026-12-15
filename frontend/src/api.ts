// Client for the Python search API (backend/indexer/server.py).
// In development Vite proxies /api to the backend, see vite.config.ts.
// In production set VITE_API_URL to the backend's URL (e.g. https://unisearch-api.onrender.com).
const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/+$/, "");

export type UniversityDocument = {
  id: string;
  title: string;
  content: string;
  authors: string;
  category: string;
  date: string;
  department: string;
  source: string;
  path: string;
  url: string;
};

export type SearchResponse = {
  total: number;
  page: number;
  pages: number;
  results: { doc: UniversityDocument; score: number }[];
  facets: Record<string, number>; // documents per category, before the category filter
  base_total: number;
  departments: string[];
  terms: string[]; // related word forms used by semantic search
  partial: boolean; // true when no document had every word, so any word was accepted
  elapsed: number; // seconds spent in the engine
  memory_mb: number | null; // RAM the search server uses right now
};

// Running count, average and latest duration of one kind of request.
export type Timing = { count: number; avg_ms: number; last_ms: number };

// Live numbers measured by the server since it started (see SearchEngine.stats).
export type Performance = {
  memory_mb: { current: number | null; peak: number | null };
  load_seconds: number; // time to open the index at start-up
  uptime_seconds: number;
  search: Timing;
  suggest: Timing; // autocomplete, one request per keystroke
  last_indexing: { documents: number; ms: number } | null; // latest upload
  semantic_vectors: boolean; // GloVe vectors loaded
};

export type Stats = {
  documents: number;
  added: number;
  vocabulary: number;
  barrels: number;
  categories: string[];
  category_counts: Record<string, number>;
  performance: Performance;
};

export type NewDocument = {
  title: string;
  content: string;
  category: string;
  date?: string;
  department?: string;
  source?: string;
};

// Every call throws an Error whose message can be shown to the user.
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api${path}`, init);
  } catch {
    throw new Error("The search server is not reachable. Make sure the backend is running.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error ?? `The server answered with status ${response.status}.`);
  return body as T;
}

export const api = {
  stats: () => request<Stats>("/stats"),
  // The results page passes its URL parameters straight through.
  search: (params: URLSearchParams, signal?: AbortSignal) =>
    request<SearchResponse>(`/search?${params}`, { signal }),
  suggest: (q: string, signal?: AbortSignal) =>
    request<{ suggestions: string[] }>(`/suggest?${new URLSearchParams({ q })}`, { signal }),
  document: (id: string) => request<UniversityDocument>(`/documents/${encodeURIComponent(id)}`),
  addDocuments: (documents: NewDocument[] | unknown) =>
    request<{ documents: UniversityDocument[] }>("/documents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(documents),
    }),
};

export function searchLink(query: string, category = "", semantic = false) {
  const params = new URLSearchParams();
  if (query.trim()) params.set("q", query.trim());
  if (category) params.set("category", category);
  if (semantic) params.set("semantic", "1");
  return `/search${params.size ? `?${params}` : ""}`;
}

export function formatDate(value: string) {
  if (!value) return "Undated";
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(`${value}T00:00:00Z`));
}

export function validDate(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(date.valueOf()) && date.toISOString().slice(0, 10) === value;
}
