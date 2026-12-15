import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  CalendarDays,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Clock3,
  Database,
  FileText,
  Search,
  SearchX,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useLocation, useParams, useSearchParams } from "react-router";
import { api, formatDate, searchLink } from "./api";
import type { SearchResponse, UniversityDocument } from "./api";
import {
  CategoryBadge,
  categoryIcon,
  EmptyState,
  FilterGroup,
  Highlight,
  SearchBar,
  useWorkspace,
} from "./ui";

function HeroDecor() {
  return (
    <svg
      className="hero-decor"
      viewBox="0 0 1440 500"
      preserveAspectRatio="xMidYMid slice"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient
          id="sheetWash"
          x1="0"
          y1="0"
          x2="1"
          y2="1"
          gradientUnits="objectBoundingBox"
        >
          <stop stopColor="#e7effe" stopOpacity=".5" />
          <stop offset="1" stopColor="#f7faff" stopOpacity="0" />
        </linearGradient>
        <pattern id="diagramDots" width="16" height="16" patternUnits="userSpaceOnUse">
          <circle cx="2" cy="2" r="1" fill="currentColor" opacity=".37" />
        </pattern>
      </defs>
      <g transform="translate(61 78)">
        <rect x="0" y="0" width="235" height="242" fill="url(#diagramDots)" opacity=".63" />
        <path
          d="M6 103h94m-47-47v93M216 190v39m-20-19h41"
          stroke="currentColor"
          opacity=".36"
          strokeDasharray="3 5"
        />
        <g
          transform="translate(39 72)"
          stroke="currentColor"
          strokeLinejoin="round"
          strokeLinecap="round"
        >
          <path d="M19 92 94 55l77 38-75 39Z" opacity=".42" />
          <path d="M19 77 94 40l77 38-75 39Z" fill="url(#sheetWash)" opacity=".67" />
          <path d="M19 62 94 25l77 38-75 39Z" fill="url(#sheetWash)" />
          <path d="m46 63 48-24 48 24-47 24-49-24Zm23 0 25-12 25 12-24 12-26-12Z" opacity=".53" />
          <circle cx="19" cy="62" r="3" fill="var(--hero)" />
          <circle cx="171" cy="63" r="3" fill="var(--hero)" />
          <circle cx="96" cy="102" r="3" fill="var(--hero)" />
        </g>
        <path
          d="M9 189h12m-6-6v12m173-172h12m-6-6v12M234 113h12m-6-6v12"
          stroke="currentColor"
          strokeLinecap="round"
        />
      </g>
      <g transform="translate(1135 84)">
        <rect x="9" y="13" width="235" height="218" fill="url(#diagramDots)" opacity=".62" />
        <g stroke="currentColor" strokeWidth="1">
          <circle cx="133" cy="115" r="70" opacity=".49" strokeDasharray="3 5" />
          <circle cx="133" cy="115" r="45" opacity=".56" />
          <circle cx="133" cy="115" r="26" opacity=".38" />
          <path d="M133 28v174M46 115h174" opacity=".39" />
          <path d="M73 66 133 115l61-41m-61 41 49 53M133 115l-51 48" opacity=".74" />
          <g fill="var(--hero)">
            <circle cx="73" cy="66" r="5" />
            <circle cx="194" cy="74" r="5" />
            <circle cx="182" cy="168" r="5" />
            <circle cx="82" cy="163" r="4" />
            <circle cx="133" cy="115" r="8" />
          </g>
          <circle cx="133" cy="115" r="3" fill="currentColor" stroke="none" />
          <path d="M221 32h12m-6-6v12M26 180h12m-6-6v12m172 31h12m-6-6v12" strokeLinecap="round" />
        </g>
      </g>
    </svg>
  );
}

export function HomePage() {
  const { stats, recent, clearRecent, semantic, setSemantic, remember } = useWorkspace();
  // The four largest categories in the index become the "Explore" shortcuts.
  const homeCategories = Object.entries(stats?.category_counts ?? {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([name]) => name);
  return (
    <main id="main" className="home-page">
      <section className="hero" aria-labelledby="hero-title">
        <HeroDecor />
        <div className="hero-inner">
          <h1 id="hero-title">
            Uni<span>Search</span>
          </h1>
          <SearchBar semantic={semantic} onSemanticChange={setSemantic} showInfo={false} />
          <div className="explore">
            <span>Explore:</span>
            {homeCategories.map((category) => {
              const Icon = categoryIcon(category);
              return (
                <Link
                  key={category}
                  className="category-chip"
                  to={searchLink("", category, semantic)}
                >
                  <Icon size={16} />
                  {category}
                </Link>
              );
            })}
          </div>
        </div>
      </section>
      <section className="recent-section content-width" aria-labelledby="recent-heading">
        <div className="section-heading">
          <div>
            <h2 id="recent-heading">
              <Clock3 size={20} /> Recent searches
            </h2>
            <p>Pick up where you left off.</p>
          </div>
          {recent.length > 0 && (
            <button
              type="button"
              className="button button-ghost clear-history"
              onClick={clearRecent}
            >
              Clear history
            </button>
          )}
        </div>
        {recent.length ? (
          <div className="recent-grid">
            {recent.map((query) => (
              <Link
                className="recent-card"
                key={query}
                to={searchLink(query, "", semantic)}
                onClick={() => remember(query)}
              >
                <span className="recent-icon">
                  <Search size={17} />
                </span>
                <span>{query}</span>
                <ArrowUpRight className="recent-arrow" size={16} />
              </Link>
            ))}
          </div>
        ) : (
          <p className="recent-empty">Your searches will appear here as you explore the index.</p>
        )}
      </section>
    </main>
  );
}

function ResultCard({
  doc,
  query,
  score,
  from,
}: {
  doc: UniversityDocument;
  query: string;
  score: number;
  from: string;
}) {
  return (
    <article className="result-card">
      <div className="result-source">
        <span className="source-icon">
          <FileText size={15} />
        </span>
        <span>{doc.source}</span>
        <ChevronRight size={13} />
        <span className="source-path">{doc.path.replaceAll("/", " / ")}</span>
      </div>
      <h2>
        <Link
          to={`/document/${doc.id}${query ? `?${new URLSearchParams({ q: query })}` : ""}`}
          state={{ from }}
        >
          {doc.title}
          <ArrowUpRight size={16} />
        </Link>
      </h2>
      <p className="result-snippet">
        <Highlight text={doc.content} query={query} />
      </p>
      <div className="result-meta">
        <CategoryBadge category={doc.category} />
        <span className="badge">
          <CalendarDays size={13} />
          {formatDate(doc.date)}
        </span>
        <span className="badge badge-department">{doc.department}</span>
        {query && (
          <span className="relevance" title={`Relevance score: ${score} out of 100`}>
            <span className="relevance-bars" aria-hidden="true">
              {[1, 2, 3, 4].map((n) => (
                <i key={n} className={score >= n * 20 ? "filled" : ""} />
              ))}
            </span>
            {score}% match
          </span>
        )}
      </div>
    </article>
  );
}

function ResultSkeleton() {
  return (
    <div className="results-list" role="status" aria-label="Searching documents">
      {Array.from({ length: 4 }, (_, index) => (
        <div className="result-card skeleton" key={index} aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
          <span />
        </div>
      ))}
    </div>
  );
}

function Pagination({
  current,
  total,
  go,
}: {
  current: number;
  total: number;
  go: (page: number) => void;
}) {
  if (total <= 1) return null;
  const pages = Array.from(
    new Set(
      [1, 2, ...(current <= 3 ? [3] : []), current - 1, current, current + 1, total].filter(
        (value) => value > 0 && value <= total,
      ),
    ),
  ).sort((a, b) => a - b);
  return (
    <nav className="pagination" aria-label="Results pagination">
      <button
        className="button button-secondary"
        disabled={current <= 1}
        onClick={() => go(current - 1)}
      >
        <ChevronLeft size={16} />
        <span>Previous</span>
      </button>
      {pages.map((value, index) => (
        <span className="pagination-item" key={value}>
          {index > 0 && value - pages[index - 1] > 1 && (
            <span className="pagination-gap" aria-hidden="true">
              …
            </span>
          )}
          <button
            className={`page-number ${value === current ? "page-active" : ""}`}
            aria-current={value === current ? "page" : undefined}
            aria-label={`Page ${value}`}
            onClick={() => go(value)}
          >
            {value}
          </button>
        </span>
      ))}
      <button
        className="button button-secondary"
        disabled={current >= total}
        onClick={() => go(current + 1)}
      >
        <span>Next</span>
        <ChevronRight size={16} />
      </button>
    </nav>
  );
}

export function ResultsPage() {
  const { stats, setSemantic } = useWorkspace();
  const [params, setParams] = useSearchParams();
  const location = useLocation();
  const query = params.get("q")?.trim() ?? "";
  const category = params.get("category") ?? "";
  const semantic = params.get("semantic") === "1";
  const department = params.get("department") ?? "";
  const sort = params.get("sort") ?? "";
  const from = params.get("from") ?? "";
  const to = params.get("to") ?? "";
  const [showFilters, setShowFilters] = useState(false);
  // The URL is the single source of truth: every change to it runs one backend query.
  const signature = params.toString();
  const [response, setResponse] = useState<{
    for: string;
    result: SearchResponse | null;
    error: string;
  }>({ for: "", result: null, error: "" });
  const loading = response.for !== signature;
  const { result, error } = response;

  useEffect(() => {
    const controller = new AbortController(); // a newer query cancels the older one
    api.search(new URLSearchParams(signature), controller.signal).then(
      (body) => setResponse({ for: signature, result: body, error: "" }),
      (err: Error) => {
        if (!controller.signal.aborted)
          setResponse({ for: signature, result: null, error: err.message });
      },
    );
    return () => controller.abort();
  }, [signature]);

  function update(name: string, value: string) {
    const next = new URLSearchParams(params);
    if (value) next.set(name, value);
    else next.delete(name);
    if (name !== "page") next.delete("page");
    setParams(next, { preventScrollReset: true });
  }

  function changeSemantic(next: boolean) {
    setSemantic(next);
    update("semantic", next ? "1" : "");
  }

  function resetFilters() {
    const next = new URLSearchParams(params);
    for (const name of ["category", "department", "sort", "from", "to", "page"]) next.delete(name);
    setParams(next, { preventScrollReset: true });
  }

  const dateInvalid = Boolean(from && to && from > to);
  const filtersActive = Boolean(category || department || from || to || sort);
  const categories = stats?.categories ?? Object.keys(result?.facets ?? {});
  // Keep the chosen department selectable even if the current results no longer contain it.
  const departments = [...new Set([...(result?.departments ?? []), ...(department ? [department] : [])])];

  return (
    <main id="main" className="results-page">
      <section className="result-search-shell" aria-label="Search options">
        <div className="content-width result-search-inner">
          <SearchBar
            key={query}
            compact
            initial={query}
            category={category}
            semantic={semantic}
            onSemanticChange={changeSemantic}
          />
        </div>
      </section>
      <div className="content-width results-main">
        <div className="results-heading">
          <div className="eyebrow results-eyebrow">
            <Database size={14} /> arXiv research index
          </div>
          <h1>{query ? "Search results" : category || "Browse documents"}</h1>
          <p className="stats" role="status">
            {loading ? (
              "Searching the index…"
            ) : !result ? (
              "Search unavailable"
            ) : (
              <>
                About <strong>{result.total.toLocaleString()}</strong>{" "}
                {result.total === 1 ? "result" : "results"}{" "}
                <span>
                  ({result.elapsed < 0.01 ? "<0.01" : result.elapsed.toFixed(2)} seconds
                  {result.memory_mb != null && ` · ${Math.round(result.memory_mb)} MB RAM`})
                </span>
                {query && (
                  <>
                    {" "}
                    for <strong className="stats-query">“{query}”</strong>
                  </>
                )}
                {result.partial && <span> · no document has every word, showing partial matches</span>}
              </>
            )}
          </p>
        </div>
        {semantic && (
          <div className="semantic-banner">
            <Sparkles size={17} />
            <span>
              {result?.terms.length ? "Also showing results for:" : "Semantic search is on"}
            </span>
            {result?.terms.map((term) => (
              <Link className="badge" key={term} to={searchLink(term, category, true)}>
                {term}
              </Link>
            ))}
          </div>
        )}
        <button
          type="button"
          className="button button-secondary mobile-filter"
          aria-expanded={showFilters}
          aria-controls="search-filters"
          onClick={() => setShowFilters(!showFilters)}
        >
          <SlidersHorizontal size={17} /> {showFilters ? "Hide filters" : "Show filters"}
        </button>
        <div className="result-layout">
          <aside
            id="search-filters"
            className={`filters ${showFilters ? "filters-open" : ""}`}
            aria-label="Filter search results"
          >
            <div className="filters-heading">
              <h2>
                <SlidersHorizontal size={17} /> Filters
              </h2>
              {filtersActive && (
                <button className="button button-ghost" onClick={resetFilters}>
                  Reset
                </button>
              )}
            </div>
            <FilterGroup title="Category">
              {["", ...categories].map((value) => (
                <label className="filter-radio" key={value}>
                  <input
                    type="radio"
                    name="category"
                    checked={category === value}
                    onChange={() => update("category", value)}
                  />
                  <span>{value || "All categories"}</span>
                  <span className="filter-count">
                    {result ? (value ? (result.facets[value] ?? 0) : result.base_total) : "–"}
                  </span>
                </label>
              ))}
            </FilterGroup>
            <FilterGroup title="Sort by">
              <select
                className="control"
                aria-label="Sort by"
                value={sort}
                onChange={(event) => update("sort", event.target.value)}
              >
                <option value="">Relevance</option>
                <option value="newest">Newest</option>
              </select>
            </FilterGroup>
            <FilterGroup title="Date range">
              <label className="filter-date">
                From
                <input
                  className="control"
                  aria-invalid={dateInvalid || undefined}
                  type="date"
                  value={from}
                  onChange={(event) => update("from", event.target.value)}
                />
              </label>
              <label className="filter-date">
                To
                <input
                  className="control"
                  aria-invalid={dateInvalid || undefined}
                  type="date"
                  value={to}
                  onChange={(event) => update("to", event.target.value)}
                />
              </label>
              {dateInvalid && (
                <p className="field-error" role="alert">
                  The end date must be on or after the start date.
                </p>
              )}
            </FilterGroup>
            <FilterGroup title="Subcategory">
              <select
                className="control"
                aria-label="Subcategory"
                value={department}
                onChange={(event) => update("department", event.target.value)}
              >
                <option value="">All subcategories</option>
                {departments.map((value) => (
                  <option key={value}>{value}</option>
                ))}
              </select>
            </FilterGroup>
          </aside>
          <section aria-label="Matching documents">
            {loading ? (
              <ResultSkeleton />
            ) : !result ? (
              <EmptyState
                icon={<CircleAlert size={26} />}
                title="Search couldn’t finish"
                description={error || "Something went wrong while reading the index."}
              >
                <button className="button button-primary" onClick={() => window.location.reload()}>
                  Try again
                </button>
              </EmptyState>
            ) : !result.total ? (
              <EmptyState
                icon={<SearchX size={26} />}
                title="No results found"
                description={
                  dateInvalid
                    ? "Adjust the start and end dates and try again."
                    : "Check your spelling, try a more general search, or adjust your filters."
                }
              >
                {!semantic && query && (
                  <button className="button button-primary" onClick={() => changeSemantic(true)}>
                    <Sparkles size={16} /> Try semantic search
                  </button>
                )}
                {filtersActive && (
                  <button className="button button-secondary" onClick={resetFilters}>
                    Reset filters
                  </button>
                )}
                {!filtersActive && (
                  <Link className="button button-secondary" to={searchLink("")}>
                    Browse all documents
                  </Link>
                )}
              </EmptyState>
            ) : (
              <>
                <div className="results-list">
                  {result.results.map(({ doc, score }) => (
                    <ResultCard
                      key={doc.id}
                      doc={doc}
                      query={query}
                      score={score}
                      from={`${location.pathname}${location.search}`}
                    />
                  ))}
                </div>
                <Pagination
                  current={result.page}
                  total={result.pages}
                  go={(value) => {
                    update("page", value === 1 ? "" : String(value));
                    window.scrollTo(0, 0);
                  }}
                />
              </>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}

export function DocumentPage() {
  const { id = "" } = useParams();
  const [params] = useSearchParams();
  const location = useLocation();
  const query = params.get("q") ?? "";
  // undefined while loading, null when the backend has no such document
  const [doc, setDoc] = useState<UniversityDocument | null | undefined>(undefined);
  const [error, setError] = useState("");
  const back =
    typeof location.state?.from === "string" && location.state.from.startsWith("/search")
      ? location.state.from
      : searchLink(query);

  useEffect(() => {
    let current = true; // ignore a late answer after navigating to another document
    setDoc(undefined);
    api.document(id).then(
      (body) => current && setDoc(body),
      (err: Error) => {
        if (!current) return;
        setDoc(null);
        setError(err.message);
      },
    );
    return () => {
      current = false;
    };
  }, [id]);

  return (
    <main id="main" className="content-width inner-page document-page">
      <Link className="back-link" to={back}>
        <ArrowLeft size={17} /> Back to results
      </Link>
      {doc === undefined ? (
        <p role="status">Loading document…</p>
      ) : doc ? (
        <>
          <div className="page-intro">
            <div className="eyebrow results-eyebrow">
              <FileText size={15} /> Indexed document
            </div>
            <h1>{doc.title}</h1>
            <p>
              {doc.source} <span aria-hidden="true">·</span> {doc.path.replaceAll("/", " / ")}
            </p>
          </div>
          <dl className="document-meta">
            <div>
              <dt>Category</dt>
              <dd>
                <CategoryBadge category={doc.category} />
              </dd>
            </div>
            <div>
              <dt>Updated</dt>
              <dd>{formatDate(doc.date)}</dd>
            </div>
            <div>
              <dt>Subcategory</dt>
              <dd>{doc.department}</dd>
            </div>
            <div>
              <dt>Source</dt>
              <dd>
                {doc.url ? (
                  <a href={doc.url} target="_blank" rel="noreferrer">
                    {doc.source} <ArrowUpRight size={13} />
                  </a>
                ) : (
                  doc.source
                )}
              </dd>
            </div>
          </dl>
          <article className="document-body">
            {doc.authors && (
              <>
                <h2>Authors</h2>
                <p>{doc.authors}</p>
              </>
            )}
            <h2>Abstract</h2>
            <p>
              <Highlight query={query} text={doc.content} />
            </p>
          </article>
        </>
      ) : (
        <EmptyState
          icon={<FileText size={25} />}
          title="Document not found"
          description={error || "Search the index to find available documents."}
        >
          <Link className="button button-primary" to={back}>
            Search documents <ArrowRight size={16} />
          </Link>
        </EmptyState>
      )}
    </main>
  );
}
