import {
  Atom,
  BookOpen,
  ChartColumn,
  Check,
  ChevronDown,
  Cog,
  Coins,
  Cpu,
  Dna,
  GraduationCap,
  Info,
  Landmark,
  Search,
  Sigma,
  X,
} from "lucide-react";
import { createContext, useContext, useEffect, useId, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent, ReactNode } from "react";
import { Link, useNavigate } from "react-router";
import { api, searchLink } from "./api";
import type { Stats } from "./api";

// Icons for the subject categories the backend reports; unknown ones fall back to a book.
const icons: Record<string, typeof BookOpen> = {
  "Computer Science": Cpu,
  Mathematics: Sigma,
  Physics: Atom,
  Statistics: ChartColumn,
  Engineering: Cog,
  Economics: Landmark,
  Biology: Dna,
  Finance: Coins,
};
export const categoryIcon = (category: string) => icons[category] ?? BookOpen;

type Workspace = {
  stats: Stats | null; // null while loading or when the backend is down
  refreshStats: () => void;
  recent: string[];
  clearRecent: () => void;
  remember: (query: string) => void;
  semantic: boolean;
  setSemantic: (value: boolean) => void;
};

export const WorkspaceContext = createContext<Workspace | null>(null);

export function useWorkspace() {
  const workspace = useContext(WorkspaceContext);
  if (!workspace) throw new Error("Search workspace is not available.");
  return workspace;
}

export function Brand({ small = false }: { small?: boolean }) {
  return (
    <Link className={`brand ${small ? "brand-small" : ""}`} to="/" aria-label="UniSearch home">
      <span className="brand-mark">
        <GraduationCap size={21} strokeWidth={1.75} />
      </span>
      <span>
        Uni<span className="brand-accent">Search</span>
      </span>
    </Link>
  );
}

export function SemanticToggle({
  checked,
  onChange,
  showInfo = true,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  showInfo?: boolean;
}) {
  const id = useId();
  return (
    <div className="semantic-control">
      <button
        className="switch-label"
        type="button"
        role="switch"
        aria-checked={checked}
        aria-describedby={id}
        onClick={() => onChange(!checked)}
      >
        <span className="switch-track">
          <span />
        </span>
        Semantic search
      </button>
      {showInfo ? (
        <span className="tooltip-anchor">
          <button
            type="button"
            aria-label="About semantic search"
            aria-describedby={id}
            className="info-button"
          >
            <Info size={15} />
          </button>
          <span className="tooltip" role="tooltip" id={id}>
            Finds results with similar meaning, not just exact words
          </span>
        </span>
      ) : (
        <span className="sr-only" id={id}>
          Finds results with similar meaning, not just exact words
        </span>
      )}
    </div>
  );
}

export function SearchBar({
  initial = "",
  category = "",
  compact = false,
  semantic,
  onSemanticChange,
  showInfo = true,
}: {
  initial?: string;
  category?: string;
  compact?: boolean;
  semantic: boolean;
  onSemanticChange: (checked: boolean) => void;
  showInfo?: boolean;
}) {
  const [input, setInput] = useState(initial);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const ref = useRef<HTMLInputElement>(null);
  const id = useId();
  const navigate = useNavigate();
  const { recent, remember } = useWorkspace();
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const normalized = input.trim().toLowerCase();
  // Matching recent searches first, then phrase completions from the papers (already
  // matched by the server, so they are not filtered again here).
  const matches = normalized
    ? [
        ...new Set([
          ...recent.filter((item) => item.toLowerCase().startsWith(normalized)),
          ...suggestions,
        ]),
      ]
        .filter((item) => item.toLowerCase() !== normalized)
        .slice(0, 8)
    : [];
  const expanded = open && matches.length > 0;

  // Ask the backend for word completions, at most once per 150 ms of typing.
  useEffect(() => {
    if (!open || !input.trim()) return setSuggestions([]);
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      api.suggest(input, controller.signal).then(
        (body) => setSuggestions(body.suggestions),
        () => setSuggestions([]),
      );
    }, 150);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [input, open]);

  useEffect(() => {
    function focusSearch(event: globalThis.KeyboardEvent) {
      if (
        event.key !== "/" ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        (event.target instanceof HTMLElement &&
          (event.target.closest("input, textarea, select") || event.target.isContentEditable))
      )
        return;
      event.preventDefault();
      ref.current?.focus();
    }
    window.addEventListener("keydown", focusSearch);
    return () => window.removeEventListener("keydown", focusSearch);
  }, []);

  function submit(query: string) {
    const value = query.trim();
    setInput(value);
    setOpen(false);
    if (value) remember(value);
    navigate(searchLink(value, "", semantic));
  }

  function onKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      setOpen(false);
    } else if (matches.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      setOpen(true);
      setActive(
        expanded
          ? (active + (event.key === "ArrowDown" ? 1 : matches.length - 1)) % matches.length
          : 0,
      );
    } else if (event.key === "Enter" && expanded) {
      event.preventDefault();
      submit(matches[active] ?? input);
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!input.trim() && category) {
      setOpen(false);
      return;
    }
    submit(input);
  }

  return (
    <form
      role="search"
      className={`search-form ${compact ? "search-compact" : ""}`}
      onSubmit={onSubmit}
    >
      <div className="search-field-wrap">
        <div className="search-field">
          <Search className="search-glyph" size={22} />
          <input
            ref={ref}
            type="text"
            role="combobox"
            aria-label="Search documents"
            aria-autocomplete="list"
            aria-expanded={expanded}
            aria-controls={expanded ? id : undefined}
            aria-activedescendant={expanded ? `${id}-${active}` : undefined}
            autoComplete="off"
            value={input}
            onKeyDown={onKeyDown}
            onFocus={() => {
              setOpen(true);
              setActive(0);
            }}
            onBlur={() => setOpen(false)}
            onChange={(event) => {
              setInput(event.target.value);
              setOpen(true);
              setActive(0);
            }}
            placeholder={
              compact
                ? "Search documents…"
                : "Search papers, topics, authors, and more…"
            }
          />
          {input && (
            <button
              type="button"
              className="icon-button clear-input"
              aria-label="Clear search input"
              onClick={() => {
                setInput("");
                ref.current?.focus();
              }}
            >
              <X size={17} />
            </button>
          )}
          <button type="submit" className="button button-primary submit-search">
            Search
          </button>
        </div>
        {expanded && (
          <ul className="autocomplete" role="listbox" id={id} aria-label="Search suggestions">
            {matches.map((item, index) => {
              // bold the part the user has not typed yet, like most search engines
              const typed = item.toLowerCase().startsWith(normalized) ? normalized.length : 0;
              return (
                <li
                  key={item}
                  id={`${id}-${index}`}
                  role="option"
                  aria-selected={index === active}
                  className={index === active ? "suggestion-active" : ""}
                  onPointerMove={() => setActive(index)}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => submit(item)}
                >
                  <Search size={16} />
                  <span>
                    {item.slice(0, typed)}
                    <strong>{item.slice(typed)}</strong>
                  </span>
                  {index === active && <kbd aria-hidden="true">↵</kbd>}
                </li>
              );
            })}
          </ul>
        )}
      </div>
      <div className="search-options">
        {!compact && (
          <span className="shortcut">
            <kbd>/</kbd> <span>to focus search</span>
          </span>
        )}
        <SemanticToggle checked={semantic} onChange={onSemanticChange} showInfo={showInfo} />
      </div>
    </form>
  );
}

export function Highlight({ text, query }: { text: string; query: string }) {
  const words = [...new Set(query.match(/[\p{L}\p{N}]+/gu) ?? [])]
    .filter((word) => word.length > 2)
    .sort((a, b) => b.length - a.length);
  if (!words.length) return <>{text}</>;
  const terms = new RegExp(`(\\b(?:${words.join("|")})s?\\b)`, "giu");
  return (
    <>
      {text.split(terms).map((part, index) => (index % 2 ? <mark key={index}>{part}</mark> : part))}
    </>
  );
}

export function CategoryBadge({ category }: { category: string }) {
  const Icon = categoryIcon(category);
  return (
    <span className="badge badge-category">
      <Icon size={13} />
      {category}
    </span>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  children,
}: {
  icon: ReactNode;
  title: string;
  description: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty-state">
      <span className="empty-icon">{icon}</span>
      <h2>{title}</h2>
      <p>{description}</p>
      {children && <div className="empty-actions">{children}</div>}
    </div>
  );
}

export function FilterGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="filter-group" open>
      <summary>
        {title}
        <ChevronDown size={16} />
      </summary>
      <div className="filter-fields">{children}</div>
    </details>
  );
}

export function Toast({
  title,
  query,
  onClose,
}: {
  title: string;
  query: string;
  onClose: () => void;
}) {
  return (
    <aside className="toast" aria-label="Indexing notification">
      <span className="toast-icon">
        <Check size={19} />
      </span>
      <div>
        <strong role="status">{title}</strong>
        <Link to={searchLink(query)} onClick={onClose}>
          Search for it <span aria-hidden="true">→</span>
        </Link>
      </div>
      <button
        type="button"
        className="icon-button"
        onClick={onClose}
        aria-label="Dismiss notification"
      >
        <X size={16} />
      </button>
    </aside>
  );
}
