import { ArrowUpRight, CircleAlert, Moon, Sun } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import {
  createBrowserRouter,
  Link,
  NavLink,
  Outlet,
  RouterProvider,
  ScrollRestoration,
  useLocation,
} from "react-router";
import { AboutPage, AddContentPage } from "./content-pages";
import { DocumentPage, HomePage, ResultsPage } from "./search-pages";
import { api } from "./api";
import type { Stats } from "./api";
import { Brand, EmptyState, WorkspaceContext } from "./ui";

function AppShell() {
  const [dark, setDark] = useState(false);
  // Index statistics (document count, categories) always come from the backend.
  const [stats, setStats] = useState<Stats | null>(null);
  const [recent, setRecent] = useState<string[]>([]);
  const [semantic, setSemantic] = useState(false);
  const location = useLocation();
  const inSearch =
    location.pathname === "/" || /^\/(?:search|document)(?:\/|$)/.test(location.pathname);

  function remember(query: string) {
    setRecent((previous) =>
      [query, ...previous.filter((item) => item.toLowerCase() !== query.toLowerCase())].slice(0, 3),
    );
  }

  const refreshStats = useCallback(() => {
    api.stats().then(setStats, () => setStats(null));
  }, []);
  useEffect(refreshStats, [refreshStats]);

  return (
    <WorkspaceContext.Provider
      value={{
        stats,
        refreshStats,
        recent,
        clearRecent: () => setRecent([]),
        remember,
        semantic,
        setSemantic,
      }}
    >
      <div className="app-shell" data-theme={dark ? "dark" : "light"}>
        <a className="skip-link" href="#main">
          Skip to content
        </a>
        <header className="site-header">
          <div className="header-inner">
            <Brand />
            <div className="header-actions">
              <nav className="header-nav" aria-label="Main navigation">
                <Link
                  className={inSearch ? "nav-active" : undefined}
                  aria-current={inSearch ? "page" : undefined}
                  to="/"
                >
                  Search
                </Link>
                <NavLink
                  className={({ isActive }) => (isActive ? "nav-active" : undefined)}
                  to="/add"
                >
                  Add Content
                </NavLink>
                <NavLink
                  className={({ isActive }) => (isActive ? "nav-active" : undefined)}
                  to="/about"
                >
                  About
                </NavLink>
              </nav>
              <span className="header-divider" aria-hidden="true" />
              <button
                className="icon-button theme-button"
                type="button"
                aria-label={`Switch to ${dark ? "light" : "dark"} mode`}
                title={`Switch to ${dark ? "light" : "dark"} mode`}
                onClick={() => setDark(!dark)}
              >
                {dark ? <Sun size={18} /> : <Moon size={18} />}
              </button>
            </div>
          </div>
        </header>
        <Outlet />
        <footer className="site-footer">
          <div className="header-inner footer-inner">
            <div className="footer-brand">
              <Brand small />
              <span className="footer-divider" />
              <span>University search project</span>
            </div>
            <div className="footer-links">
              <Link to="/about">
                About this project <ArrowUpRight size={14} />
              </Link>
            </div>
          </div>
        </footer>
      </div>
      <ScrollRestoration />
    </WorkspaceContext.Provider>
  );
}

function RouteFallback() {
  return (
    <main className="content-width inner-page" id="main">
      <EmptyState
        icon={<CircleAlert size={25} />}
        title="This page isn’t available"
        description="Return to the home page to continue exploring the university index."
      >
        <Link className="button button-primary" to="/">
          Return to search
        </Link>
      </EmptyState>
    </main>
  );
}

const router = createBrowserRouter([
  {
    Component: AppShell,
    children: [
      { index: true, Component: HomePage },
      { path: "search", Component: ResultsPage },
      { path: "document/:id", Component: DocumentPage },
      { path: "add", Component: AddContentPage },
      { path: "about", Component: AboutPage },
      { path: "*", Component: RouteFallback },
    ],
  },
]);

export default function App() {
  return <RouterProvider router={router} />;
}
