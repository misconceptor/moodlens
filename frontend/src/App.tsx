import { useEffect, useState } from "react";
import About from "./pages/About";
import Arc from "./pages/Arc";
import Journal from "./pages/Journal";
import Studio from "./pages/Studio";

const ROUTES = {
  studio: "Studio",
  arc: "Arc",
  journal: "Journal",
  about: "About",
} as const;

type Route = keyof typeof ROUTES;

function readRoute(): Route {
  const hash = window.location.hash.replace(/^#\/?/, "");
  return (hash in ROUTES ? hash : "studio") as Route;
}

export default function App() {
  const [route, setRoute] = useState<Route>(readRoute);

  useEffect(() => {
    const onHashChange = () => setRoute(readRoute());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <header className="header">
        <div className="header__title">
          <h1>MoodLens</h1>
          <p className="tagline">Paste text, watch a face feel it.</p>
        </div>
        <nav aria-label="Sections">
          {(Object.keys(ROUTES) as Route[]).map((key) => (
            <a
              key={key}
              href={`#/${key}`}
              className={route === key ? "nav-link nav-link--active" : "nav-link"}
              aria-current={route === key ? "page" : undefined}
            >
              {ROUTES[key]}
            </a>
          ))}
        </nav>
      </header>

      <main id="main" tabIndex={-1}>
        {route === "studio" && <Studio />}
        {route === "arc" && <Arc />}
        {route === "journal" && <Journal />}
        {route === "about" && <About />}
      </main>

      <footer className="footer">
        <p className="muted-text">
          Every response carries its model and mapping versions, so a result can always be
          traced back to the configuration that produced it.
        </p>
      </footer>
    </div>
  );
}
