import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { linkifyCitations, splitReport, unwrapMarkdown } from "../citations.js";
import { ExternalLink } from "./Icons.jsx";

function domainOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

export default function MarkdownReport({
  markdown = "",
  citations = [],
  anchorPrefix = "report",
}) {
  const clean = unwrapMarkdown(markdown);
  const safeCitations = Array.isArray(citations) ? citations : [];
  const citationById = new Map(
    safeCitations.map((source) => [Number(source.id), source]),
  );
  const body = splitReport(clean).body;
  const prepared = safeCitations.length ? linkifyCitations(body, safeCitations) : body;
  const prefix = String(anchorPrefix).replace(/[^A-Za-z0-9_-]/g, "-");

  return (
    <>
      <div className="markdown-body">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            a({ href, children }) {
              if (href && href.startsWith("#source-")) {
                const sourceId = href.slice("#source-".length);
                const source = citationById.get(Number(sourceId));
                return (
                  <a
                    href={href}
                    className="citation"
                    title={source ? source.title || source.url : `Source ${sourceId}`}
                    onClick={(event) => {
                      event.preventDefault();
                      const target = document.getElementById(
                        `${prefix}-source-${sourceId}`,
                      );
                      if (target) {
                        target.scrollIntoView({ behavior: "smooth", block: "center" });
                        target.classList.add("highlight");
                        window.setTimeout(() => target.classList.remove("highlight"), 1400);
                      }
                    }}
                  >
                    [{children}]
                  </a>
                );
              }
              return (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            },
          }}
        >
          {prepared}
        </ReactMarkdown>
      </div>

      {safeCitations.length > 0 && (
        <section className="sources" aria-label="Sources">
          <div className="sources-header">
            <h4>Sources</h4>
            <span className="sources-count">{safeCitations.length}</span>
          </div>
          <ol className="sources-list">
            {safeCitations.map((source) => {
              const domain = domainOf(source.url);
              return (
                <li
                  key={source.id}
                  id={`${prefix}-source-${source.id}`}
                  className={`source-card ${source.cited ? "cited" : ""}`}
                >
                  <span className="source-index">[{source.id}]</span>
                  <a
                    className="source-link"
                    href={source.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <span className="source-title">{source.title || source.url}</span>
                    {domain && <span className="source-domain">{domain}</span>}
                  </a>
                  <ExternalLink size={13} className="source-external" />
                </li>
              );
            })}
          </ol>
        </section>
      )}
    </>
  );
}
