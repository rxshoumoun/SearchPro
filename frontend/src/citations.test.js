import { describe, expect, it } from "vitest";
import {
  linkifyCitations,
  splitReport,
  stripSourcesSection,
  unwrapMarkdown,
} from "./citations.js";

const SOURCES = [
  { id: 1, title: "One", url: "https://example.com/one" },
  { id: 2, title: "Two", url: "https://example.com/two" },
];

describe("splitReport", () => {
  it("separates the body from the Sources section", () => {
    const report = "## Title\n\nText [1].\n\n## Sources\n\n[1] One - https://example.com/one";
    const { body, sourcesText } = splitReport(report);
    expect(body).toBe("## Title\n\nText [1].");
    expect(sourcesText).toContain("[1] One");
  });

  it("returns the full text when there is no Sources section", () => {
    expect(stripSourcesSection("Plain report")).toBe("Plain report");
  });
});

describe("unwrapMarkdown", () => {
  it("removes a fence that wraps the whole report", () => {
    const report = "```markdown\n# Title\n\nText.\n```";
    expect(unwrapMarkdown(report)).toBe("# Title\n\nText.");
  });

  it("drops an unclosed opening fence", () => {
    expect(unwrapMarkdown("```markdown\n# Title\n\nText.")).toBe("# Title\n\nText.");
  });

  it("keeps reports that do not start with a fence", () => {
    expect(unwrapMarkdown("# Title\n\n```js\ncode\n```")).toContain("# Title");
  });
});

describe("linkifyCitations", () => {
  it("links valid citations to their source anchor", () => {
    const result = linkifyCitations("Fact [1] and more [2].", SOURCES);
    expect(result).toContain("[1](#source-1)");
    expect(result).toContain("[2](#source-2)");
  });

  it("handles grouped citations", () => {
    const result = linkifyCitations("Fact [1, 2].", SOURCES);
    expect(result).toBe("Fact [1](#source-1), [2](#source-2).");
  });

  it("removes citation numbers that have no source", () => {
    const result = linkifyCitations("Fact [9].", SOURCES);
    expect(result).not.toContain("(9)");
    expect(result).not.toContain("[9]");
    expect(result).toBe("Fact .");
  });

  it("removes invalid numbers from a mixed group", () => {
    const result = linkifyCitations("Fact [1, 9].", SOURCES);
    expect(result).toBe("Fact [1](#source-1).");
  });

  it("does not change citation text inside code", () => {
    const markdown = "Inline `arr[1]` and\n\n```\nvalue[1]\n```\n\nFact [1].";
    const result = linkifyCitations(markdown, SOURCES);
    expect(result).toContain("`arr[1]`");
    expect(result).toContain("value[1]");
    expect(result).toContain("[1](#source-1)");
  });
});
