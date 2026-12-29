const SOURCES_SECTION = /\n{0,2}#{1,6}\s+Sources\s*(?:\n[\s\S]*)?$/i;

/** Split a report into body text and its trailing Sources section. */
export function splitReport(markdown = "") {
  const text = String(markdown);
  const match = text.match(SOURCES_SECTION);
  if (!match || match.index === undefined) {
    return { body: text.trim(), sourcesText: "" };
  }
  return {
    body: text.slice(0, match.index).trim(),
    sourcesText: match[0].trim(),
  };
}

export function stripSourcesSection(markdown = "") {
  return splitReport(markdown).body;
}

/** Remove a code fence that wraps the whole report. */
export function unwrapMarkdown(markdown = "") {
  const text = String(markdown).trim();
  const open = text.match(/^```(?:markdown|md)?[ \t]*\r?\n/i);
  if (!open) return text;
  const rest = text.slice(open[0].length);
  const close = rest.match(/\r?\n```[ \t]*$/);
  if (!close) return rest.trim();
  return rest.slice(0, close.index).trim();
}

/** Split markdown into normal text and code segments. */
export function splitCodeSegments(markdown = "") {
  const text = String(markdown);
  const pattern = /(```[\s\S]*?```|`[^`\n]*`)/g;
  const segments = [];
  let lastIndex = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ text: text.slice(lastIndex, match.index), code: false });
    }
    segments.push({ text: match[0], code: true });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) {
    segments.push({ text: text.slice(lastIndex), code: false });
  }
  return segments;
}

/**
 * Turn [1] and [1, 2] citations into links that point at the source list.
 * Citation numbers that are not in the source list are removed.
 */
export function linkifyCitations(markdown = "", citations = []) {
  const validIds = new Set(citations.map((source) => Number(source.id)));
  if (validIds.size === 0) {
    return String(markdown).replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, "");
  }
  return splitCodeSegments(markdown)
    .map((segment) => {
      if (segment.code) return segment.text;
      return segment.text.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_match, group) => {
        const numbers = [
          ...new Set(
            group
              .split(",")
              .map((part) => Number(part.trim()))
              .filter((number) => validIds.has(number)),
          ),
        ];
        if (numbers.length === 0) return "";
        return numbers
          .map((number) => `[${number}](#source-${number})`)
          .join(", ");
      });
    })
    .join("");
}
