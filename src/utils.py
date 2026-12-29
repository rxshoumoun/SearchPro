import re


def format_to_plaintext(markdown_text: str) -> str:
    """Processes and parses markdown text to remove formatting."""
    # Remove headings
    text = re.sub(r'#+\s', '', markdown_text)
    # Remove horizontal rules
    text = re.sub(r'\n---\n', '\n', text)
    # Remove bold and italics
    text = re.sub(r'\*\*(.*?)\*\*|__(.*?)__', r'\1\2', text)
    text = re.sub(r'\*(.*?)\*|_(.*?)_', r'\1\2', text)
    # Remove list items
    text = re.sub(r'^\s*[\*\-+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    # Remove blockquotes and code blocks
    text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'`(.*?)`', r'\1', text)
    # Clean up extra newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
