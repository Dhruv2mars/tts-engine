/** Markdown for the agent bridge CLI section of /llms.txt and /agents.md; base is the site URL. */
export function cliDocs(base: string): string;
/** Inserts cliDocs before "## How to call it" (or appends it). */
export function withCliDocs(text: string, base: string): string;
