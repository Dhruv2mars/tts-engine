// The licence list this site publishes (/licenses.json), and which models need the person to accept their licence first.
// The rule and the remembered answers are shared with the agent tools (src/agent/licence.ts).
import { useEffect, useState } from 'react';
import { licenceFile, type LicenseFile } from '../agent/licence';

export { accept, accepted, gateFor, type FeaturedLicence, type LicenseFile } from '../agent/licence';

type Lic = { name?: string; spdx?: string; url?: string };
export const licName = (l: Lic | string | undefined) => (typeof l === 'string' ? l : l?.name ?? l?.spdx ?? 'see licence');

/** undefined while loading, null when it could not be read. */
export function useLicenceFile() {
  const [file, setFile] = useState<LicenseFile | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    licenceFile().then((j) => { if (live) setFile(j); });
    return () => { live = false; };
  }, []);
  return file;
}

/** "OpenRAIL-M Attachment A: you agree not to use the model (a) ...; (b) ...; ... Read the full licence ..." -> intro, items, outro. */
export function splitRestrictions(s: string) {
  const start = s.search(/\s\(a\)\s/);
  if (start < 0) return { intro: s, items: [] as string[], outro: '' };
  const intro = s.slice(0, start).trim();
  let rest = s.slice(start).trim();
  const end = rest.lastIndexOf('. ');
  const outro = end > 0 ? rest.slice(end + 2).trim() : '';
  if (end > 0) rest = rest.slice(0, end);
  const items = rest.split(/;\s*(?=\([a-z, ]+\)\s)/).map((x) => x.replace(/^\([a-z, ]+\)\s*/, '').trim()).filter(Boolean);
  return { intro, items, outro };
}
