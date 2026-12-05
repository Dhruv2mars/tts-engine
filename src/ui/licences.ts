// The licence list this site publishes (/licenses.json), and which models need the person to accept their licence first.
import { useEffect, useState } from 'react';

type Lic = { name?: string; spdx?: string; url?: string };
export type FeaturedLicence = { repo: string; name: string; license: Lic; hostedHere?: string; attribution?: string; useRestrictions?: string | null; requiresAcceptance?: boolean; notices?: string[] };
export type LicenseFile = {
  summary?: string;
  featured?: FeaturedLicence[];
  packs?: { prefix: string; derivedFrom: string; served: boolean; license: Lic; attribution?: string; reason?: string }[];
  thirdParty?: { id?: string; name: string; version?: string; served?: boolean; license: Lic | string; attribution?: string; notices?: string[] }[];
};
export const licName = (l: Lic | string | undefined) => (typeof l === 'string' ? l : l?.name ?? l?.spdx ?? 'see licence');

/** undefined while loading, null when it could not be read. */
export function useLicenceFile() {
  const [file, setFile] = useState<LicenseFile | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    fetch('/licenses.json').then((r) => (r.ok ? r.json() : null)).then((j) => { if (live) setFile(j && typeof j === 'object' ? j : null); }, () => { if (live) setFile(null); });
    return () => { live = false; };
  }, []);
  return file;
}

const KEY = 'tts-engine:licence-accepted';
const read = (): Record<string, { licence: string; url?: string; at: number }> => { try { return JSON.parse(localStorage.getItem(KEY) ?? '{}') ?? {}; } catch { return {}; } };
export const accepted = (id: string, licence: string) => read()[id]?.licence === licence;
export function accept(id: string, licence: string, url?: string) {
  try { localStorage.setItem(KEY, JSON.stringify({ ...read(), [id]: { licence, url, at: Date.now() } })); } catch { /* private mode: asked again next visit */ }
}

/** Licences with use-based restrictions (the RAIL family) need an explicit yes before the first download. */
export function gateFor(m: { id: string; installed: boolean; license: { name: string; url: string } }, file: LicenseFile | null | undefined) {
  const entry = file?.featured?.find((f) => f.repo === m.id);
  const needs = entry?.requiresAcceptance ?? /\brail\b|openrail/i.test(m.license.name + ' ' + (entry?.license.spdx ?? ''));
  if (!needs || m.installed || accepted(m.id, m.license.name)) return null;
  return { restrictions: entry?.useRestrictions ?? null, url: m.license.url || entry?.license.url || '' };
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
