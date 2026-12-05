// Licences with use-based restrictions (the RAIL family, e.g. Supertonic 3's OpenRAIL-M) need an explicit yes before a
// model's first download, from a person (the UI's licence panel) or an agent (accept_license: true on install_model,
// load_model or speak). The answer is remembered per browser profile under one localStorage key, so the UI and the
// agent tools agree. Which licences need it, and the summary of their restrictions, come from /licenses.json.

type Lic = { name?: string; spdx?: string; url?: string };
export type FeaturedLicence = { repo: string; name: string; license: Lic; hostedHere?: string; attribution?: string; useRestrictions?: string | null; requiresAcceptance?: boolean; notices?: string[] };
export type LicenseFile = {
  summary?: string;
  featured?: FeaturedLicence[];
  packs?: { prefix: string; derivedFrom: string; served: boolean; license: Lic; attribution?: string; reason?: string }[];
  thirdParty?: { id?: string; name: string; version?: string; served?: boolean; license: Lic | string; attribution?: string; notices?: string[] }[];
};
type Model = { id: string; installed: boolean; license: { name: string; url: string } };

export const LICENCE_KEY = 'tts-engine:licence-accepted';
const read = (): Record<string, { licence: string; url?: string; at: number; by?: string }> => {
  try { return JSON.parse(localStorage.getItem(LICENCE_KEY) ?? '{}') ?? {}; } catch { return {}; }
};
export const accepted = (id: string, licence: string) => read()[id]?.licence === licence;
export function accept(id: string, licence: string, url?: string, by: 'person' | 'agent' = 'person') {
  try { localStorage.setItem(LICENCE_KEY, JSON.stringify({ ...read(), [id]: { licence, url, at: Date.now(), by } })); } catch { /* private mode: asked again next visit */ }
}

let fileP: Promise<LicenseFile | null> | null = null;
/** /licenses.json, fetched once per page (null when it cannot be read). */
export function licenceFile(): Promise<LicenseFile | null> {
  fileP ??= fetch('/licenses.json').then((r) => (r.ok ? r.json() : null)).then((j) => (j && typeof j === 'object' ? j as LicenseFile : null), () => null);
  fileP.then((f) => { if (!f) fileP = null; });
  return fileP;
}

/** Does this licence restrict use (and so need acceptance)? Independent of what this browser has accepted. */
export function restricted(m: Model, file: LicenseFile | null | undefined) {
  const entry = file?.featured?.find((f) => f.repo === m.id);
  const needs = entry?.requiresAcceptance ?? /\brail\b|openrail/i.test(m.license.name + ' ' + (entry?.license.spdx ?? ''));
  if (!needs) return null;
  return {
    name: entry?.license.name ?? m.license.name,
    restrictions: entry?.useRestrictions ?? null,
    // the licence text itself where licenses.json has it, else the model card's link
    url: entry?.license.url || m.license.url || '',
  };
}

/** What a person or agent must accept before this model's first download, or null (no restrictions, already accepted, or
 *  installed). */
export function gateFor(m: Model, file: LicenseFile | null | undefined) {
  const r = restricted(m, file);
  if (!r || m.installed || accepted(m.id, m.license.name)) return null;
  return r;
}
