// @ts-check
// Hugging Face Hub client: public repos only, anonymous, metadata and file URLs. Requests carry only repo ids, revisions
// and file paths (no tokens, cookies or referrer).
export const HUB = 'https://huggingface.co';

/** @typedef {{ rfilename: string, size?: number, blobId?: string, lfs?: { sha256: string, size: number } }} Sibling */
/** @typedef {{ id: string, sha: string, private?: boolean, gated?: boolean | string, disabled?: boolean, siblings: Sibling[],
 *   cardData?: any, config?: any, library_name?: string, pipeline_tag?: string, tags?: string[], author?: string }} RepoInfo */

const ID = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;

/** "owner/name" or "owner/name@revision" -> { repo, revision } (revision undefined when not given).
 *  @param {string} ref */
export function parseRef(ref) {
  if (typeof ref !== 'string') throw new TypeError('model ref must be a string like "owner/name" or "owner/name@revision"');
  let s = ref.trim().replace(/^https?:\/\/(www\.)?(huggingface\.co|hf\.co)\//, '').replace(/\/+$/, '');
  const tree = /^([^/]+\/[^/@]+)\/(?:tree|blob|resolve)\/([^/]+)/.exec(s);
  if (tree) s = tree[1] + '@' + tree[2];
  const at = s.indexOf('@');
  const repo = at < 0 ? s : s.slice(0, at), revision = at < 0 ? undefined : s.slice(at + 1);
  if (!ID.test(repo) || repo.includes('..') || repo.length > 96) throw new Error('not a Hugging Face model id: "' + ref + '" (expected owner/name or owner/name@revision)');
  if (revision !== undefined && !/^[\w.\/-]{1,128}$/.test(revision)) throw new Error('bad revision in "' + ref + '"');
  return { repo, revision };
}

/** URL of a file at a pinned revision. @param {string} repo @param {string} revision @param {string} path @param {'model' | 'dataset'} [kind] */
export function fileUrl(repo, revision, path, kind = 'model') {
  return HUB + (kind === 'dataset' ? '/datasets/' : '/') + repo + '/resolve/' + encodeURIComponent(revision) + '/' + path.split('/').map(encodeURIComponent).join('/');
}

export class HubError extends Error {
  /** @param {string} message @param {number} status */
  constructor(message, status) { super(message); this.status = status; }
}

/** @param {string} url */
async function getJson(url) {
  let r;
  try { r = await fetch(url, { credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-cache' }); }
  catch (e) { throw new HubError('Hugging Face is unreachable (' + (/** @type {any} */ (e)?.message ?? e) + ')', 0); }
  if (!r.ok) throw new HubError('HTTP ' + r.status, r.status);
  return r.json();
}

/** Repo metadata at a revision (default branch when omitted), with per-file sizes, LFS sha256 and git blob ids.
 *  @param {string} repo @param {string} [revision] @param {'model' | 'dataset'} [kind] @returns {Promise<RepoInfo>} */
export async function repoInfo(repo, revision, kind = 'model') {
  const base = HUB + '/api/' + (kind === 'dataset' ? 'datasets/' : 'models/') + repo;
  const url = revision ? base + '/revision/' + encodeURIComponent(revision) + '?blobs=true' : base + '?blobs=true';
  try { return await getJson(url); }
  catch (e) {
    const s = /** @type {any} */ (e).status;
    if (s === 401 || s === 403 || s === 404) {
      throw new HubError(revision ? repo + '@' + revision + ' was not found, or the repo is private or gated (this app only reads public repos anonymously)'
        : repo + ' was not found, or the repo is private (this app only reads public repos anonymously)', s);
    }
    throw e;
  }
}

/** A small text/JSON file from a repo (configs only, never weights). @param {string} repo @param {string} sha @param {string} path */
export async function smallJson(repo, sha, path) { return getJson(fileUrl(repo, sha, path)); }

const LICENSES = /** @type {Record<string, [string, string]>} */ ({
  'apache-2.0': ['Apache-2.0', 'https://www.apache.org/licenses/LICENSE-2.0'],
  mit: ['MIT', 'https://opensource.org/license/mit'],
  'cc-by-4.0': ['CC BY 4.0', 'https://creativecommons.org/licenses/by/4.0/'],
  'cc-by-sa-4.0': ['CC BY-SA 4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'],
  'cc-by-nc-4.0': ['CC BY-NC 4.0', 'https://creativecommons.org/licenses/by-nc/4.0/'],
  'cc-by-nc-sa-4.0': ['CC BY-NC-SA 4.0', 'https://creativecommons.org/licenses/by-nc-sa/4.0/'],
  'cc0-1.0': ['CC0 1.0', 'https://creativecommons.org/publicdomain/zero/1.0/'],
  openrail: ['OpenRAIL', 'https://huggingface.co/blog/open_rail'],
  'openrail++': ['OpenRAIL++', 'https://huggingface.co/blog/open_rail'],
  'bigscience-openrail-m': ['BigScience OpenRAIL-M', 'https://bigscience.huggingface.co/blog/bigscience-openrail-m'],
  'creativeml-openrail-m': ['CreativeML OpenRAIL-M', 'https://huggingface.co/spaces/CompVis/stable-diffusion-license'],
  'bsd-3-clause': ['BSD-3-Clause', 'https://opensource.org/license/bsd-3-clause'],
  'gpl-3.0': ['GPL-3.0', 'https://www.gnu.org/licenses/gpl-3.0.html'],
  'mpl-2.0': ['MPL-2.0', 'https://www.mozilla.org/MPL/2.0/'],
});

/** Licence from the model card metadata (and the repo's LICENSE file, if any). @param {RepoInfo} info @param {string} [extra] attribution suffix */
export function licenseOf(info, extra = '') {
  const card = info.cardData ?? {};
  let id = Array.isArray(card.license) ? card.license[0] : card.license;
  if (!id) id = info.tags?.find((t) => t.startsWith('license:'))?.slice(8);
  const page = HUB + '/' + info.id + '/tree/' + info.sha;
  const file = info.siblings.find((s) => /^LICEN[SC]E(\.(md|txt))?$/i.test(s.rfilename))?.rfilename;
  let name, url;
  if (!id) { name = 'not stated in the model card'; url = file ? HUB + '/' + info.id + '/blob/' + info.sha + '/' + file : page; }
  else if (id === 'other') { name = card.license_name ?? 'other (see the model card)'; url = card.license_link ?? (file ? HUB + '/' + info.id + '/blob/' + info.sha + '/' + file : page); }
  else { [name, url] = LICENSES[id] ?? [id, file ? HUB + '/' + info.id + '/blob/' + info.sha + '/' + file : page]; }
  const base = (card.base_model ? [].concat(card.base_model) : []).join(', ');
  const attribution = info.id + ' (revision ' + info.sha.slice(0, 7) + ') by ' + (info.author ?? info.id.split('/')[0]) + ' on Hugging Face' +
    (base ? ', based on ' + base : '') + '; licence: ' + name + '.' + (extra ? ' ' + extra : '');
  return { name, url, attribution };
}

/** Download descriptor for a file in a repo snapshot: key in the local store, size, and how to verify it.
 *  @param {RepoInfo} info @param {string} path @param {'model' | 'dataset'} [kind] */
export function hubFile(info, path, kind = 'model') {
  const s = info.siblings.find((x) => x.rfilename === path);
  if (!s) throw new Error(info.id + '@' + info.sha.slice(0, 7) + ' has no file ' + path);
  if (s.lfs?.sha256) return { path, key: s.lfs.sha256, bytes: s.lfs.size ?? s.size ?? 0, sha256: s.lfs.sha256, url: fileUrl(info.id, info.sha, path, kind), source: 'hf' };
  if (!s.blobId || s.size === undefined) throw new Error('the Hub gave no size or hash for ' + path);
  return { path, key: 'git-' + s.blobId, bytes: s.size, gitOid: s.blobId, url: fileUrl(info.id, info.sha, path, kind), source: 'hf' };
}
