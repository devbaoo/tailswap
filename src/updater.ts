import { execFile } from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as https from 'https';
import * as os from 'os';
import * as path from 'path';
import { promisify } from 'util';

const execFileAsync = promisify(execFile);

export const DEFAULT_UPDATE_REPO = 'devbaoo/tailswap';
export const UPDATE_CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000; // 6 hours
const MAX_ASSET_BYTES = 25 * 1024 * 1024; // 25 MB
const ASSET_NAME_RE = /^(?:claude-auto-switcher|tailswap)-.*\.zip$/i;

export interface UpdateInfo {
  currentVersion: string;
  latestVersion: string;
  releaseUrl: string;
  assetUrl?: string;
  assetName?: string;
  publishedAt?: string;
  updateAvailable: boolean;
  checkedAt: number;
}

export interface ReleaseFetcherResult {
  tagName: string;
  htmlUrl: string;
  assetUrl?: string;
  assetName?: string;
  publishedAt?: string;
  prerelease?: boolean;
  draft?: boolean;
}

export interface ApplyUpdateResult {
  ok: boolean;
  fromVersion: string;
  toVersion: string;
  installedDir?: string;
  error?: string;
}

export type ReleaseFetcher = (repo: string, currentVersion: string) => Promise<ReleaseFetcherResult | undefined>;
export type UpdateApplier = (opts: {
  assetUrl: string;
  targetVersion: string;
  currentVersion: string;
  installDir: string;
}) => Promise<ApplyUpdateResult>;

export function isTrustedReleaseAssetUrl(raw: string | undefined): boolean {
  if (!raw || typeof raw !== 'string') return false;
  try {
    const u = new URL(raw);
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    return host === 'github.com' || host.endsWith('.githubusercontent.com');
  } catch {
    return false;
  }
}

/** Parses "v1.2.3" or "1.2.3" into [major, minor, patch]. Returns undefined for invalid strings. */
export function parseSemver(raw: string | undefined): [number, number, number] | undefined {
  if (!raw) return undefined;
  const m = /^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$/i.exec(raw.trim());
  if (!m) return undefined;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

/** True when `latest` is strictly greater than `current` (major.minor.patch). */
export function isNewerVersion(latest: string | undefined, current: string | undefined): boolean {
  const a = parseSemver(latest);
  const b = parseSemver(current);
  if (!a || !b) return false;
  if (a[0] !== b[0]) return a[0] > b[0];
  if (a[1] !== b[1]) return a[1] > b[1];
  return a[2] > b[2];
}

export function normalizeVersion(raw: string): string {
  return raw.trim().replace(/^v/i, '');
}

/** Fetches the latest GitHub release metadata over HTTPS with an 8s timeout. Never throws on network errors. */
export function fetchLatestGithubRelease(
  repo: string = DEFAULT_UPDATE_REPO,
  currentVersion = '0.0.0',
  timeoutMs = 8_000,
): Promise<ReleaseFetcherResult | undefined> {
  return new Promise((resolve) => {
    const req = https.get(
      {
        hostname: 'api.github.com',
        path: `/repos/${repo}/releases/latest`,
        headers: {
          Accept: 'application/vnd.github+json',
          'User-Agent': `claude-auto-switcher/${normalizeVersion(currentVersion)}`,
        },
        timeout: timeoutMs,
      },
      (res) => {
        if (res.statusCode !== 200) {
          res.resume();
          resolve(undefined);
          return;
        }
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          try {
            const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
              tag_name?: unknown;
              html_url?: unknown;
              published_at?: unknown;
              prerelease?: unknown;
              draft?: unknown;
              assets?: Array<{ name?: unknown; browser_download_url?: unknown }>;
            };
            if (typeof parsed.tag_name !== 'string' || !parsed.tag_name.trim()) {
              resolve(undefined);
              return;
            }
            const zipAsset = Array.isArray(parsed.assets)
              ? parsed.assets.find(
                  (a) =>
                    a &&
                    typeof a.name === 'string' &&
                    ASSET_NAME_RE.test(a.name) &&
                    typeof a.browser_download_url === 'string' &&
                    isTrustedReleaseAssetUrl(a.browser_download_url),
                )
              : undefined;
            resolve({
              tagName: parsed.tag_name.trim(),
              htmlUrl:
                typeof parsed.html_url === 'string' && parsed.html_url.startsWith('https://')
                  ? parsed.html_url
                  : `https://github.com/${repo}/releases/latest`,
              ...(zipAsset
                ? { assetUrl: zipAsset.browser_download_url as string, assetName: zipAsset.name as string }
                : {}),
              publishedAt: typeof parsed.published_at === 'string' ? parsed.published_at : undefined,
              prerelease: parsed.prerelease === true,
              draft: parsed.draft === true,
            });
          } catch {
            resolve(undefined);
          }
        });
      },
    );
    req.on('timeout', () => {
      req.destroy();
      resolve(undefined);
    });
    req.on('error', () => resolve(undefined));
  });
}

export async function checkForPluginUpdate(opts: {
  currentVersion: string;
  repo?: string;
  now?: () => number;
  fetcher?: ReleaseFetcher;
}): Promise<UpdateInfo | undefined> {
  const repo = opts.repo ?? DEFAULT_UPDATE_REPO;
  const fetcher = opts.fetcher ?? fetchLatestGithubRelease;
  const now = opts.now ?? Date.now;
  let release: ReleaseFetcherResult | undefined;
  try {
    release = await fetcher(repo, opts.currentVersion);
  } catch {
    return undefined;
  }
  if (!release || release.draft || release.prerelease) return undefined;
  const current = normalizeVersion(opts.currentVersion);
  const latest = normalizeVersion(release.tagName);
  return {
    currentVersion: current,
    latestVersion: latest,
    releaseUrl: release.htmlUrl,
    ...(release.assetUrl ? { assetUrl: release.assetUrl } : {}),
    ...(release.assetName ? { assetName: release.assetName } : {}),
    publishedAt: release.publishedAt,
    updateAvailable: isNewerVersion(latest, current),
    checkedAt: now(),
  };
}

function downloadHttpsToFile(url: string, destPath: string, userAgent: string, redirectsLeft = 5): Promise<void> {
  return new Promise((resolve, reject) => {
    if (!isTrustedReleaseAssetUrl(url)) {
      reject(new Error('Untrusted release asset URL.'));
      return;
    }
    const req = https.get(
      url,
      {
        headers: {
          Accept: 'application/octet-stream',
          'User-Agent': userAgent,
        },
        timeout: 30_000,
      },
      (res) => {
        const status = res.statusCode ?? 0;
        if ((status === 301 || status === 302 || status === 303 || status === 307 || status === 308) && res.headers.location) {
          res.resume();
          if (redirectsLeft <= 0) {
            reject(new Error('Too many redirects while downloading update.'));
            return;
          }
          const nextUrl = new URL(res.headers.location, url).toString();
          downloadHttpsToFile(nextUrl, destPath, userAgent, redirectsLeft - 1).then(resolve, reject);
          return;
        }
        if (status !== 200) {
          res.resume();
          reject(new Error(`Download failed with HTTP ${status}.`));
          return;
        }
        const out = fs.createWriteStream(destPath);
        let total = 0;
        let settled = false;
        const fail = (err: Error) => {
          if (settled) return;
          settled = true;
          res.destroy();
          out.destroy();
          reject(err);
        };
        res.on('data', (chunk: Buffer) => {
          total += chunk.length;
          if (total > MAX_ASSET_BYTES) {
            fail(new Error('Release archive exceeds 25 MB safety limit.'));
          }
        });
        res.on('error', (err) => fail(err));
        out.on('error', (err) => fail(err));
        out.on('finish', () => {
          if (settled) return;
          settled = true;
          resolve();
        });
        res.pipe(out);
      },
    );
    req.on('timeout', () => {
      req.destroy();
      reject(new Error('Timed out downloading release archive.'));
    });
    req.on('error', reject);
  });
}

async function extractZipArchive(zipPath: string, destDir: string): Promise<void> {
  await fs.promises.mkdir(destDir, { recursive: true });
  if (process.platform === 'win32') {
    const psExe = path.join(
      process.env.SystemRoot || 'C:\\Windows',
      'System32',
      'WindowsPowerShell',
      'v1.0',
      'powershell.exe',
    );
    const esc = (p: string) => p.replace(/'/g, "''");
    await execFileAsync(
      psExe,
      ['-NoProfile', '-NonInteractive', '-Command', `Expand-Archive -LiteralPath '${esc(zipPath)}' -DestinationPath '${esc(destDir)}' -Force`],
      { timeout: 60_000, windowsHide: true },
    );
    return;
  }
  await execFileAsync('unzip', ['-qo', zipPath, '-d', destDir], { timeout: 60_000 });
}

function copyTreeInPlace(srcDir: string, dstDir: string): void {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (entry.name === '.git' || entry.name === 'node_modules') continue;
    const src = path.join(srcDir, entry.name);
    const dst = path.join(dstDir, entry.name);
    if (entry.isDirectory()) {
      copyTreeInPlace(src, dst);
    } else if (entry.isFile()) {
      fs.copyFileSync(src, dst);
    }
  }
}

/**
 * Downloads a verified GitHub Release zip for TailSwap, validates its manifest/binaries,
 * and updates the installed plugin directory in place without touching plugin_data.
 */
export async function downloadAndApplyPluginUpdate(opts: {
  assetUrl: string;
  targetVersion: string;
  currentVersion: string;
  installDir: string;
}): Promise<ApplyUpdateResult> {
  const fromVersion = normalizeVersion(opts.currentVersion);
  const toVersion = normalizeVersion(opts.targetVersion);
  if (!isTrustedReleaseAssetUrl(opts.assetUrl)) {
    return { ok: false, fromVersion, toVersion, error: 'Refused untrusted update URL.' };
  }
  if (fs.existsSync(path.join(opts.installDir, '.git'))) {
    return { ok: false, fromVersion, toVersion, error: 'Refused to auto-update a git working tree.' };
  }

  const tmpRoot = path.join(os.tmpdir(), `tailswap-update-${crypto.randomUUID().slice(0, 12)}`);
  const zipPath = path.join(tmpRoot, 'release.zip');
  const extractDir = path.join(tmpRoot, 'pkg');
  try {
    await fs.promises.mkdir(tmpRoot, { recursive: true });
    await downloadHttpsToFile(opts.assetUrl, zipPath, `claude-auto-switcher/${fromVersion}`);
    await extractZipArchive(zipPath, extractDir);

    // Support both flat archive root and single nested folder
    let pkgRoot = extractDir;
    if (!fs.existsSync(path.join(pkgRoot, 'plugin.json'))) {
      const entries = fs.readdirSync(extractDir, { withFileTypes: true }).filter((e) => e.isDirectory());
      if (entries.length === 1 && fs.existsSync(path.join(extractDir, entries[0].name, 'plugin.json'))) {
        pkgRoot = path.join(extractDir, entries[0].name);
      }
    }

    const manifestPath = path.join(pkgRoot, 'plugin.json');
    if (!fs.existsSync(manifestPath)) {
      return { ok: false, fromVersion, toVersion, error: 'Downloaded archive is missing plugin.json.' };
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as { name?: unknown; version?: unknown };
    if (manifest.name !== 'claude-auto-switcher') {
      return { ok: false, fromVersion, toVersion, error: 'Downloaded archive does not match TailSwap manifest.' };
    }
    if (!fs.existsSync(path.join(pkgRoot, 'out', 'sidecar.js')) || !fs.existsSync(path.join(pkgRoot, 'out', 'mcp.js'))) {
      return { ok: false, fromVersion, toVersion, error: 'Downloaded archive is missing compiled out/ files.' };
    }

    copyTreeInPlace(pkgRoot, opts.installDir);
    return {
      ok: true,
      fromVersion,
      toVersion: typeof manifest.version === 'string' && manifest.version.trim() ? normalizeVersion(manifest.version) : toVersion,
      installedDir: opts.installDir,
    };
  } catch (err) {
    return { ok: false, fromVersion, toVersion, error: (err as Error).message || 'Update failed.' };
  } finally {
    await fs.promises.rm(tmpRoot, { recursive: true, force: true }).catch(() => undefined);
  }
}
