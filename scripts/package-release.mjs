#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, 'package.json'), 'utf8'));
const version = pkg.version;
const outZip = path.join(repoRoot, `claude-auto-switcher-v${version}.zip`);

const INCLUDE = [
  'plugin.json',
  'mcp_config.json',
  'package.json',
  'README.md',
  'out',
  'media',
  'rules',
  'skills',
  'sidecars',
  'scripts',
  path.join('docs', 'agy-byom-tailswap.json'),
];

function copyPath(relPath, stageRoot) {
  const src = path.join(repoRoot, relPath);
  if (!fs.existsSync(src)) return;
  const dst = path.join(stageRoot, relPath);
  const st = fs.statSync(src);
  if (st.isDirectory()) {
    fs.mkdirSync(dst, { recursive: true });
    for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
      if (entry.name === 'test' && relPath === 'out') continue;
      if (entry.name === 'node_modules' || entry.name === '.git') continue;
      copyPath(path.join(relPath, entry.name), stageRoot);
    }
  } else if (st.isFile()) {
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.copyFileSync(src, dst);
  }
}

const stageRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'tailswap-pkg-'));
try {
  for (const item of INCLUDE) copyPath(item, stageRoot);
  if (fs.existsSync(outZip)) fs.rmSync(outZip, { force: true });

  if (process.platform === 'win32') {
    const psExe = path.join(
      process.env.SystemRoot || 'C:\\Windows',
      'System32',
      'WindowsPowerShell',
      'v1.0',
      'powershell.exe',
    );
    const esc = (p) => p.replace(/'/g, "''");
    execFileSync(
      psExe,
      [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        `Compress-Archive -Path '${esc(path.join(stageRoot, '*'))}' -DestinationPath '${esc(outZip)}' -Force`,
      ],
      { stdio: 'inherit', windowsHide: true },
    );
  } else {
    execFileSync('zip', ['-rq', outZip, '.'], { cwd: stageRoot, stdio: 'inherit' });
  }
  const sizeKb = Math.round(fs.statSync(outZip).size / 1024);
  console.log(`Packaged ${outZip} (${sizeKb} KB)`);
} finally {
  fs.rmSync(stageRoot, { recursive: true, force: true });
}
