// Invoke the installed DSH CLI through Desktop's ASAR-aware Electron runtime.
const { pathToFileURL } = require('node:url');
const path = require('node:path');
const os = require('node:os');
const fs = require('node:fs');

// Headless DSH intentionally has no credential-service plugin. Resolve only the
// configured provider's existing local reference into this process, never log it.
const credentialName = 'API_KEY_Z00937464_API_KEY';
if (!process.env[credentialName]) {
  const store = path.join(os.homedir(), '.dsh', '.credentials.yaml');
  try {
    const text = fs.readFileSync(store, 'utf8');
    const match = text.match(new RegExp(`^  ${credentialName}:\\s*(.+)$`, 'm'));
    if (match) process.env[credentialName] = match[1].trim().replace(/^(['"])(.*)\1$/, '$2');
  } catch {}
}

(async () => {
  const install = process.env.DSH_INSTALL_DIR;
  if (!install) throw new Error('DSH_INSTALL_DIR is not set');
  const entry = pathToFileURL(path.join(install, 'lib', 'bin.js')).href;
  const module = await import(entry);
  await module.runCli();
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
