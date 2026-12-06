// Bounded ASAR-aware source lookup for the current DSH installation.
const fs = require('node:fs');
const file = process.argv[2];
if (!file || fs.statSync(file).size > 2 * 1024 * 1024) throw new Error('file missing or too large');
const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
const pattern = new RegExp(process.argv[3] || 'nested|runExclusive|transaction', 'i');
let count = 0;
for (let index = 0; index < lines.length; index += 1) {
  if (pattern.test(lines[index])) {
    console.log(`${index + 1}: ${lines[index].slice(0, 240)}`);
    count += 1;
    if (count >= 60) break;
  }
}
