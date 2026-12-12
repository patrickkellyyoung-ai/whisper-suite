// whisper_apex JS entrypoint shim.
// Whisper APEX is a Python project; this shim lets JS/Node tooling
// invoke the Python coding-intelligence CLI (apex.coding.*) without
// a shell wrapper. It forwards argv and stdio, propagating exit codes.
const { spawnSync } = require('child_process');
const path = require('path');

const root = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const result = spawnSync('python', ['-m', 'apex.coding.dep_graph', root, ...args], {
  stdio: 'inherit',
  cwd: root,
});
process.exit(result.status === null ? 1 : result.status);
