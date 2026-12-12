/*
 * APEX-131: authorized project file explorer.
 *
 * Security boundary first: every requested path is normalized and
 * checked against the project root before anything is listed or
 * rendered. Traversal above the root ('..' underflow, backslash
 * variants, absolute paths outside the root, drive letters, NUL
 * bytes), dotfile hiding, and sensitive basenames (.env, *.pem,
 * id_rsa, ...) are denied with an explicit reason - never silently
 * clamped into a different file than the one asked for.
 *
 * The tree/search/render logic is pure and DOM-free (testable under
 * Node); the FileExplorer widget only paints into a container when
 * one is supplied.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  root.ApexExplorer = api;
})(typeof self !== 'undefined' ? self : globalThis, function () {
  'use strict';

  const SENSITIVE_BASENAMES = new Set([
    '.env', '.env.local', '.env.production', 'id_rsa', 'id_ed25519',
    'credentials', 'credentials.json', '.npmrc', '.netrc',
  ]);
  const SENSITIVE_SUFFIXES = ['.pem', '.key', '.p12', '.keystore'];
  const DEFAULT_HIDDEN = new Set(['.git', '.svn', '.hg']);

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function toPosix(p) {
    return String(p).replace(/\\/g, '/');
  }

  /**
   * Normalize a requested path against `root` (posix-style absolute
   * logical path such as '/project'). Returns {ok, path, reason}.
   * A '..' that would climb above the root is an escape attempt and
   * is rejected outright - no silent clamping to a different file.
   */
  function resolveWithinRoot(requested, rootPath, options) {
    const opts = options || {};
    const showHidden = !!opts.showHidden;
    if (requested === null || requested === undefined) {
      return { ok: true, path: normalizeRoot(rootPath), reason: null };
    }
    const raw = String(requested);
    if (raw.indexOf('\0') >= 0) {
      return { ok: false, path: null, reason: 'nul-byte' };
    }
    if (/^[A-Za-z]:/.test(raw)) {
      return { ok: false, path: null, reason: 'drive-letter-path' };
    }
    const rootNorm = normalizeRoot(rootPath);
    let rel = toPosix(raw).trim();
    if (rel === rootNorm) {
      rel = '';
    } else if (rel.startsWith(rootNorm + '/')) {
      rel = rel.slice(rootNorm.length);
    } else if (rel.startsWith('/') && rootNorm !== '/') {
      // Absolute path outside (or not under) the root prefix.
      const underRoot = rel === rootNorm || rel.startsWith(rootNorm + '/');
      if (!underRoot) return { ok: false, path: null, reason: 'outside-root' };
    }
    const segments = [];
    for (const seg of rel.split('/')) {
      if (seg === '' || seg === '.') continue;
      if (seg === '..') {
        if (segments.length === 0) {
          return { ok: false, path: null, reason: 'escapes-root' };
        }
        segments.pop();
        continue;
      }
      segments.push(seg);
    }
    const joined = segments.join('/');
    const target = joined ? rootNorm + '/' + joined : rootNorm;
    // Sensitive basenames are the more specific denial: report them
    // even when the file is also hidden (.env, keys/prod.pem, ...).
    if (isSensitivePath(target)) {
      return { ok: false, path: null, reason: 'sensitive-file' };
    }
    for (const seg of segments) {
      if (!showHidden && seg.startsWith('.') && seg !== '.' && seg.length > 1) {
        return { ok: false, path: null, reason: 'hidden-path' };
      }
      if (DEFAULT_HIDDEN.has(seg) && !showHidden) {
        return { ok: false, path: null, reason: 'hidden-path' };
      }
    }
    return { ok: true, path: target, reason: null };
  }

  function normalizeRoot(rootPath) {
    let r = toPosix(rootPath || '/').trim();
    if (!r.startsWith('/')) r = '/' + r;
    while (r.length > 1 && r.endsWith('/')) r = r.slice(0, -1);
    return r;
  }

  function isSensitivePath(p) {
    const base = toPosix(p).split('/').pop().toLowerCase();
    if (SENSITIVE_BASENAMES.has(base)) return true;
    return SENSITIVE_SUFFIXES.some((suf) => base.endsWith(suf));
  }

  function isAuthorized(requested, rootPath, options) {
    return resolveWithinRoot(requested, rootPath, options).ok;
  }

  function formatSize(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KiB';
    return (n / (1024 * 1024)).toFixed(1) + ' MiB';
  }

  // ---------------------------------------------------------------------
  // Tree building / rendering (pure, DOM-free)
  // ---------------------------------------------------------------------
  function buildTree(entries) {
    const rootNode = { name: '', path: '', type: 'directory', children: [] };
    const byPath = new Map([['', rootNode]]);
    function ensureDir(relPath) {
      if (byPath.has(relPath)) return byPath.get(relPath);
      const parentRel = relPath.includes('/') ? relPath.slice(0, relPath.lastIndexOf('/')) : '';
      const parent = ensureDir(parentRel);
      const node = { name: relPath.split('/').pop(), path: relPath, type: 'directory', children: [] };
      parent.children.push(node);
      byPath.set(relPath, node);
      return node;
    }
    for (const entry of entries) {
      const rel = toPosix(entry.path).replace(/^\/+/, '');
      const parts = rel.split('/').filter(Boolean);
      if (!parts.length) continue;
      const parentPath = parts.slice(0, -1).join('/');
      const parent = parentPath ? ensureDir(parentPath) : rootNode;
      const node = {
        name: parts[parts.length - 1],
        path: rel,
        type: entry.type === 'directory' ? 'directory' : 'file',
        size: entry.size === undefined ? null : entry.size,
        children: [],
      };
      parent.children.push(node);
      if (node.type === 'directory') byPath.set(rel, node);
    }
    const sortNode = (node) => {
      node.children.sort((a, b) =>
        (a.type === b.type ? a.name.localeCompare(b.name) : a.type === 'directory' ? -1 : 1));
      node.children.forEach(sortNode);
    };
    sortNode(rootNode);
    return rootNode;
  }

  function renderTreeHtml(node, options) {
    const opts = options || {};
    const expanded = new Set(opts.expandedPaths || []);
    function render(n, depth) {
      const indent = '  '.repeat(depth);
      if (n.type === 'directory') {
        const label = n.name || String(opts.title || 'project');
        let html = indent + '<div class="explorer-dir" data-path="' + escapeHtml(n.path) + '">';
        html += '<span class="explorer-dir-name">' + escapeHtml(label) + '/</span>';
        if (depth === 0 || expanded.has(n.path)) {
          html += '<div class="explorer-children">' + n.children.map((c) => render(c, depth + 1)).join('') + '</div>';
        }
        return html + '</div>';
      }
      const size = n.size === null || n.size === undefined ? '' :
        ' <span class="explorer-size">' + formatSize(n.size) + '</span>';
      return indent + '<div class="explorer-file" data-path="' + escapeHtml(n.path) + '">' +
        '<span class="explorer-file-name">' + escapeHtml(n.name) + '</span>' + size + '</div>';
    }
    return render(node, 0);
  }

  function searchEntries(entries, query) {
    const q = String(query || '').trim().toLowerCase();
    if (!q) return entries.slice();
    return entries.filter((e) => toPosix(e.path).toLowerCase().includes(q));
  }

  // ---------------------------------------------------------------------
  // Explorer facade over a provided file index (no direct fs access)
  // ---------------------------------------------------------------------
  function AuthorizedExplorer(options) {
    const opts = options || {};
    this.root = normalizeRoot(opts.root || '/project');
    this.showHidden = !!opts.showHidden;
    this.entries = (opts.entries || []).map((e) => ({
      path: toPosix(e.path).replace(/^\/+/, ''),
      type: e.type === 'directory' ? 'directory' : 'file',
      size: e.size === undefined ? null : e.size,
    }));
  }

  AuthorizedExplorer.prototype.resolve = function (requested) {
    return resolveWithinRoot(requested, this.root, { showHidden: this.showHidden });
  };

  AuthorizedExplorer.prototype.list = function (requestedDir) {
    const resolved = this.resolve(requestedDir === undefined ? this.root : requestedDir);
    if (!resolved.ok) return { ok: false, reason: resolved.reason, entries: [] };
    const relDir = resolved.path === this.root ? '' :
      resolved.path.slice(this.root.length + 1);
    const children = [];
    const seenDirs = new Set();
    for (const entry of this.entries) {
      const parent = entry.path.includes('/') ? entry.path.slice(0, entry.path.lastIndexOf('/')) : '';
      if (parent === relDir && this._visible(entry.path)) {
        children.push(entry);
      } else if (relDir === '' || entry.path.startsWith(relDir + '/')) {
        // Synthesize the immediate subdirectory entry, once.
        const rest = relDir ? entry.path.slice(relDir.length + 1) : entry.path;
        const first = rest.split('/')[0];
        if (rest.includes('/') && first && !seenDirs.has(first)) {
          const dirPath = relDir ? relDir + '/' + first : first;
          if (this._visible(dirPath)) {
            seenDirs.add(first);
            children.push({ path: dirPath, type: 'directory', size: null });
          }
        }
      }
    }
    children.sort((a, b) =>
      (a.type === b.type ? a.path.localeCompare(b.path) : a.type === 'directory' ? -1 : 1));
    return { ok: true, path: resolved.path, entries: children };
  };

  AuthorizedExplorer.prototype._visible = function (relPath) {
    const resolved = this.resolve(relPath);
    return resolved.ok;
  };

  function FileExplorer(container, options) {
    this.explorer = new AuthorizedExplorer(options || {});
    this.container = container || null;
  }
  FileExplorer.prototype.render = function (requestedDir) {
    const listing = this.explorer.list(requestedDir);
    if (!this.container || typeof this.container !== 'object') return listing;
    if (!listing.ok) {
      this.container.innerHTML = '<div class="explorer-error">Access denied: ' +
        escapeHtml(listing.reason) + '</div>';
      return listing;
    }
    const tree = buildTree(this.explorer.entries);
    this.container.innerHTML = '<div class="explorer">' + renderTreeHtml(tree) + '</div>';
    return listing;
  };

  return {
    SENSITIVE_BASENAMES,
    normalizeRoot,
    resolveWithinRoot,
    isAuthorized,
    isSensitivePath,
    formatSize,
    buildTree,
    renderTreeHtml,
    searchEntries,
    escapeHtml,
    AuthorizedExplorer,
    FileExplorer,
  };
});
