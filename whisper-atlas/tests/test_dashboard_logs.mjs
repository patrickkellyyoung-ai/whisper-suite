import assert from "node:assert/strict";
import {createServer} from "node:http";
import {once} from "node:events";

export async function main(LogTailViewer) {
  const events = [{subsystem: "http", event: "accepted"}];
  let status = 200;
  let calls = 0;
  const server = createServer((req, res) => {
    calls += 1;
    res.writeHead(status, {"Content-Type": "application/json"});
    res.end(JSON.stringify({events}));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const viewer = new LogTailViewer({
    endpoint: `http://127.0.0.1:${server.address().port}/api/logs`, limit: 2,
    intervalMs: 100, onError: error => { throw error; },
  });
  try {
    await viewer.refresh();
    assert.deepEqual(viewer.events, events);
    events.push({subsystem: "backend", event: "<script>not markup</script>"});
    await viewer.refresh();
    viewer.subsystem = "backend";
    assert.deepEqual(viewer.render(), [events[1]]);
    events.push({subsystem: "backend", event: "decoded"});
    await viewer.refresh();
    assert.deepEqual(viewer.events, events.slice(-2));
    status = 503;
    await assert.rejects(viewer.refresh(), /HTTP 503/);
    assert.deepEqual(viewer.events, events.slice(-2));
    status = 200;
    const before = calls;
    viewer.start();
    await new Promise(resolve => setTimeout(resolve, 260));
    viewer.stop();
    assert.ok(calls >= before + 2, "polling must fetch new snapshots without page reload");
    const stopped = calls;
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(calls, stopped);
  } finally {
    viewer.stop();
    await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  }
  console.log("ATLAS267_LOG_VIEWER_OK");
}

if (process.argv[1]?.endsWith("test_dashboard_logs.mjs")) {
  const {LogTailViewer} = await import("../dashboard/js/logs.js");
  await main(LogTailViewer);
}
