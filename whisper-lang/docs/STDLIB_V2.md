# Whisper standard library v2

Every module below has a standalone, copy-pasteable Whisper (`.wh`) example.
Examples avoid network requests and persistent writes; local constructors and
pure helpers demonstrate those APIs safely. Run a block with `whisper run file.wh`.

```whisper
import std.archive_lib as lib
print(lib.safe_member_path("out", "docs/readme.txt"))
```

```whisper
import std.agent_memory as lib
print(lib.AgentMemory(embed_dim=8).recall("example"))
```

```whisper
import std.assert_lib as lib
lib.assert_eq(3, 3)
print("assertions passed")
```

```whisper
import std.audit_log as lib
print(callable(lib.verify))
```

```whisper
import std.atlas_client as lib
print(lib.connect("http://127.0.0.1:9").base_url)
```

```whisper
import std.autograd as lib
print(lib.var(2.0).data)
```

```whisper
import std.cache_lib as lib
print(lib.get("doc-miss", "fallback"))
```

```whisper
import std.cli_lib as lib
print(lib.Parser("demo").prog)
```

```whisper
import std.collections as lib
print(len(lib.List([1, 2])))
```

```whisper
import std.color_lib as lib
print(lib.strip(lib.red("ready")))
```

```whisper
import std.compress_lib as lib
print(lib.decompress(lib.compress(b"hello").unwrap()).unwrap())
```

```whisper
import std.config_formats as lib
print(lib.ini_parse("[app]\nname=whisper").ok)
```

```whisper
import std.crypto_lib as lib
print(lib.sha256_hex(b"whisper"))
```

```whisper
import std.crypto_v2 as lib
print(lib.sha512_hex(b"whisper")[:8])
```

```whisper
import std.data_formats as lib
print(lib.csv_parse("name\nAda").ok)
```

```whisper
import std.datetime_lib as lib
print(lib.parse_iso("2024-01-01T00:00:00Z").year)
```

```whisper
import std.df_lib as lib
print(lib.from_rows([{"name": "Ada"}]).shape)
```

```whisper
import std.df_ops as ops
import std.df_lib as frames
print(ops.sort_values(frames.from_rows([{"n": 2}, {"n": 1}]), "n").to_dicts())
```

```whisper
import std.diff_lib as lib
print("-old" in lib.unified("old\n", "new\n"))
```

```whisper
import std.dotenv_lib as lib
print(lib.parse_dotenv("TOKEN=abc")["TOKEN"])
```

```whisper
import std.encoding_lib as lib
print(lib.base64_encode(b"hi").value)
```

```whisper
import std.fs as lib
print(lib.exists("."))
```

```whisper
import std.fs_v2 as lib
print(lib.glob("*.md", "..").is_ok())
```

```whisper
import std.git_lib as lib
print(callable(lib.Repository))
```

```whisper
import std.gitignore_lib as lib
print(lib.parse_pattern("*.py"))
```

```whisper
import std.graph_lib as lib
graph = lib.Digraph()
print(type(graph).__name__)
```

```whisper
import std.hash_ring as lib
print(lib.create(["node-a", "node-b"]).get_node("customer-42"))
```

```whisper
import std.html_lib as lib
print(lib.escape("<hi>"))
```

```whisper
import std.http_lib as lib
print(type(lib.HttpResponse).__name__)
```

```whisper
import std.http_server as lib
print(type(lib.App()).__name__)
```

```whisper
import std.json_lib as lib
print(lib.json_parse("{\"ok\":true}").ok)
```

```whisper
import std.jsonl_lib as lib
print(callable(lib.iter_records))
```

```whisper
import std.log_lib as lib
print(callable(lib.get_logger))
```

```whisper
import std.markdown_lib as lib
print(lib.slugify("Hello, Whisper!"))
```

```whisper
import std.math_lib as lib
print(lib.sin(0))
```

```whisper
import std.metrics_lib as lib
print(lib.counter("docs_example"))
```

```whisper
import std.mime_lib as lib
print(lib.guess_extension("note.txt").extension)
```

```whisper
import std.mock_lib as lib
print(lib.stub(3).return_value)
```

```whisper
import std.money_lib as lib
print(lib.parse("12.34", "USD").value.cents)
```

```whisper
import std.net_lib as lib
print(lib.is_port_free("127.0.0.1", 65535).is_ok())
```

```whisper
import std.os_lib as lib
print(lib.parse_flags([], []).positionals)
```

```whisper
import std.path_lib as lib
print(lib.normalize("a/../b"))
```

```whisper
import std.pipeline_lib as lib
report = lib.run_pipeline([lib.Stage("hello", lambda context: {"ready": true})])
print(report.executed)
```

```whisper
import std.plot_lib as lib
print(lib.line_chart([("sales", [1, 2])]).startswith("<svg"))
```

```whisper
import std.process_lib as lib
print(lib.which("python") != none)
```

```whisper
import std.queue_lib as lib
print(callable(lib.JobQueue))
```

```whisper
import std.rand_lib as lib
print(len(lib.token_hex(4)))
```

```whisper
import std.rate_lib as lib
print(lib.backoff_delay(1, jitter=false))
```

```whisper
import std.regex_lib as lib
print(lib.find_all("[0-9]+", "v2").value)
```

```whisper
import std.registry as lib
print("strings" in lib.StdlibRegistry().module_names)
```

```whisper
import std.registry_v2 as lib
print(len(lib.StdlibRegistryV2().list_modules()) >= 40)
```

```whisper
import std.secrets_lib as lib
print(lib.redact("token=abc", "abc"))
```

```whisper
import std.sqlite_lib as lib
print(callable(lib.Database))
```

```whisper
import std.state_lib as lib
print(callable(lib.StateStore))
```

```whisper
import std.stats_lib as lib
print(lib.mean([1, 2, 3]))
```

```whisper
import std.strings as lib
print(lib.char_count("hé"))
```

```whisper
import std.sys_lib as lib
print(lib.cpu_count() > 0)
```

```whisper
import std.table_lib as lib
print(lib.display_width("abc"))
```

```whisper
import std.template_lib as lib
print(lib.render("Hi {{ name }}", {"name": "Ada"}))
```

```whisper
import std.tensor as lib
print(lib.zeros((2,)).shape)
```

```whisper
import std.tensor_v2 as lib
print(lib.broadcast_shape((2, 1), (1, 3)))
```

```whisper
import std.text_ai as lib
print(lib.split("one two").ok)
```

```whisper
import std.text_lib as lib
print(lib.similarity("hello", "hello").value)
```

```whisper
import std.time_lib as lib
print(lib.is_leap_year(2024))
```

```whisper
import std.url_lib as lib
print(lib.url_parse("https://example.com").ok)
```

```whisper
import std.validate_lib as lib
print(lib.is_email("a@example.com"))
```

```whisper
import std.vec_hybrid as lib
print(len(lib.bm25_scores_for(["x"], [["x"]], {"x": 1}, 1)))
```

```whisper
import std.vec_lib as lib
print(lib.tokenize("hello world"))
```

```whisper
import std.vec_persist as lib
print(callable(lib.PersistentVectorIndex))
```

```whisper
import std.webhook_lib as lib
print(lib.sign({"event": "ready"}, "secret").signature != "")
```

```whisper
import std.ws_lib as lib
print(lib.encode_frame("hi").ok)
```

```whisper
import std.yaml_lib as lib
print(lib.yaml_parse("name: Whisper").ok)
```
