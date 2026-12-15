"""Codex CLI, session and native trace adapters."""

from ..base import HostAdapter, evidence_input, probe_command
from ..session import decode_native, jsonl_sources, read_session
from .trace import read_bundle


class Adapter(HostAdapter):
    name = "codex"
    command = "codex"
    offline_formats = ("trace", "rollout", "session", "cli", "responses")
    nodes = {
        "session_start": (),
        "before_action": ("read_origin", "append_context", "suggest"),
        "tool_result": (),
        "mcp": ("retrieve_original",),
        "mcp_tool_result": ("read_origin", "replace_tool_result", "retrieve_original"),
        "mcp_before_action": ("read_origin", "append_context"),
    }
    hook_boundary = "any_event"

    def probe(self, project=None, state_dir=None, *, command=None):
        report = super().probe(project, state_dir, command=command)
        executable = report["command"]
        available = bool(executable and probe_command(executable, "debug", "trace-reduce", "--help"))
        return {**report, "native_trace_reducer": available}

    def command_line(self, prompt, resume, options):
        from ...harnesses import get_driver

        settings = {**options, "command": options.get("command") or self.command}
        return get_driver(self.name).command_line(prompt, resume, settings)

    def environment(self, output, options):
        env = super().environment(output, options)
        if options.get("trace"):
            location = output / "codex-trace"
            location.mkdir(mode=0o700)
            env["CODEX_ROLLOUT_TRACE_ROOT"] = str(location)
        return env

    def run(self, output, command, project, prompt, resume, options):
        from ...evidence.archive import write

        result = super().run(output, command, project, prompt, resume, options)
        if options.get("trace"):
            bundles = sorted(path.parent for path in (output / "codex-trace").rglob("trace.jsonl")
                             if (path.parent / "manifest.json").is_file())
            result["capture_format"] = "trace" if bundles else "cli"
            result["native_trace_status"] = "observed" if bundles else "missing"
            write(output / "launch.json", result)
        return result

    def decode(self, row, origin):
        return decode_native(row, origin, self.name)

    def read(self, path, *, format=None, options=None):
        options = options or {}
        archive, source = evidence_input(path, options)
        if format not in {None, *self.offline_formats}:
            raise ValueError(f"Unsupported Codex format {format!r}")
        if format == "responses":
            from ..gateway import read_wire
            yield from read_wire(archive, source, "codex")
            return
        bundles = []
        if source.is_file() and source.name == "manifest.json":
            bundles = [source.parent]
        elif source.is_dir() and format in {None, "trace"}:
            bundles = sorted({p.parent for p in source.rglob("trace.jsonl")
                              if (p.parent / "manifest.json").is_file()
                              and "derived" not in p.relative_to(source).parts})
        if bundles:
            for bundle in bundles:
                yield from read_bundle(archive, bundle, command=options.get("reducer_command", self.command),
                                       task=options.get("task"))
        elif format == "trace":
            raise ValueError(f"No Codex trace bundle at {source}")
        else:
            patterns = ("stdout.jsonl",) if format == "cli" else ("rollout-*.jsonl", "stdout.jsonl")
            paths = jsonl_sources(archive, source, options, patterns)
            for records in paths:
                yield from read_session(archive, records, self.name)

    def summarize_cli(self, stdout):
        report = {}
        for row in self.cli_rows(stdout):
            if row.get("type") == "thread.started" and isinstance(row.get("thread_id"), str):
                report["session_id"] = row["thread_id"]
            if row.get("type") == "turn.completed":
                report.update(last_turn_status="completed", usage=row.get("usage"))
            elif row.get("type") == "turn.failed":
                report["last_turn_status"] = "failed"
            elif row.get("type") == "item.completed" and isinstance(row.get("item"), dict):
                item = row["item"]
                if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    report["final_response"] = item["text"]
        return report
