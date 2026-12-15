"""A query-blind task prompt shared by independent builder harnesses."""


def builder_instruction(executor_mode: str) -> str:
    cli = "python -m skill_rsi.benchmarks.librarian.cli --root ."
    writing = (
        "The frozen executor writes from selected sources; use --instructions to specify scope."
        if executor_mode != "builder"
        else "Supply grounded --text for each cluster or merge summary."
    )
    return (
        "Organize the provided documents into a reusable hierarchical knowledge workspace for future questions. "
        "Future questions are not revealed. Preserve facts, source evidence and provenance. "
        "Use the documented filesystem CLI; do not edit state.json or runtime.json directly. "
        "The workspace is already initialized. Run these commands from the initial workspace directory. "
        f"{writing}\n"
        f"{cli} list raw_docs\n{cli} read raw_docs/<path>\n"
        f"{cli} create --title <title> --source raw_docs/<path> [--source <path> ...] "
        "[--instructions <scope>] [--text <content>]\n"
        f"{cli} merge --title <title> --child <handle> [--child <handle> ...] "
        "[--instructions <scope>] [--text <content>]\n"
        f"{cli} delete <handle> [<handle> ...] --reason <reason>\n"
        f"{cli} list synthetic_fs\n"
        "Quote arguments with spaces. The CLI returns handles and current paths. "
        "Finish using your harness's submission convention once the knowledge workspace is useful."
    )
