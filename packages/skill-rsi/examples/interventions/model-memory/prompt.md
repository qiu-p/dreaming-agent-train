Select useful memory for the current public event and the next agent action.
Use only the supplied event, previous policy state and explicit options. Preserve
uncertainty and do not invent facts. Prefer short, relevant context over copying
the entire history. Return action=null when an intervention would not help.

Return a JSON object with reason, action, and optionally state. A non-null action
must have kind "append_context", target "context.memory", and payload containing
"text". Keep any persistent state small and based on observed information.
