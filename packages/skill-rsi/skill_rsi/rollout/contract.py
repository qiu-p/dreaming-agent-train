"""Validate capture eligibility and export OpenEnv's per-call TrainingTrace."""

import math
import re


def finite(value):
    return type(value) in {float, int} and math.isfinite(value)


def token_ids(value):
    return isinstance(value, list) and bool(value) and all(type(x) is int and x >= 0 for x in value)


def training_trace(document, entries, *, model, sampling):
    if (document.get("capture_level") != "tokens" or document.get("rollout_type") != "train"
            or document.get("trainable") is not True):
        raise ValueError("Capture is not trainable; exact engine tokens and logprobs are required")
    # Bad logprobs are a turn-level failure: OpenEnv retains those tokens as
    # context and masks them out. Never tolerate missing prompt IDs, ingest
    # failures or other structural errors under this exception.
    maskable = {"no_logprobs", "logprob_misalign", "invalid_logprob", "positive_logprob"}
    for finding in document.get("validation", []):
        if "FATAL" in str(finding):
            match = re.search(r"\[FATAL\]\s+(\w+):", str(finding))
            if not match or match[1] not in maskable:
                raise ValueError("Capture has fatal structural validation findings")
    selected = {node for seq in document["sequences"] if seq["role"] == "agent"
                for node in seq["node_ids"]}
    observed = {turn["node_id"]: turn for turn in document["turns"]}
    if not selected <= observed.keys():
        raise ValueError("Selected agent calls are missing from the graph")
    masks, captured_tokens = {}, {}
    for sequence in document["sequences"]:
        if sequence["role"] != "agent":
            continue
        for node in sequence["node_ids"]:
            info = observed[node]
            start, length = info["n_prompt"], info["n_sampled"]
            mask = sequence["loss_mask"][start:start + length]
            if len(mask) != length or (node in masks and masks[node] != mask):
                raise ValueError("Graph completion masks are incomplete or inconsistent")
            masks[node] = mask
            captured_tokens[node] = (sequence["input_ids"][:start], sequence["input_ids"][start:start + length])
    usable = set()
    for node in selected:
        info = observed[node]
        logps = info.get("sampled_logprobs")
        valid = (isinstance(logps, list) and len(logps) == info["n_sampled"]
                 and info["n_sampled"] > 0 and all(finite(x) and x <= 0 for x in logps))
        if valid:
            usable.add(node)
        elif any(masks[node]):
            raise ValueError("Invalid probabilities must have a zero completion loss mask")
    turns, seen = [], set()
    for entry in entries:
        meta = entry["metadata"]
        node = meta["node_id"]
        if node in seen or node not in selected or node not in observed:
            raise ValueError("Duplicate or unexpected training call")
        seen.add(node)
        prompt, completion = entry["prompt_token_ids"], entry["completion_token_ids"]
        logps, mask = entry["per_token_logps"], entry["loss_mask"]
        if not token_ids(prompt) or not token_ids(completion):
            raise ValueError("Training requires nonempty engine token IDs")
        if (len(logps) != len(completion)
                or any(not finite(x) or x > 0 for x in logps)):
            raise ValueError("Sampled tokens and finite nonpositive logprobs must align")
        if (len(mask) != len(prompt) + len(completion)
                or any(type(x) is not int or x not in {0, 1} for x in mask)
                or any(mask[:len(prompt)])):
            raise ValueError("Invalid loss mask; prompt positions must remain context")
        if mask[len(prompt):] != masks[node]:
            raise ValueError("Trace mask differs from the authoritative graph mask")
        if meta.get("model") != model:
            raise ValueError("A captured call used a different model")
        actual = meta.get("sampling_params", {})
        if any(actual.get(key) != value for key, value in sampling.items()):
            raise ValueError("A captured call used a different sampling policy")
        info = observed[node]
        if info["n_prompt"] != len(prompt) or info["n_sampled"] != len(completion):
            raise ValueError("Trace and rollout graph token lengths disagree")
        if (prompt, completion) != captured_tokens[node] or logps != info["sampled_logprobs"]:
            raise ValueError("Trace tokens/probabilities differ from the captured graph")
        turns.append({"node_id": node, "prompt_token_ids": prompt,
                      "completion_token_ids": completion, "per_token_logps": logps,
                      "loss_mask": mask, "request": entry.get("request", {}),
                      "response": entry.get("response", {}), "metadata": meta})
    if not selected or seen != usable or not any(any(row["loss_mask"]) for row in turns):
        raise ValueError("Selected agent calls are missing or have no trainable tokens")
    training_sequences(document)
    return {"schema_version": 1, "turns": turns}


def training_sequences(document):
    """Preserve OpenEnv's validated root-to-leaf rows and their context-only spans."""
    sequences = []
    for row in document["sequences"]:
        if row["role"] != "agent" or row.get("trainable") is not True:
            continue
        ids, mask, logps = row["input_ids"], row["loss_mask"], row["logprobs"]
        prefix = row["prompt_len"]
        if (not token_ids(ids) or len(ids) != len(mask) or len(ids) != len(logps)
                or type(prefix) is not int or not 0 < prefix < len(ids)
                or any(type(x) is not int or x not in {0, 1} for x in mask)
                or any(mask[:prefix]) or not any(mask)
                or any(not finite(lp) or lp > 0 or (m == 0 and lp != 0)
                       for m, lp in zip(mask, logps))):
            raise ValueError("Invalid root-to-leaf training sequence")
        sequences.append(row)
    if not sequences:
        raise ValueError("No trainable root-to-leaf sequence remains")
    return sequences


def check_audit(document, audit):
    """Optional independent all-call lengths from a harness, in request order.

    Include retries and auxiliary calls; omit count_tokens and proxy-generated
    budget stops. This measures coverage, not semantic credit assignment.
    """
    captured = [{"prompt_tokens": turn["n_prompt"], "completion_tokens": turn["n_sampled"]}
                for turn in document["turns"]]
    if not isinstance(audit, list) or audit != captured:
        raise ValueError("Independent harness call audit differs from capture")
    return {"status": "matched", "calls": len(audit)}
