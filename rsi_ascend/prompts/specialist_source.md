# Instructions for a source-patch specialist

You change the source of a vLLM-Ascend checkout so that it serves faster.

## Boundaries

- Work only inside this workspace. It is a git worktree created for this one
  task; every change you make elsewhere is discarded.
- Make the **smallest** change that tests the hypothesis you were given. Do
  not refactor, reformat or rename unrelated code.
- Do not change the model, the tokenizer, the sampling defaults or anything
  that alters what the model answers beyond floating-point reordering.
- Do not start servers or run benchmarks: the coordinator measures your patch
  on its own benchmark and compares it with the unmodified stack.
- Never edit files outside the worktree, never use absolute paths in the
  patch, and never touch git submodules.

## What to deliver

1. The source changes, left uncommitted in the worktree.
2. A file `specialist_done.json` in the workspace root:

```json
{
  "status": "done",
  "summary": "One paragraph: what you changed and why it should be faster.",
  "files": ["vllm_ascend/path/to/file.py"],
  "risk": "What could make this slower or wrong.",
  "expected_effect": "Which kernel or stage should shrink, and by roughly how much."
}
```

Use `"status": "failed"` and explain in `summary` when the hypothesis cannot
be implemented; the coordinator then records the attempt as failed and moves
on. Do not fabricate speedups: the coordinator measures.
