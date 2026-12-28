# One-file rebase aid for #74547

Keep the original author's commit. This is only the delta for the conflict hunks, with no child changes. The author can regenerate a candidate in a temporary directory, review it and use it to resolve the one file in a disposable rebase of aaf07665358c onto 31f9bd03b1e8. No patch should be applied directly to a newer main. The checks below stop if the Git blobs differ. Set KIT to this directory's absolute path.

Run from the root of a clone containing all three original commits.

```bash
(
set -eu
g=vllm/model_executor/layers/fused_moe/router/gate_linear.py
work=$(mktemp -d)
git show "31f9bd03b1e86ecfeaf42666074b59aa8f779931:$g" > "$work/main"
git show "86057816a993ee69884bd171e6dc5def9497b5ac:$g" > "$work/base"
git show "aaf07665358cb00cbcb36dc2d14a5a6552174afd:$g" > "$work/parent"
mkdir -p "$work/$(dirname "$g")"
git merge-file --ours -p "$work/main" "$work/base" "$work/parent" > "$work/$g"
cd "$work"
test "$(git hash-object "$g")" = cd9141d864703a096d82b780acf3387a80ad2872
git apply --check "$KIT/gate-resolution.diff"
git apply "$KIT/gate-resolution.diff"
test "$(git hash-object "$g")" = 0ad67a8da46ac62697d3492764ca0a6241d40e41
echo "$work/$g"
)
```

The intermediate merge keeps main for conflicted hunks only. Other hunks come from the standard three-way merge. The delta restores the narrow BF16 constants, eligibility, comment and constructor path. The fifth conflict already has the desired deferred FP32 path from main. Do not select ours for the whole file. See the upstream Apache-2.0 license. AI assistance was used for this resolution.
