# Amodal Preference Lab

The browser interface supports blinded rankings, ties, optional shape and
surface judgments, local resume and response export. Study images, reviewer
responses and hosting credentials stay outside this repository.

The [two-method packet](../../docs/HUMAN_PREFERENCE_STUDY.md) and the
[three-method summary](../../results/README.md#preference-study) refer to
separate studies. Never substitute a study's images, round ID or assignments
when importing votes.

The interface is in [dist](dist/). The [server](worker/handler.mjs) checks
image requests against an allowlist. The [online builder](scripts/build-online.mjs)
requires externally prepared study files. Keep provisioning credentials and
the coordinator key private. The source alone contains no live study.
