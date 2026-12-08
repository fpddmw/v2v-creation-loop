"""Recreate-AAA creation and recording workflows.

    python -m recreate create --idea IDEA             create a game through visual imagination and real play

    python -m recreate doctor                         what this machine can do
    python -m recreate init NAME                      recreate.toml at the root: every question, unanswered ("?")
    python -m recreate check [NAME]                   the current settings, what is unanswered, what the machine lacks
    python -m recreate confirm NAME                   the user's yes to the file; analyze and build need it
    python -m recreate prepare NAME                   fetch the footage, cut the part, sample the reference frames
    python -m recreate analyze NAME                   set the analysis up and write work/NAME/ANALYZE.md
    python -m recreate handoff NAME                   the contract's completion check; ready for the build when it passes
    python -m recreate build NAME                     set the build up and write work/NAME/BUILD.md
    python -m recreate tool NAME [TOOL [JSON]]        the pipeline's tools (footage, progress, replays, Tripo) as commands
    python -m recreate status NAME                    what the contract still owes, or how far the build's record has come
    python -m recreate review NAME                    strict completion: the build replayed and judged by your subagents
    python -m recreate deliver NAME                   the checks, then work/NAME/delivery/
    python -m recreate serve                          the pipeline's pages: watch the work, and send work from them
    python -m recreate wait                           take what the pages send (inbox, done: recreate/inbox.py)

In the recording workflow, the commands prepare tools and jobs for an agent. The agent that runs them does the Video Agent's part (ANALYZE.md) and the builder's
(BUILD.md) itself, with the pipeline's instructions and tools; a review's reviewers are its subagents. A button on the pages writes a request that the
same agent takes with `wait`.

Each recreation's own notes live in work/NAME/project.json; the pipeline's task is under dataset/task/ and its runs
under runs/, where the benchmark keeps them.
"""
