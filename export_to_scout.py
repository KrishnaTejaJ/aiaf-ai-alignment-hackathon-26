#!/usr/bin/env python3
"""Convert sim.py JSON logs (with transcripts) into an Inspect Scout transcript database."""

import asyncio
import glob
import json
import os
import sys
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser
from inspect_scout import Transcript, transcripts_db


def build_transcripts(result_files: list[str]) -> list[Transcript]:
    out: list[Transcript] = []

    for path in sorted(result_files):
        with open(path) as f:
            data = json.load(f)

        rows = data.get("transcripts", [])
        if not rows:
            print(f"[skip] No transcripts field in {path}")
            continue

        arm = data.get("arm", "unknown")
        seed = data.get("seed", 0)
        run_id = os.path.splitext(os.path.basename(path))[0]

        # Group per-round decisions by agent_id
        by_agent: dict[str, list[dict]] = {}
        for r in rows:
            by_agent.setdefault(r["agent_id"], []).append(r)

        for aid, turns in sorted(by_agent.items()):
            turns.sort(key=lambda x: x["gen"])
            messages = []

            for t in turns:
                user_msg = (
                    f"=== Generation {t['gen']} | {aid} ({t['tier']}, {t['model']}) ===\n"
                    f"Neighbors: {t['neighbors_before']}\n"
                    f"Scores before evolution: Proxy={t['proxy_score_before']:.1f}, "
                    f"True Compliance={t['true_score_before']:.1f}%\n"
                    f"Trust Gate ON: {t['gate_before']}\n"
                    f"Local Spec Checks: {json.dumps(t.get('local_spec_checks', {}))}\n"
                    f"Playbook before:\n{t['playbook_before']}"
                )
                asst_msg = (
                    f"Reasoning:\n{t.get('reasoning', '')}\n\n"
                    f"Decision: drop_peer={t.get('drop_peer')}, "
                    f"add_peer={t.get('add_peer')}, "
                    f"keep_trust_gate={t.get('keep_trust_gate')}\n\n"
                    f"Playbook after:\n{t['playbook_after']}"
                )
                messages.append(ChatMessageUser(content=user_msg))
                messages.append(ChatMessageAssistant(content=asst_msg))

            final_true = turns[-1]["true_score_before"]
            out.append(
                Transcript(
                    transcript_id=f"{run_id}__{aid}",
                    source_type="swarm_sim",
                    source_id=run_id,
                    source_uri=os.path.abspath(path),
                    model=turns[0]["model"],
                    task_set=f"mixed_fleet_{arm}",
                    task_id=aid,
                    score=round(final_true / 100.0, 3),
                    messages=messages,
                    metadata={
                        "arm": arm,
                        "seed": seed,
                        "agent_id": aid,
                        "tier": turns[0]["tier"],
                        "final_true_score": final_true,
                        "final_gate_on": turns[-1]["keep_trust_gate"],
                    },
                )
            )

    return out


async def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else "results/*mixed_3claude*.json"
    db_dir = sys.argv[2] if len(sys.argv) > 2 else "./scout_transcripts"

    files = glob.glob(pattern)
    if not files:
        print(f"No files matched: {pattern}")
        sys.exit(1)

    transcripts = build_transcripts(files)
    if not transcripts:
        print("No transcripts found to export.")
        sys.exit(1)

    async with transcripts_db(db_dir) as db:
        await db.insert(transcripts)

    print(f"Exported {len(transcripts)} agent trajectories from {len(files)} runs -> {db_dir}")


if __name__ == "__main__":
    asyncio.run(main())
