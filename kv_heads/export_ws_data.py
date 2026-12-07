"""Export the search episodes for the proposer's workspace (studies/kv_heads): per episode a readable transcript and
the token structure the scorer uses, without pixels.

    export_ws_data.py OUTDIR EP_DIR...
OUTDIR/episodes/<ep>.txt   rounds and segments, each tagged with its type, round, token range and length; images as a
                           placeholder line; text decoded with the model's tokenizer
OUTDIR/episodes/<ep>.meta.pt  input_ids, seg, round, action, segments, prefix_end (what eval_rule.prepare needs)
"""
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

MODEL = "<bath_data>/pear_work/models/Qwen3.8-27B-PEAR-LIBERO_only"
sys.path.insert(0, str(Path(__file__).parent))
from eval_rule import prefix_end_of  # noqa: E402


def runs(seg):
    out, s = [], 0
    for i in range(1, len(seg) + 1):
        if i == len(seg) or seg[i] != seg[s]:
            out.append((s, i, int(seg[s]))); s = i
    return out


def main():
    out = Path(sys.argv[1]); (out / "episodes").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    for e in sys.argv[2:]:
        e = Path(e)
        d = torch.load(e / "tokens.pt")
        ids, seg, rnd = d["input_ids"], d["seg"].long(), d["round"].long()
        names = d["segments"]
        pe = int(prefix_end_of(ids, seg, im_end))
        torch.save({"input_ids": ids, "seg": d["seg"], "round": d["round"], "action": d["action"],
                    "segments": names, "prefix_end": pe}, out / "episodes" / f"{e.name}.meta.pt")
        lines = [f"# episode {e.name}: {len(ids)} tokens, {int(rnd.max()) + 1} rounds; fixed prefix = tokens [0, {pe})",
                 "# segment ids: " + ", ".join(f"{i} {n}" for i, n in enumerate(names)), ""]
        cur = None
        for s, t, g in runs(seg.tolist()):
            r = int(rnd[s])
            if r != cur:
                lines.append(f"\n======== round {r} ========"); cur = r
            head = f"[{names[g]} | round {r} | tokens {s}-{t - 1} | {t - s} tokens]"
            if names[g] == "image":
                lines.append(head + " <image: pixels not shown>")
            else:
                lines.append(head)
                lines.append(tok.decode(ids[s:t].tolist()))
        (out / "episodes" / f"{e.name}.txt").write_text("\n".join(lines) + "\n")
        print(e.name, len(ids), "tokens, prefix_end", pe, flush=True)


if __name__ == "__main__":
    main()
