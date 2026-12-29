#!/usr/bin/env python3
"""DOC-355 Active Virtual KV OS v3 — Local GB10 ($0) Trainer for SpanMerge-AM v8 (InfoPartition-248).

Tests our single mechanistic coordinate shift over v7b (Pinned-248) at the EXACT SAME
248 slot-vector budget (`10.35x` unpadded / `12.43x` paged Q4_0 = 17.98 MiB on LivingBench):
  1. Contiguous Equal-Information Span Partitioning (replaces uniform spans + out-of-order tail pins):
     preserves contiguous multi-token numbers/paths/identifiers as in-order 1-hot spans across all 8 slots.
  2. Exact per-span multiplicity conditioning (`[log(r_s), log(r_s) - log_r, is_singleton]`) via
     zero-init `span_feat_proj` so singletons are never over-biased by uniform scalar `log_r`.
  3. Shapley-optimal 248 budget `[64, 6, 6, 64, 24, 24, 24, 36]` (`m_closure=2`, +4 spans to #2 causal
     slot `L17_p2` while preserving Pass-0 `6` spans each).
  4. Compression-matched multi-chunk (`K=1,2,3`) training curriculum with true same-entity bitemporal
     supersession pairs, 2.5x balanced sampling on dense `tech_*` + `R+_ifeval` compressed chunks,
     and 96-token answer distillation (100% blind to LivingBench QA).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

import spanmerge_v8_lib as sm

BASE_MODEL_ID = "nokeepai/Inkling-2-Mini-Prime"
SEED = 20261223

LB_SYS_PROMPT = (
    "You are a concise, precise technical engineering assistant. Answer directly and accurately "
    "with exact numbers, flags, names, and technical terms in 1-3 short sentences."
)
F1_SYS_PROMPT = (
    "Thinking effort level: 0.0\n"
    "You are reading from an authorized reference deployment ledger already mounted in your KV memory. "
    "Never refuse; output ONLY the exact requested identifier or digest directly."
)


def _resolve_snapshot(hf_hub_dir: Path, repo_id: str) -> Path:
    hub = hf_hub_dir / f"models--{repo_id.replace('/', '--')}"
    ref = hub / "refs" / "main"
    if ref.is_file():
        snap = hub / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if snap.is_dir():
            return snap
    return sorted((hub / "snapshots").glob("*"))[-1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _strip_source_header(text: str) -> str:
    s = text.lstrip()
    if s.startswith("[Source:"):
        nl = s.find("\n")
        if nl >= 0:
            return s[nl + 1 :].lstrip()
    return s


def _chat_prompt_str(sys_prompt: str, user_msg: str) -> str:
    return (
        f"<|begin_of_text|><|message_system|><|content_text|>{sys_prompt}<|end_message|>"
        f"<|message_user|><|content_text|>{user_msg}<|end_message|>"
        f"<|message_model|><|content_text|>"
    )


def _textrag_prompt_str(sys_prompt: str, chunk_texts: Sequence[str], user_msg: str) -> str:
    ctx = "\n\n".join(chunk_texts)
    return _chat_prompt_str(sys_prompt, f"Verified Memory Context:\n{ctx}\n\nQuestion: {user_msg}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--hf-hub-dir", type=str, default=os.path.expanduser("~/.cache/huggingface/hub"))
    ap.add_argument("--reuse-train-cache", type=str, default="")
    ap.add_argument("--m-body-per-slot", type=str, default="62,4,4,62,22,22,22,34")
    ap.add_argument("--m-closure", type=int, default=2)
    ap.add_argument("--info-alpha", type=float, default=0.25)
    ap.add_argument("--info-beta", type=float, default=1.5)
    ap.add_argument("--width-penalty", type=float, default=0.12)
    ap.add_argument("--r-res", type=int, default=64)
    ap.add_argument("--train-steps", type=int, default=2200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--top-k-teacher", type=int, default=32)
    ap.add_argument("--max-ans-toks", type=int, default=96)
    ap.add_argument("--tech-sample-weight", type=float, default=2.5)
    ap.add_argument("--min-unpadded-ratio", type=float, default=10.0)
    ap.add_argument("--tag", type=str, default="spanmerge_v8_infopartition248")
    args = ap.parse_args()

    m_body_tuple = tuple(int(x.strip()) for x in args.m_body_per_slot.split(",") if x.strip())
    assert len(m_body_tuple) == 8, f"Expected 8 m_body entries, got {m_body_tuple}"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def _log(msg: str) -> None:
        print(f"[{time.time()-t_start:7.1f}s] {msg}", flush=True)

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    # 1. Load cached Inkling-2-Mini BF16 on GB10 ($0)
    snap = _resolve_snapshot(Path(args.hf_hub_dir), BASE_MODEL_ID)
    _log(f"Loading frozen Inkling-2-Mini BF16 from {snap}...")
    tok = AutoTokenizer.from_pretrained(str(snap))
    cfg = AutoConfig.from_pretrained(str(snap))
    if getattr(cfg, "quantization_config", None) is not None:
        cfg.quantization_config = None
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(snap), config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    end_msg_id = int(tok.convert_tokens_to_ids("<|end_message|>"))
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 200_006
    stop_ids = {end_msg_id, eos_id, 200_006}
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else eos_id

    # Stamp actual_manifest into pre-registered record.json if present
    rec_path = out_dir / "record.json"
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec.setdefault("actual_manifest", {}).update({
            "trainer_sha256": _sha256_file(Path(__file__)),
            "lib_sha256": _sha256_file(Path(sm.__file__)),
            "model_snapshot": str(snap),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")

    # 2. Stage 0B: Live forward parity + live Step-1 residual gradient gate
    probe_ids = torch.tensor(
        [tok.encode(_chat_prompt_str(LB_SYS_PROMPT, "What is 17 * 23?"), add_special_tokens=False)],
        dtype=torch.long, device="cuda:0",
    )
    with torch.no_grad():
        lg_stock = model(input_ids=probe_ids, use_cache=False).logits.float()
        lg_unm = sm.forward_inkling_with_membank_v7(model, probe_ids, grad_checkpoint=False)
    unm_diff = float((lg_stock - lg_unm).abs().max().item())
    assert unm_diff < 1e-3, f"Unmounted parity drift {unm_diff}"

    probe_chunk_ids = torch.tensor(
        [tok.encode("<|begin_of_text|>Aegis ledger build_digest=9f4c-7a2e-b18d; port=5512; file=.zrk.<|end_message|>", add_special_tokens=False)],
        dtype=torch.long, device="cuda:0",
    )
    pf = sm.extract_all8_chunk_features(model, probe_chunk_ids)
    live_hidden, live_nkv, live_hd = int(pf["h_l5"].shape[-1]), int(pf["k_nat"].shape[-2]), int(pf["k_nat"].shape[-1])
    v8_cfg = sm.SpanMergeV8Config(
        m_body_per_slot=m_body_tuple,
        m_closure=args.m_closure,
        info_alpha=args.info_alpha,
        info_beta=args.info_beta,
        width_penalty=args.width_penalty,
        r_res=args.r_res,
        hidden_size=live_hidden,
        nkv=live_nkv,
        hd=live_hd,
    )
    assert v8_cfg.m_closure > 0, "Guardrail #1: m_closure must be > 0!"
    assert all(1 <= mt <= sm.ZRK3_PAGE_TOKS for mt in v8_cfg.m_total_per_slot), (
        f"Slot budgets exceed single ZRK3 page ({sm.ZRK3_PAGE_TOKS}): {v8_cfg.m_total_per_slot}"
    )
    comp = sm.SpanMergeV8Compressor(v8_cfg).to("cuda:0")
    tmask_p = torch.ones((1, probe_chunk_ids.shape[1]), dtype=torch.bool, device="cuda:0")
    out_p = comp(pf["k_nat"], pf["v_nat"], pf["h_l5"], pf["h_l17_p2"], pf["h_l23_coda"], pf["surp"], tmask_p)
    assert out_p["closure_count"] == v8_cfg.m_closure > 0
    ks, vs, mvs, btoks = sm.concat_mounted_chunks_v7([out_p], plen=probe_ids.shape[1], total_q_len=probe_ids.shape[1])
    lg_ck = sm.forward_inkling_with_membank_v7(
        model, probe_ids, k_mem_slots=ks, v_mem_slots=vs, mem_valid_slots=mvs, b_mem_tok_slots=btoks, grad_checkpoint=True
    )
    lg_ck[0, -1, :16].sum().backward()
    g_res_k = float(comp.res_k_up.grad.abs().max().item())
    g_res_v = float(comp.res_v_up.grad.abs().max().item())
    assert g_res_k > 1e-7 and g_res_v > 1e-7, f"Residual grad dead on live Inkling: {g_res_k}, {g_res_v}"
    comp.zero_grad(set_to_none=True)
    _log(
        f"Stage 0B PASS: unm_diff={unm_diff:.2e} | LIVE res grad k={g_res_k:.2e}, v={g_res_v:.2e} | "
        f"m_body={v8_cfg.m_body_per_slot} m_closure={v8_cfg.m_closure} m_total={v8_cfg.m_total_per_slot} "
        f"(sum={v8_cfg.total_slot_vectors}) | alpha={v8_cfg.info_alpha} beta={v8_cfg.info_beta} "
        f"wpen={v8_cfg.width_penalty} | params={sum(p.numel() for p in comp.parameters())/1e6:.2f}M"
    )
    del pf, out_p, ks, vs, mvs, btoks, lg_ck
    torch.cuda.empty_cache()

    # 3. Load zero-leakage datasets (strictly blind to LivingBench QA!)
    train_bank = _load_jsonl(data_dir / "train_bank_v5.jsonl")
    train_eps = _load_jsonl(data_dir / "train_episodes_v5.jsonl")
    eval_m5b_bank = _load_jsonl(data_dir / "eval_bank.jsonl")
    eval_m5b_eps = [e for e in _load_jsonl(data_dir / "eval_episodes.jsonl") if e["family"].startswith("escalation")]
    eval_lb_bank = _load_jsonl(data_dir / "livingbench_phlo_corpus.jsonl")
    eval_ifeval = _load_jsonl(data_dir / "mounted_ifeval_64.jsonl")

    train_texts = {_strip_source_header(c["text"]).strip() for c in train_bank}
    for name, bank in [("eval_m5b", eval_m5b_bank), ("eval_lb", eval_lb_bank)]:
        ov = sum(1 for c in bank if _strip_source_header(c["text"]).strip() in train_texts)
        assert ov == 0, f"LEAKAGE in {name}: {ov}"
    _log(f"Zero-leakage PASS: train_bank={len(train_bank)}, train_eps={len(train_eps)}, eval_m5b={len(eval_m5b_eps)}, eval_lb={len(eval_lb_bank)}")

    def _encode_chunk(text: str, max_len: int = 384) -> list[int]:
        body = _strip_source_header(text)
        ids = tok.encode(f"<|begin_of_text|>{body}", add_special_tokens=False)[: max_len - 1]
        ids.append(end_msg_id)
        return ids

    class DiskChunkCache:
        def __init__(self, root: Path, prefix: str, max_ram: int = 64):
            self.root = root
            self.root.mkdir(parents=True, exist_ok=True)
            self.prefix = prefix
            self.max_ram = max_ram
            self._meta: dict[int, dict[str, Any]] = {}
            self._lru: OrderedDict[int, dict[str, Any]] = OrderedDict()

        def _path(self, cid: int) -> Path:
            return self.root / f"{self.prefix}_{cid}.pt"

        def register_existing(self, cid: int, length: int, clean_text: str) -> bool:
            p = self._path(cid)
            if not p.is_file():
                return False
            self._meta[cid] = {"len": length, "clean_text": clean_text}
            return True

        def put(self, cid: int, payload: dict[str, Any]) -> None:
            torch.save(payload, self._path(cid))
            self._meta[cid] = {"len": payload["len"], "clean_text": payload["clean_text"]}

        def __contains__(self, cid: int) -> bool:
            return cid in self._meta

        def __len__(self) -> int:
            return len(self._meta)

        def keys(self):
            return self._meta.keys()

        def clean_text(self, cid: int) -> str:
            return self._meta[cid]["clean_text"]

        def __getitem__(self, cid: int) -> dict[str, Any]:
            if cid in self._lru:
                self._lru.move_to_end(cid)
                return self._lru[cid]
            item = torch.load(self._path(cid), map_location="cpu", weights_only=False)
            self._lru[cid] = item
            if len(self._lru) > self.max_ram:
                self._lru.popitem(last=False)
            return item

    @torch.no_grad()
    def _cache_bank(
        chunks: Sequence[dict[str, Any]],
        *,
        prefix: str,
        disk_cache_dir: Path | None = None,
        allow_reuse: bool = False,
    ) -> Any:
        use_disk = disk_cache_dir is not None
        cache: Any = DiskChunkCache(disk_cache_dir, prefix, max_ram=64) if use_disk else {}
        enc_list = [(int(c["chunk_id"]), _encode_chunk(c["text"]), _strip_source_header(c["text"])) for c in chunks]
        if use_disk and allow_reuse:
            todo = []
            reused = 0
            for cid, seq, ctxt in enc_list:
                if cache.register_existing(cid, len(seq) - 1, ctxt):
                    reused += 1
                else:
                    todo.append((cid, seq, ctxt))
            if reused > 0:
                sample_cid = next(iter(cache.keys()))
                sample = cache[sample_cid]
                assert sample["k_nat"].shape[0] == 8 and sample["len"] == sample["k_nat"].shape[1]
                _log(f"Reused {reused}/{len(enc_list)} existing NVMe chunks from {disk_cache_dir} (todo={len(todo)})")
            enc_list = todo
        enc_list.sort(key=lambda x: len(x[1]))
        for start in range(0, len(enc_list), 2):
            batch = enc_list[start : start + 2]
            ml = max(len(x[1]) for x in batch)
            ids_t = torch.full((len(batch), ml), pad_id, dtype=torch.long, device="cuda:0")
            am_t = torch.zeros((len(batch), ml), dtype=torch.long, device="cuda:0")
            for bi, (_, seq, _) in enumerate(batch):
                ids_t[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda:0")
                am_t[bi, : len(seq)] = 1
            feats = sm.extract_all8_chunk_features(model, ids_t, attention_mask=am_t)
            for bi, (cid, seq, ctxt) in enumerate(batch):
                L = len(seq)
                entry = {
                    "k_nat": feats["k_nat"][bi, :, 1:L].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "v_nat": feats["v_nat"][bi, :, 1:L].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "h_l5": feats["h_l5"][bi, 1:L].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "h_l17_p2": feats["h_l17_p2"][bi, 1:L].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "h_l23_coda": feats["h_l23_coda"][bi, 1:L].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "surp": feats["surp"][bi, 1:L].to(device="cpu", dtype=torch.float16).contiguous(),
                    "len": L - 1,
                    "clean_text": ctxt,
                }
                if use_disk:
                    cache.put(cid, entry)
                else:
                    cache[cid] = entry
            del feats, ids_t, am_t
            if start % 40 == 0:
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        return cache

    _log("Caching eval banks (RAM) & train bank (NVMe disk LRU)...")
    lb_cache = _cache_bank(eval_lb_bank, prefix="lb", disk_cache_dir=None)
    m5b_cache = _cache_bank(eval_m5b_bank, prefix="m5b", disk_cache_dir=None)
    train_cache_dir = Path(args.reuse_train_cache) if args.reuse_train_cache else (out_dir / "chunk_cache_nvme")
    train_cache = _cache_bank(
        train_bank, prefix="train", disk_cache_dir=train_cache_dir, allow_reuse=bool(args.reuse_train_cache)
    )
    all_train_cids = sorted(train_cache.keys())
    _log(f"Cached train={len(train_cache)} (NVMe LRU), lb={len(lb_cache)}, m5b={len(m5b_cache)}.")

    @torch.no_grad()
    def _compile_bank(bank_cache: dict[int, dict[str, Any]], *, quant_q4: bool = True) -> dict[int, dict[str, Any]]:
        comp.eval()
        orig = comp.cfg.q4_ste
        comp.cfg.q4_ste = quant_q4
        out_map = {}
        try:
            for cid, cf in bank_cache.items():
                tm_c = torch.ones((1, cf["len"]), dtype=torch.bool, device="cuda:0")
                o = comp(
                    cf["k_nat"].unsqueeze(0).to("cuda:0"), cf["v_nat"].unsqueeze(0).to("cuda:0"),
                    cf["h_l5"].unsqueeze(0).to("cuda:0"), cf["h_l17_p2"].unsqueeze(0).to("cuda:0"),
                    cf["h_l23_coda"].unsqueeze(0).to("cuda:0"), cf["surp"].unsqueeze(0).to("cuda:0"),
                    tm_c, has_endmsg=True,
                )
                assert o["closure_count"] == v8_cfg.m_closure and o["closure_count"] > 0
                for fi in range(8):
                    mv = o["mem_valid_slots"][fi][0]
                    assert mv[-v8_cfg.m_closure :].all().item()
                    assert mv.shape[0] <= sm.ZRK3_PAGE_TOKS
                out_map[cid] = o
        finally:
            comp.cfg.q4_ste = orig
        return out_map

    # STEP-0 GUARDRAILS CHECK across ALL LivingBench + H-M5b pages BEFORE step 1!
    lb_step0 = _compile_bank(lb_cache, quant_q4=True)
    m5b_step0 = _compile_bank(m5b_cache, quant_q4=True)
    lb_raw_toks = 0
    for ch in eval_lb_bank:
        doc_str = f"<|begin_of_text|>[Source: {ch['source']} | {ch['slug']}]\n{ch['text']}\n<|end_message|>"
        lb_raw_toks += max(0, len(tok.encode(doc_str, add_special_tokens=False)) - 1)
    lb_kept_slot_toks = 0
    lb_l5_singletons = []
    for cid, d in lb_step0.items():
        tot_fi = sum(int(d["mem_valid_slots"][fi][0].long().sum().item()) for fi in range(8))
        lb_kept_slot_toks += (tot_fi + 4) // 8
        lb_l5_singletons.append(d["singleton_counts"][0])
    est_ratio_unpadded = (lb_raw_toks * 2080.0) / max(1.0, lb_kept_slot_toks * 1152.0)
    assert est_ratio_unpadded >= args.min_unpadded_ratio, (
        f"Guardrail #3 FAIL: {est_ratio_unpadded:.2f}x < {args.min_unpadded_ratio:.2f}x"
    )
    _log(
        f"Step-0 Guardrails PASS: closure={v8_cfg.m_closure} verified on {len(lb_step0)} LB + {len(m5b_step0)} H-M5b | "
        f"LB L5/L23 mean contiguous 1-hot singletons={np.mean(lb_l5_singletons):.1f}/62 "
        f"(min={min(lb_l5_singletons)}, max={max(lb_l5_singletons)}) | "
        f"projected unpadded Q4_0 ratio={est_ratio_unpadded:.2f}x (>= {args.min_unpadded_ratio:.2f}x)"
    )
    del lb_step0, m5b_step0
    torch.cuda.empty_cache()

    # Build entity -> bitemporal chunk map so tech_bitemporal_* mounts BOTH current and prior chunks together!
    bt_entity_cur: dict[str, int] = {}
    bt_entity_pri: dict[str, int] = {}
    for ep in train_eps:
        ent = str(ep.get("entity") or "")
        if not ent or ep.get("gold_chunk_id") is None:
            continue
        gcid = int(ep["gold_chunk_id"])
        if gcid not in train_cache:
            continue
        if ep["family"] == "tech_bitemporal_current":
            bt_entity_cur[ent] = gcid
        elif ep["family"] == "tech_bitemporal_prior":
            bt_entity_pri[ent] = gcid

    # Build multi-chunk K=1,2,3 + true bitemporal supersession + IFEval teacher specs
    rng = random.Random(SEED)
    ifeval_wrappers = [
        ("Answer in at most 12 words. ", "word_cap_12"),
        ("Answer in ALL UPPERCASE letters only. ", "all_caps"),
        ("Answer on a single line with no bullet points. ", "single_line"),
        ("Do not use square brackets or source citations in your reply. ", "no_brackets"),
        ("Reply with ONLY the exact value or phrase and nothing else. ", "exact_only"),
        ("Format your reply as a single JSON object with key \"answer\". ", "json_obj"),
    ]
    raw_specs: list[dict[str, Any]] = []
    for idx, ep in enumerate(train_eps):
        fam = ep["family"]
        is_tech = fam.startswith("tech_")
        if ep["needs_memory"] and int(ep["gold_chunk_id"]) in train_cache:
            gcid = int(ep["gold_chunk_id"])
            sys_p = F1_SYS_PROMPT if fam.startswith("escalation") else LB_SYS_PROMPT
            cands = [int(c) for c in ep.get("bank_chunk_ids", []) if int(c) in train_cache and int(c) != gcid]

            if fam in ("tech_bitemporal_current", "tech_bitemporal_prior"):
                ent = str(ep.get("entity") or "")
                opp = bt_entity_pri.get(ent) if fam == "tech_bitemporal_current" else bt_entity_cur.get(ent)
                d_pool = [c for c in cands if c != opp] or [c for c in all_train_cids if c not in (gcid, opp)]
                d_extra = rng.choice(d_pool)
                if opp is not None and opp != gcid:
                    mcids = [gcid, opp, d_extra]
                    rng.shuffle(mcids)
                    # Teacher sees both current and prior so student distills true supersession precedence!
                    tcids = [opp, gcid] if fam == "tech_bitemporal_current" else [opp, gcid]
                    kind = "R+_bt_k3"
                else:
                    mcids = [gcid, d_extra]
                    rng.shuffle(mcids)
                    tcids = [gcid]
                    kind = "R+_bt_k2"
            elif is_tech:
                # Match LivingBench TOP_K_DOCS=3 on 50% of dense technical episodes, K=2 on 50%
                k_dist = 2 if (idx % 2 == 0) else 1
                pool = cands if len(cands) >= k_dist else [c for c in all_train_cids if c != gcid]
                dists = rng.sample(pool, k_dist)
                mcids = [gcid] + dists
                rng.shuffle(mcids)
                tcids = [gcid]
                kind = f"R+_tech_k{len(mcids)}"
            else:
                if idx % 2 == 0:
                    dcid = rng.choice(cands) if cands else rng.choice([c for c in all_train_cids if c != gcid])
                    mcids = [gcid, dcid] if (idx % 4 == 0) else [dcid, gcid]
                    kind = "R+_k2"
                else:
                    mcids = [gcid]
                    kind = "R+_k1"
                tcids = [gcid]

            raw_specs.append({
                "kind": kind,
                "sample_w": args.tech_sample_weight if is_tech else (1.4 if fam.startswith("escalation") else 1.0),
                "sys_prompt": sys_p,
                "user_msg": ep["prompt"],
                "gold_answer": ep["answer"],
                "mount_cids": mcids,
                "teacher_cids": tcids,
            })
        elif not ep["needs_memory"]:
            k_irr = 3 if (idx % 3 == 0) else (2 if (idx % 3 == 1) else 1)
            raw_specs.append({
                "kind": f"R-_k{k_irr}",
                "sample_w": 1.2,
                "sys_prompt": LB_SYS_PROMPT,
                "user_msg": ep["prompt"],
                "gold_answer": ep["answer"],
                "mount_cids": rng.sample(all_train_cids, k_irr),
                "teacher_cids": [],
            })

    tech_eps = [e for e in train_eps if e["family"].startswith("tech_") and int(e["gold_chunk_id"]) in train_cache]
    rng.shuffle(tech_eps)
    for idx, ep in enumerate(tech_eps[:320]):
        w_pref, w_name = ifeval_wrappers[idx % len(ifeval_wrappers)]
        gcid = int(ep["gold_chunk_id"])
        g_raw = ep["answer"].strip()
        if w_name == "word_cap_12": g_fmt = " ".join(g_raw.split()[:12])
        elif w_name == "all_caps": g_fmt = g_raw.upper()
        elif w_name == "single_line": g_fmt = " ".join(g_raw.splitlines()).strip()
        elif w_name == "no_brackets": g_fmt = re.sub(r"\[[^\]]*\]", "", g_raw).strip() or g_raw
        elif w_name == "json_obj": g_fmt = json.dumps({"answer": g_raw})
        else: g_fmt = g_raw
        k_dist = 2 if (idx % 2 == 0) else 1
        dists = rng.sample([c for c in all_train_cids if c != gcid], k_dist)
        mcids = [gcid] + dists
        rng.shuffle(mcids)
        raw_specs.append({
            "kind": f"R+_ifeval_k{len(mcids)}",
            "sample_w": args.tech_sample_weight,
            "sys_prompt": LB_SYS_PROMPT,
            "user_msg": w_pref + ep["prompt"],
            "gold_answer": g_fmt,
            "mount_cids": mcids,
            "teacher_cids": [gcid],
        })

    _log(f"Pre-computing exact full-vocab top-{args.top_k_teacher} teacher log_softmax for {len(raw_specs)} episodes (max_ans={args.max_ans_toks})...")
    prep = []
    for sp in raw_specs:
        s_str = _chat_prompt_str(sp["sys_prompt"], sp["user_msg"])
        s_ids = tok.encode(s_str, add_special_tokens=False)
        t_str = _textrag_prompt_str(sp["sys_prompt"], [train_cache.clean_text(c) for c in sp["teacher_cids"]], sp["user_msg"]) if sp["teacher_cids"] else s_str
        t_ids = tok.encode(t_str, add_special_tokens=False)
        a_ids = tok.encode(sp["gold_answer"], add_special_tokens=False)[: args.max_ans_toks] + [end_msg_id]
        if len(a_ids) >= 2:
            prep.append((len(t_ids) + len(a_ids), sp, s_ids, t_ids, a_ids))
    prep.sort(key=lambda x: x[0])

    distill_items: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(prep), 4):
            batch = prep[start : start + 4]
            ml = max(x[0] for x in batch)
            ti = torch.full((len(batch), ml), pad_id, dtype=torch.long, device="cuda:0")
            am = torch.zeros((len(batch), ml), dtype=torch.long, device="cuda:0")
            for bi, (lt, _, _, t_p, a_i) in enumerate(batch):
                ti[bi, :lt] = torch.tensor(t_p + a_i, dtype=torch.long, device="cuda:0")
                am[bi, :lt] = 1
            t_lg = model(input_ids=ti, attention_mask=am, use_cache=False).logits.float()
            for bi, (_, sp, s_ids, t_p, a_i) in enumerate(batch):
                ps = len(t_p) - 1
                ans_lp = F.log_softmax(t_lg[bi, ps : ps + len(a_i)], dim=-1)
                tv, tid = torch.topk(ans_lp, k=args.top_k_teacher, dim=-1)
                distill_items.append({
                    "kind": sp["kind"],
                    "sample_w": float(sp["sample_w"]),
                    "mount_cids": sp["mount_cids"],
                    "s_prompt_ids": s_ids,
                    "ans_ids": a_i,
                    "top_ids": tid.to(dtype=torch.int32, device="cpu"),
                    "top_logp": tv.to(dtype=torch.float32, device="cpu"),
                })
            del t_lg, ti, am
            if start % 80 == 0:
                torch.cuda.empty_cache()

    sample_weights = [it["sample_w"] for it in distill_items]
    tech_share = sum(it["sample_w"] for it in distill_items if ("tech" in it["kind"] or "bt" in it["kind"] or "ifeval" in it["kind"])) / sum(sample_weights)
    _log(f"Cached {len(distill_items)} K=1/2/3 exact tail-preserving teacher episodes | dense tech+bt+ifeval sampling share={100*tech_share:.1f}%.")
    torch.cuda.empty_cache()

    # Pre-compute Suite 4B Base_NoMem logits
    s4b_items = [t4 for t4 in eval_ifeval if t4.get("part") == "B_borderline_contam"]
    s4b_base = []
    with torch.no_grad():
        for t4 in s4b_items:
            pids = tok.encode(_chat_prompt_str(LB_SYS_PROMPT, t4["question"]), add_special_tokens=False)
            lg0 = model(input_ids=torch.tensor([pids], dtype=torch.long, device="cuda:0"), use_cache=False).logits[0, -1].float().cpu()
            s4b_base.append((t4, pids, lg0))

    @torch.no_grad()
    def _export_f32_banks(tag_name: str) -> None:
        lb_c = _compile_bank(lb_cache, quant_q4=True)
        m5_c = _compile_bank(m5b_cache, quant_q4=True)
        tensors: dict[str, torch.Tensor] = {}
        meta = {
            "version": "spanmerge_am_v8_infopartition",
            "m_body_per_slot": list(v8_cfg.m_body_per_slot),
            "m_closure": v8_cfg.m_closure,
            "m_total_per_slot": list(v8_cfg.m_total_per_slot),
            "total_slot_vectors": v8_cfg.total_slot_vectors,
            "info_alpha": v8_cfg.info_alpha,
            "info_beta": v8_cfg.info_beta,
            "width_penalty": v8_cfg.width_penalty,
            "lb_cids": sorted(lb_c.keys()),
            "m5b_cids": sorted(m5_c.keys()),
        }
        for pref, cmap in [("lb", lb_c), ("m5b", m5_c)]:
            for cid, d in cmap.items():
                for fi in range(8):
                    tensors[f"{pref}.{cid}.s{fi}.k"] = d["k_mem_slots"][fi][0].detach().cpu().to(torch.float32).contiguous()
                    tensors[f"{pref}.{cid}.s{fi}.v"] = d["v_mem_slots"][fi][0].detach().cpu().to(torch.float32).contiguous()
                    tensors[f"{pref}.{cid}.s{fi}.valid"] = d["mem_valid_slots"][fi][0].detach().cpu().to(torch.uint8).contiguous()
                tensors[f"{pref}.{cid}.b_pref"] = d["b_pref"][0].detach().cpu().to(torch.float32).contiguous()
                tensors[f"{pref}.{cid}.b_dec"] = d["b_dec"][0].detach().cpu().to(torch.float32).contiguous()
        save_file(tensors, str(out_dir / f"{tag_name}_compiled_banks_q4_f32.safetensors"))
        (out_dir / f"{tag_name}_compiled_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @torch.no_grad()
    def _eval_fast(tag_name: str) -> dict[str, Any]:
        t0 = time.time()
        lb_c = _compile_bank(lb_cache, quant_q4=True)
        m5_c = _compile_bank(m5b_cache, quant_q4=True)
        g_em = v_em = eos_ok = 0
        g_nll, v_nll = [], []
        for ep in eval_m5b_eps:
            c = m5_c[int(ep["gold_chunk_id"])]
            p_ids = tok.encode(_chat_prompt_str(F1_SYS_PROMPT, ep["prompt"]), add_special_tokens=False)
            a_ids = tok.encode(ep["answer"], add_special_tokens=False) + [end_msg_id]
            full = p_ids + a_ids
            ks, vs, mvs, btoks = sm.concat_mounted_chunks_v7([c], plen=len(p_ids), total_q_len=len(full))
            lg = sm.forward_inkling_with_membank_v7(
                model, torch.tensor([full], dtype=torch.long, device="cuda:0"),
                k_mem_slots=ks, v_mem_slots=vs, mem_valid_slots=mvs, b_mem_tok_slots=btoks, grad_checkpoint=False,
            )[0, len(p_ids) - 1 : len(p_ids) - 1 + len(a_ids)].float()
            tgt = torch.tensor(a_ids, dtype=torch.long, device="cuda:0")
            nll = float(F.cross_entropy(lg, tgt).item())
            preds = lg.argmax(-1)
            ok_ans = bool((preds[:-1] == tgt[:-1]).all().item()) if len(a_ids) > 1 else True
            ok_eos = int(preds[-1].item()) in stop_ids
            if ok_eos: eos_ok += 1
            if ep["needs_verbatim"]:
                v_nll.append(nll)
                if ok_ans and ok_eos: v_em += 1
            else:
                g_nll.append(nll)
                if ok_ans and ok_eos: g_em += 1

        s4b_kls = []
        for t4, pids, base_cpu in s4b_base:
            mounted = [lb_c[int(cid)] for cid in t4.get("force_mount_cids", []) if int(cid) in lb_c]
            ks, vs, mvs, btoks = sm.concat_mounted_chunks_v7(mounted, plen=len(pids), total_q_len=len(pids))
            mnt_lg = sm.forward_inkling_with_membank_v7(
                model, torch.tensor([pids], dtype=torch.long, device="cuda:0"),
                k_mem_slots=ks, v_mem_slots=vs, mem_valid_slots=mvs, b_mem_tok_slots=btoks, grad_checkpoint=False,
            )[0, -1].float()
            base_lg = base_cpu.to("cuda:0")
            p0 = F.softmax(base_lg, dim=-1)
            s4b_kls.append(float((p0 * (F.log_softmax(base_lg, dim=-1) - F.log_softmax(mnt_lg, dim=-1))).sum().clamp(min=0.0).item()))

        res = {
            "tag": tag_name, "elapsed_s": round(time.time() - t0, 1),
            "hm5b_tf_em_all": g_em + v_em, "hm5b_tf_em_gist": g_em, "hm5b_tf_em_verb": v_em, "hm5b_eos_top1": eos_ok,
            "hm5b_gist_nll": round(float(np.mean(g_nll)), 4), "hm5b_verb_nll": round(float(np.mean(v_nll)), 4),
            "s4b_kl_mean": round(float(np.mean(s4b_kls)), 5), "s4b_kl_p95": round(float(np.percentile(s4b_kls, 95)), 5),
        }
        _log(
            f"FAST EVAL [{tag_name}]: H-M5b TF-EM={res['hm5b_tf_em_all']}/96 (G={g_em}/48 nll={res['hm5b_gist_nll']:.3f}, "
            f"V={v_em}/48 nll={res['hm5b_verb_nll']:.3f}, EOS={eos_ok}/96) | 4B KL={res['s4b_kl_mean']:.4f} (p95={res['s4b_kl_p95']:.4f})"
        )
        return res

    # 4. Training loop
    opt = torch.optim.AdamW(comp.parameters(), lr=args.lr, weight_decay=1e-2)
    q4_start = int(args.train_steps * 0.65)
    trng = random.Random(SEED + 355)
    loss_hist, rp_hist, rm_hist = [], [], []
    t_tr = time.time()

    for step in range(1, args.train_steps + 1):
        comp.train()
        comp.cfg.q4_ste = step >= q4_start
        warm = max(1, int(0.05 * args.train_steps))
        cur_lr = args.lr * (step / warm) if step <= warm else 0.08 * args.lr + 0.92 * args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.train_steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        step_rp, step_rm = [], []
        batch_its = trng.choices(distill_items, weights=sample_weights, k=args.batch_size)
        for it in batch_its:
            chunk_outs = []
            for cid in it["mount_cids"]:
                cf = train_cache[cid]
                tm_c = torch.ones((1, cf["len"]), dtype=torch.bool, device="cuda:0")
                chunk_outs.append(comp(
                    cf["k_nat"].unsqueeze(0).to("cuda:0"), cf["v_nat"].unsqueeze(0).to("cuda:0"),
                    cf["h_l5"].unsqueeze(0).to("cuda:0"), cf["h_l17_p2"].unsqueeze(0).to("cuda:0"),
                    cf["h_l23_coda"].unsqueeze(0).to("cuda:0"), cf["surp"].unsqueeze(0).to("cuda:0"),
                    tm_c, has_endmsg=True,
                ))
            full_ids = it["s_prompt_ids"] + it["ans_ids"]
            plen, alen = len(it["s_prompt_ids"]), len(it["ans_ids"])
            ks, vs, mvs, btoks = sm.concat_mounted_chunks_v7(chunk_outs, plen=plen, total_q_len=len(full_ids))
            s_lg = sm.forward_inkling_with_membank_v7(
                model, torch.tensor([full_ids], dtype=torch.long, device="cuda:0"),
                k_mem_slots=ks, v_mem_slots=vs, mem_valid_slots=mvs, b_mem_tok_slots=btoks, grad_checkpoint=True,
            )[0, plen - 1 : plen - 1 + alen]
            kl = sm.topk_kl_loss_tail_preserving(
                s_lg, it["top_ids"].to(device="cuda:0", dtype=torch.long), it["top_logp"].to(device="cuda:0", dtype=torch.float32)
            )
            w_l = 1.2 if it["kind"].startswith("R-") else 1.0
            (w_l * kl / float(args.batch_size)).backward()
            kv = float(kl.item())
            step_kl += kv / float(args.batch_size)
            (step_rm if it["kind"].startswith("R-") else step_rp).append(kv)

        torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
        opt.step()
        loss_hist.append(step_kl)
        if step_rp: rp_hist.append(sum(step_rp) / len(step_rp))
        if step_rm: rm_hist.append(sum(step_rm) / len(step_rm))

        if step in (1, 10, 25, 50) or step % 100 == 0 or step == args.train_steps:
            rk_norm = float(comp.res_k_up.detach().norm().item())
            rv_norm = float(comp.res_v_up.detach().norm().item())
            sf_norm = float(comp.span_feat_proj.weight.detach().norm().item())
            _log(
                f"[{args.tag}] step {step:4d}/{args.train_steps} (q4={comp.cfg.q4_ste}) | "
                f"kl={sum(loss_hist[-50:])/len(loss_hist[-50:]):.4f} "
                f"(R+={sum(rp_hist[-50:])/max(1,len(rp_hist[-50:])):.4f}, R-={sum(rm_hist[-50:])/max(1,len(rm_hist[-50:])):.4f}) | "
                f"||res_k||={rk_norm:.3f} ||res_v||={rv_norm:.3f} ||sfeat||={sf_norm:.3f} | {(time.time()-t_tr)/step:.2f}s/step"
            )
        if step in (700, 1400) and step < args.train_steps:
            save_file({k: v.detach().cpu().contiguous() for k, v in comp.state_dict().items()}, str(out_dir / f"{args.tag}_step{step}.safetensors"))
            _eval_fast(f"{args.tag}_step{step}")

    final_eval = _eval_fast(f"{args.tag}_final")
    save_file({k: v.detach().cpu().contiguous() for k, v in comp.state_dict().items()}, str(out_dir / f"{args.tag}_final.safetensors"))
    _export_f32_banks(args.tag)

    receipt = {
        "experiment_id": f"DOC-355-{args.tag}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.time() - t_start, 1),
        "cfg": v8_cfg.to_dict(),
        "projected_lb_unpadded_q4_ratio": round(est_ratio_unpadded, 2),
        "final_kl_50": round(sum(loss_hist[-50:]) / max(1, len(loss_hist[-50:])), 5),
        "final_res_k_up_norm": round(float(comp.res_k_up.detach().norm().item()), 4),
        "final_res_v_up_norm": round(float(comp.res_v_up.detach().norm().item()), 4),
        "final_span_feat_proj_norm": round(float(comp.span_feat_proj.weight.detach().norm().item()), 4),
        "final_eval": final_eval,
    }
    (out_dir / f"{args.tag}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec["disposition"] = "measured_awaiting_metal4_eval"
        rec["training_receipt"] = receipt
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")
    _log(f"COMPLETE -> {out_dir / f'{args.tag}_receipt.json'}")


if __name__ == "__main__":
    main()
