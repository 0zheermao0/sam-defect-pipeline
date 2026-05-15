"""
RAG knowledge base management CLI.

Commands:
  stats                  — show patch counts per category/label
  list [--cat CAT] [--label LABEL] [--unreviewed]
                         — list patches with metadata
  add <image> --cat CAT --label LABEL [--code CODE] [--conf HIGH|MED] [--notes TEXT]
                         — manually add a patch
  review <patch_id> --label LABEL [--code CODE] [--notes TEXT]
                         — update label/code for a patch (human review of pending)
  delete <patch_id>      — remove a patch from knowledge base
  promote-pending [--cat CAT] [--auto]
                         — list pending patches; --auto promotes HIGH-confidence to defective
  rebuild [--cat CAT]    — rebuild FAISS index
  test-retrieve <image> --cat CAT [--k K]
                         — run retrieval on an image and show results

Usage examples:
  python3 rag_manager.py stats
  python3 rag_manager.py list --cat insulator --label pending
  python3 rag_manager.py add /path/to/crop.jpg --cat insulator --label defective --code 裂缝 --conf HIGH
  python3 rag_manager.py review abc123 --label normal --notes "false positive, just weathering"
  python3 rag_manager.py delete abc123
  python3 rag_manager.py promote-pending --cat power_line --auto
  python3 rag_manager.py test-retrieve /path/to/crop.jpg --cat power_line --k 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

DEFAULT_KB = "defect_kb"


def cmd_stats(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    stats = kb.stats()
    print(f"\nKnowledge base: {args.kb}")
    print(f"{'Category':<16} {'normal':>8} {'defective':>10} {'pending':>9} {'total':>7}")
    print("-" * 54)
    for cat, counts in stats.items():
        n = counts.get("normal", 0)
        d = counts.get("defective", 0)
        p = counts.get("pending", 0)
        print(f"{cat:<16} {n:>8} {d:>10} {p:>9} {n+d+p:>7}")
    total_n = sum(v.get("normal", 0) for v in stats.values())
    total_d = sum(v.get("defective", 0) for v in stats.values())
    total_p = sum(v.get("pending", 0) for v in stats.values())
    print("-" * 54)
    print(f"{'TOTAL':<16} {total_n:>8} {total_d:>10} {total_p:>9} {total_n+total_d+total_p:>7}")


def cmd_list(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    reviewed = False if args.unreviewed else None
    patches = kb.list_patches(
        category=args.cat,
        label=args.label,
        reviewed=reviewed,
    )
    if not patches:
        print("No patches found.")
        return
    print(f"\n{'ID':<18} {'Cat':<14} {'Label':<10} {'Code':<8} {'Conf':<6} {'Rev':<5} Source / Notes")
    print("-" * 90)
    for p in patches:
        src = Path(p.get("source_image", "")).name or "-"
        notes = p.get("notes", "") or ""
        rev = "Y" if p.get("reviewed") else "N"
        code = p.get("defect_code", "") or "-"
        conf = p.get("confidence", "") or "-"
        label = p.get("label", "")
        print(f"{p['patch_id']:<18} {p['category']:<14} {label:<10} {code:<8} {conf:<6} {rev:<5} {src}  {notes[:40]}")
    print(f"\n{len(patches)} patch(es) listed.")


def cmd_add(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    img = Image.open(args.image).convert("RGB")
    pid = kb.add_patch(
        img=img,
        category=args.cat,
        label=args.label,
        defect_code=args.code or "",
        confidence=args.conf or "",
        source_image=str(args.image),
        notes=args.notes or "",
        reviewed=True,
    )
    print(f"Added patch {pid} → {args.cat}/{args.label}"
          + (f" [{args.code}]" if args.code else ""))


def cmd_review(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    updates: dict = {"reviewed": True}
    if args.label:
        updates["label"] = args.label
    if args.code:
        updates["defect_code"] = args.code
    if args.notes:
        updates["notes"] = args.notes
    ok = kb.update_patch(args.patch_id, **updates)
    if ok:
        print(f"Updated patch {args.patch_id}: {updates}")
    else:
        print(f"Patch {args.patch_id} not found.", file=sys.stderr)
        sys.exit(1)


def cmd_delete(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    ok = kb.remove_patch(args.patch_id)
    if ok:
        print(f"Deleted patch {args.patch_id}.")
    else:
        print(f"Patch {args.patch_id} not found.", file=sys.stderr)
        sys.exit(1)


def cmd_promote_pending(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    pending = kb.list_patches(category=args.cat, label="pending")
    if not pending:
        print("No pending patches.")
        return
    promoted = 0
    for p in pending:
        conf = p.get("confidence", "")
        code = p.get("defect_code", "")
        if args.auto:
            if conf == "HIGH" and code:
                kb.update_patch(p["patch_id"], label="defective", reviewed=False)
                print(f"  AUTO-promoted {p['patch_id']} → defective [{code}/HIGH]")
                promoted += 1
            else:
                print(f"  SKIP {p['patch_id']} ({p['category']}, code={code or '-'}, conf={conf or '-'}) — needs manual review")
        else:
            code_str = f" [{code}/{conf}]" if code else ""
            src = Path(p.get("source_image", "")).name or "-"
            print(f"  {p['patch_id']} {p['category']}{code_str}  src={src}  notes={p.get('notes','') or '-'}")
    if args.auto:
        print(f"\n{promoted}/{len(pending)} patch(es) auto-promoted.")
    else:
        print(f"\n{len(pending)} pending patch(es). Use --auto to promote HIGH-confidence, or 'review' to edit individually.")


def cmd_rebuild(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    cat = args.cat or None
    kb.rebuild_index(cat)
    print(f"Index rebuilt for: {cat or 'all categories'}")


def cmd_test_retrieve(args: argparse.Namespace) -> None:
    from defect_rag import DefectKnowledgeBase
    kb = DefectKnowledgeBase(args.kb)
    img = Image.open(args.image).convert("RGB")
    results = kb.retrieve(img, args.cat, k=args.k)
    if not results:
        print(f"No results (knowledge base empty for {args.cat}?)")
        return
    print(f"\nTop-{len(results)} matches for {Path(args.image).name} in [{args.cat}]:")
    print(f"{'Rank':<5} {'ID':<18} {'Label':<10} {'Code':<8} {'Similarity':<12} Source")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        src = Path(r.get("source_image", "")).name or Path(r.get("img_path", "")).name or "-"
        print(f"{i:<5} {r['patch_id']:<18} {r['label']:<10} {r.get('defect_code','') or '-':<8} {r['similarity']:<12.4f} {src}")


def main() -> None:
    p = argparse.ArgumentParser(description="Defect RAG knowledge base manager")
    p.add_argument("--kb", default=DEFAULT_KB, help="Knowledge base root directory")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="Show patch counts")

    ls = sub.add_parser("list", help="List patches")
    ls.add_argument("--cat", help="Filter by category")
    ls.add_argument("--label", help="Filter by label")
    ls.add_argument("--unreviewed", action="store_true")

    add = sub.add_parser("add", help="Add a patch manually")
    add.add_argument("image")
    add.add_argument("--cat", required=True, choices=["insulator","power_line","utility_pole","support_pole"])
    add.add_argument("--label", required=True, choices=["normal","defective","pending"])
    add.add_argument("--code", help="Defect code, e.g. 断股")
    add.add_argument("--conf", choices=["HIGH","MED"], help="Confidence")
    add.add_argument("--notes", help="Free-text notes")

    rev = sub.add_parser("review", help="Update a patch label/code (human review)")
    rev.add_argument("patch_id")
    rev.add_argument("--label", choices=["normal","defective","pending"])
    rev.add_argument("--code", help="Defect code")
    rev.add_argument("--notes", help="Notes")

    dl = sub.add_parser("delete", help="Delete a patch")
    dl.add_argument("patch_id")

    pp = sub.add_parser("promote-pending", help="Review pending patches")
    pp.add_argument("--cat", help="Filter by category")
    pp.add_argument("--auto", action="store_true", help="Auto-promote HIGH-confidence patches")

    rb = sub.add_parser("rebuild", help="Rebuild FAISS index")
    rb.add_argument("--cat", help="Category to rebuild (default: all)")

    tr = sub.add_parser("test-retrieve", help="Test retrieval on an image")
    tr.add_argument("image")
    tr.add_argument("--cat", required=True)
    tr.add_argument("--k", type=int, default=4)

    args = p.parse_args()
    {
        "stats": cmd_stats,
        "list": cmd_list,
        "add": cmd_add,
        "review": cmd_review,
        "delete": cmd_delete,
        "promote-pending": cmd_promote_pending,
        "rebuild": cmd_rebuild,
        "test-retrieve": cmd_test_retrieve,
    }[args.command](args)


if __name__ == "__main__":
    main()
