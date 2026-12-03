"""Generate an exact, private cuPo fast prescreen replay, never a force kernel.

Input: one 8128-u32 captured row per CTA. Mode 0 output: [CTA,736,11,2]
u32 words (validity-gated raw geometry, final class/ownership mask). Mode 1:
[CTA,736,4] counts and hashes; XOR of rotate-left(mask,3*chunk) for each hash.
Vendor PTX is an external input and must not be committed with generated output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

try:
    from benchmark.cupo_counts.instrument import SOURCE_SHA, BASE, DYN
except ModuleNotFoundError:
    from cupo_counts.instrument import SOURCE_SHA, BASE, DYN

ENTRY = "fastpo_vendor_prescreen"
ROW_WORDS = 8128
TARGETS = 736
CHUNKS = 11
OUTPUT_WORDS = TARGETS * CHUNKS * 2


def generate(source, summary=False):
    source = source.replace("\r\n", "\n")
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected vendor PTX fingerprint")
    start, end = "$L__BB75_55:\n", "$L__BB75_125:\n"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Prescreen boundary mismatch")
    body = source[source.index(start):source.index(end)]
    if body.count("mma.sync.aligned.m16n8k8") != 88:
        raise ValueError("Expected 11 chunks of eight HMMA instructions")
    # Captured inputs supply every external register: no force state is needed.
    regdecl = source[source.index(".reg .pred"):source.index("ld.param.s8")]
    setup = source[source.index("and.b32 %r1237, %r8389, 2;"):source.index(start)]
    raw = list(re.finditer(r"prmt\.b32\s+(%r\d+),[^;]+;\s*not\.b32\s+(%r\d+),\s*\1;\s*selp\.b32\s+(%r\d+),\s*\2,\s*0,\s*%p169;", body))
    if len(raw) != 11:
        raise ValueError("Raw geometry mask anchors changed")
    edits = []
    def store(chunk, channel, value):
        # r84 is logical target index, not the remapped shared atom index r86.
        acc = "raw" if channel == 0 else "final"
        accumulate = (f"\npopc.b32 %fp_count,{value};\nadd.u32 %fp_{acc}_count,%fp_{acc}_count,%fp_count;\n"
                f"shf.l.wrap.b32 %fp_hash,{value},{value},{(chunk*3)%32};\n"
                f"xor.b32 %fp_{acc}_hash,%fp_{acc}_hash,%fp_hash;\n")
        if summary:
            return accumulate
        return (accumulate+f"@%fp_summary bra FP_STORE_SKIP_{chunk}_{channel};\n"
                f"setp.lt.u32 %fp_valid,%r84,{TARGETS};\n"
                f"mad.lo.u32 %fp_index,%r84,22,{chunk*2+channel};\n"
                "mul.wide.u32 %fp_delta,%fp_index,4;\n"
                "add.u64 %fp_addr,%fp_output,%fp_delta;\n"
                f"@%fp_valid st.global.u32 [%fp_addr],{value};\nFP_STORE_SKIP_{chunk}_{channel}:\n")
    for chunk, match in enumerate(raw):
        mask = match[3]
        edits.append((match.end(), store(chunk, 0, mask)))
        limit = raw[chunk+1].start() if chunk < 10 else len(body)
        pops = list(re.finditer(r"popc\.b32\s+%r\d+,\s*"+re.escape(mask)+r";", body[match.end():limit]))
        if len(pops) != 1:
            raise ValueError("Final mask popcount anchor changed")
        edits.append((match.end()+pops[0].end(), store(chunk, 1, mask)))
    for at, code in sorted(edits, reverse=True):
        body = body[:at]+code+body[at:]
    # All branch destinations must remain inside this diagnostic slice.
    body += "$L__BB75_125:\n"
    body = body.replace(start, start+"mov.u32 %fp_raw_count,0;\nmov.u32 %fp_final_count,0;\nmov.u32 %fp_raw_hash,0;\nmov.u32 %fp_final_hash,0;\n",1)
    labels = set(re.findall(r"^(\$L__BB75_\d+):", body, re.M))
    branches = set(re.findall(r"\bbra(?:\.uni)?\s+(\$L__BB75_\d+)", body))
    if branches-labels:
        raise ValueError(f"External branches in slice: {branches-labels}")
    header = f""".version 9.4
.target sm_90
.address_size 64
.extern .shared .align 16 .b8 {DYN}[];
.visible .entry {ENTRY}(.param .u64 fp_input_param,.param .u64 fp_output_param,.param .u32 fp_mode_param)
.maxnreg 64
{{
"""
    declarations = """.reg .u32 %fp_tid,%fp_cta,%fp_i,%fp_value,%fp_index;
.reg .u64 %fp_input,%fp_output,%fp_delta,%fp_addr;
.reg .u32 %fp_mode,%fp_stride,%fp_count,%fp_hash,%fp_raw_count,%fp_final_count,%fp_raw_hash,%fp_final_hash;
.reg .pred %fp_valid,%fp_done,%fp_summary;
"""
    init = f"""ld.param.u64 %fp_input,[fp_input_param];
ld.param.u64 %fp_output,[fp_output_param];
ld.param.u32 %fp_mode,[fp_mode_param];
setp.ne.u32 %fp_summary,%fp_mode,0;
selp.u32 %fp_stride,11776,{OUTPUT_WORDS*4},%fp_summary;
mov.u32 %fp_tid,%tid.x;
mov.u32 %fp_cta,%ctaid.x;
mul.wide.u32 %fp_delta,%fp_cta,{ROW_WORDS*4};
add.u64 %fp_input,%fp_input,%fp_delta;
mul.wide.u32 %fp_delta,%fp_cta,%fp_stride;
add.u64 %fp_output,%fp_output,%fp_delta;
@%fp_summary bra FP_COPY_BEGIN;
mov.u32 %fp_i,%fp_tid;
FP_ZERO:
setp.ge.u32 %fp_done,%fp_i,{OUTPUT_WORDS};
@%fp_done bra FP_COPY_BEGIN;
mul.wide.u32 %fp_delta,%fp_i,4;
add.u64 %fp_addr,%fp_output,%fp_delta;
mov.u32 %fp_value,0;
st.global.u32 [%fp_addr],%fp_value;
add.u32 %fp_i,%fp_i,512;
bra FP_ZERO;
FP_COPY_BEGIN:
mov.u32 %r1249,{DYN};
mov.u32 %fp_i,%fp_tid;
FP_COPY:
setp.ge.u32 %fp_done,%fp_i,8064;
@%fp_done bra FP_STATICS;
mul.wide.u32 %fp_delta,%fp_i,4;
add.u64 %fp_addr,%fp_input,%fp_delta;
ld.global.u32 %fp_value,[%fp_addr+256];
shl.b32 %fp_index,%fp_i,2;
add.u32 %fp_index,%r1249,%fp_index;
st.shared.u32 [%fp_index],%fp_value;
add.u32 %fp_i,%fp_i,512;
bra FP_COPY;
FP_STATICS:
"""
    if summary:
        # Specialize before JIT: the timing entry has no mode dispatch, full
        # mask writes, or output-zeroing loop. Keep the third ABI parameter.
        init = init.replace("ld.param.u32 %fp_mode,[fp_mode_param];\n"
                            "setp.ne.u32 %fp_summary,%fp_mode,0;\n"
                            f"selp.u32 %fp_stride,11776,{OUTPUT_WORDS*4},%fp_summary;\n",
                            "mov.u32 %fp_stride,11776;\n")
        zero_start = init.index("@%fp_summary bra FP_COPY_BEGIN;\n")
        zero_end = init.index("FP_COPY_BEGIN:\n", zero_start)
        init = init[:zero_start]+init[zero_end:]
        declarations = declarations.replace("%fp_mode,", "").replace(",%fp_summary", "")
    for offset, count, name in [(16,16,"4s_bg"),(32,11,"4s_qm"),(43,11,"4s_em")]:
        for i in range(count):
            init += f"setp.eq.u32 %fp_valid,%fp_tid,{offset+i};\n@%fp_valid ld.global.u32 %fp_value,[%fp_input+{4*(offset+i)}];\n@%fp_valid st.shared.u32 [{BASE+name}+{4*i}],%fp_value;\n"
    init += "bar.sync 0;\n"
    for i, reg in enumerate(["%r30","%r31","%r32","%r33","%r75","%r76","%r1","%r57","%f353","%f354","%f355","%f356","%r29","%f1"]):
        init += f"ld.global.b32 {reg},[%fp_input+{i*4}];\n"
    init += "mov.u32 %r8389,%fp_tid;\nand.b32 %r3,%fp_tid,31;\nand.b32 %r8040,%fp_tid,-32;\n"
    init += setup
    init += "setp.ge.s32 %fp_done,%r8040,%r76;\n@%fp_done bra FP_EXIT;\n"
    tail = """@!%fp_summary bra FP_NEXT;
setp.ge.u32 %fp_valid,%r84,736;
@%fp_valid bra FP_NEXT;
mul.wide.u32 %fp_delta,%r84,16;
add.u64 %fp_addr,%fp_output,%fp_delta;
st.global.v4.u32 [%fp_addr],{%fp_raw_count,%fp_final_count,%fp_raw_hash,%fp_final_hash};
FP_NEXT:
add.s32 %r8040,%r8040,512;
setp.lt.s32 %fp_valid,%r8040,%r76;
@%fp_valid bra $L__BB75_55;
FP_EXIT:
ret;
}
"""
    if summary:
        tail = tail.replace("@!%fp_summary bra FP_NEXT;\n", "", 1)
    result = header+regdecl+declarations+init+body+tail
    if summary and any(token in result for token in ("%fp_summary", "FP_ZERO:", "FP_STORE_SKIP_", "ld.param.u32 %fp_mode")):
        raise ValueError("Summary specialization left runtime mode/full-output code")
    return result, {"entry":ENTRY,"source_sha256":SOURCE_SHA,"output_sha256":hashlib.sha256(result.encode()).hexdigest(),"summary_specialized":bool(summary),"row_words":ROW_WORDS,"output_shape_per_cta":[TARGETS,4] if summary else [TARGETS,CHUNKS,2],"summary_shape_per_cta":[TARGETS,4],"summary_fields":["raw_popcount_sum","final_popcount_sum","raw_xor_rotl_3j","final_xor_rotl_3j"],"block_threads":512,"maxnreg":64,"hmma_instructions":88,"boundary":"cached source features + FP32 target coordinates -> target quantization + geometry/type/ownership masks; excludes source preparation and queue compaction"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--summary", action="store_true", help="Generate a compile-time summary-only entry; mode parameter is ignored")
    args = parser.parse_args()
    ptx, metadata = generate(Path(args.input).read_text(), summary=args.summary)
    Path(args.output).write_text(ptx)
    Path(args.output+".json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
