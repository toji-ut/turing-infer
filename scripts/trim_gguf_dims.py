#!/usr/bin/env python3
"""Copies a GGUF file without trailing dimensions of size 1 in its tensor list. The converter that
made our Qwen3.5 files writes matrices as [n, m, 1, 1]. llama.cpp and this engine accept that,
Magnitude does not. Metadata and tensor data are copied unchanged, and the data is compared.

Usage: scripts/trim_gguf_dims.py IN.gguf OUT.gguf
"""
import hashlib, struct, sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def main(src, dst):
    f = open(src, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]
    u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    string = lambda: f.read(u64())

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            inner, n = u32(), u64()
            if inner in SIZES:
                return f.seek(SIZES[inner] * n, 1)
            return [value(inner) for _ in range(n)] and None
        return f.read(SIZES[kind])

    assert f.read(4) == b"GGUF" and u32() == 3
    tensors, pairs, align = u64(), u64(), 32
    for _ in range(pairs):
        key, kind = string(), u32()
        v = value(kind)
        if key == b"general.alignment":
            align = struct.unpack("<I", v)[0]
    head_end = f.tell()
    infos, trimmed = [], 0
    for _ in range(tensors):
        name, n = string(), u32()
        dims = [u64() for _ in range(n)]
        rest = f.read(12)  # type and offset within the data
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        trimmed += len(dims) < n
        infos.append(struct.pack("<Q", len(name)) + name
                     + struct.pack(f"<I{len(dims)}Q", len(dims), *dims) + rest)
    pad = lambda at: -at % align
    data = f.tell() + pad(f.tell())
    f.seek(0)
    with open(dst, "wb") as out:
        out.write(f.read(head_end) + b"".join(infos))
        out.write(bytes(pad(out.tell())))
        new_data = out.tell()
        f.seek(data)
        while chunk := f.read(1 << 24):
            out.write(chunk)

    def digest(path, at):
        h = hashlib.sha256()
        with open(path, "rb") as g:
            g.seek(at)
            while chunk := g.read(1 << 24):
                h.update(chunk)
        return h.hexdigest()

    a, b = digest(src, data), digest(dst, new_data)
    assert a == b, "tensor data differs"
    print(f"{dst}: trimmed {trimmed} of {tensors} tensors, data sha256 {a[:16]} identical")


main(*sys.argv[1:])
