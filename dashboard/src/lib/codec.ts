import { halfToFloat } from "./f16";

// Mirrors strata/api/codec.py: plain lists, b64 float32, or b64 float16 with a per-channel offset.
export type Encoded =
  | number[]
  | number[][]
  | number[][][]
  | number[][][][]
  | { b64: string; shape: number[]; dtype: "float32" | "float16"; offset?: number[] | null; channel_axis?: number };

export interface Tensor {
  data: Float32Array;
  shape: number[];
}

function b64Bytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function flatten(x: unknown, shape: number[], out: number[]): void {
  if (Array.isArray(x)) {
    if (shape.length === 0 || shape[shape.length - 1] === undefined) shape.push(x.length);
    x.forEach((v) => flatten(v, shape, out));
  } else out.push(Number(x));
}

export function decode(enc: Encoded): Tensor {
  if (Array.isArray(enc)) {
    const flat: number[] = [];
    const shape: number[] = [];
    let probe: unknown = enc;
    while (Array.isArray(probe)) {
      shape.push(probe.length);
      probe = probe[0];
    }
    flatten(enc, [...shape], flat);
    return { data: Float32Array.from(flat), shape };
  }
  const bytes = b64Bytes(enc.b64);
  let data: Float32Array;
  if (enc.dtype === "float16") {
    data = halfToFloat(new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2));
  } else {
    data = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }
  if (enc.offset) {
    const shape = enc.shape;
    const axis = shape.length + (enc.channel_axis ?? -3);
    const inner = shape.slice(axis + 1).reduce((a, b) => a * b, 1);
    const nc = shape[axis];
    for (let i = 0; i < data.length; i++) data[i] += enc.offset[Math.floor(i / inner) % nc];
  }
  return { data, shape: enc.shape };
}
