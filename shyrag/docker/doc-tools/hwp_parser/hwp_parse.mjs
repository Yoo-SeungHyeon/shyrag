import fs from "node:fs";
import path from "node:path";
import { parse } from "kordoc";

const [src] = process.argv.slice(2);
try {
  const buf = fs.readFileSync(src);
  const r = await parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    { filePath: path.resolve(src), images: false });
  if (!r.success) throw new Error(`kordoc 변환 실패: ${r.error || r.code || "알 수 없음"}`);
  process.stdout.write(r.markdown || "");
} catch (e) {
  process.stderr.write(String(e?.message || e) + "\n");
  process.exit(1);
}
