package com.micklab.llamaimage.npu;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/**
 * Builds a runnable ONNX model on the device from a weightless template + weight map (published by
 * scripts/npu/make_template.py) and an SD1.5 single-file .safetensors checkpoint. Same algorithm as
 * scripts/npu/assemble.py: for each map entry read tensor `key` as fp16, transpose (2-D view) if
 * `transpose`, and append it at `offset` of the weights file the template references.
 */
public final class NpuModelAssembler {

    public interface Progress {
        void onProgress(int percent);
    }

    private NpuModelAssembler() {}

    /**
     * Writes {@code <outDir>/<name>.onnx} (template copy) and its weights file. Returns the model.
     * Writes to temporary names first, so an interrupted run never leaves a half model behind.
     */
    public static File assemble(File templateDir, String name, File checkpoint, File outDir, Progress progress)
            throws IOException {
        return assemble(templateDir, name, checkpoint, null, outDir, progress);
    }

    /** Map keys starting with this are read from the motion module file (video UNet, AnimateDiff). */
    public static final String MOTION_PREFIX = "motion:";

    /**
     * Same, with a second weight source: keys "motion:&lt;key&gt;" are read from {@code motion}
     * (scripts/npu-video/make_video_template.py), the rest from the checkpoint.
     */
    public static File assemble(File templateDir, String name, File checkpoint, File motion, File outDir,
                                Progress progress) throws IOException {
        return assemble(templateDir, name, checkpoint, motion, null, outDir, progress);
    }

    /**
     * @param motionLora optional AnimateDiff motion LoRA (diffusers format, e.g. camera zoom / pan):
     *                   merged into the motion module weights, W += up @ down.
     */
    public static File assemble(File templateDir, String name, File checkpoint, File motion, File motionLora,
                                File outDir, Progress progress) throws IOException {
        JSONObject map;
        try {
            map = new JSONObject(IoUtil.readString(new File(templateDir, name + ".map.json")));
        } catch (org.json.JSONException e) {
            throw new IOException(name + ".map.json を解析できません", e);
        }
        if (!outDir.isDirectory() && !outDir.mkdirs()) throw new IOException("作成できません: " + outDir);
        String weightsName;
        long total;
        JSONArray tensors;
        try {
            weightsName = map.getString("weights_file");
            total = map.getLong("total_bytes");
            tensors = map.getJSONArray("tensors");
        } catch (org.json.JSONException e) {
            throw new IOException(name + ".map.json の形式が不正です", e);
        }
        File weights = new File(outDir, weightsName);
        File tmpWeights = new File(outDir, weightsName + ".tmp");
        try (SafetensorsFile ck = new SafetensorsFile(checkpoint);
             SafetensorsFile mo = motion != null ? new SafetensorsFile(motion) : null;
             SafetensorsFile lo = motionLora != null ? new SafetensorsFile(motionLora) : null;
             FileOutputStream fos = new FileOutputStream(tmpWeights);
             FileChannel out = fos.getChannel()) {
            long written = 0;
            int lastPct = -1;
            for (int i = 0; i < tensors.length(); i++) {
                JSONObject t = tensors.getJSONObject(i);
                String key = t.getString("key");
                SafetensorsFile src = ck;
                if (key.startsWith(MOTION_PREFIX)) {
                    if (mo == null) throw new IOException("動きモジュールが必要です: " + key);
                    src = mo;
                    key = key.substring(MOTION_PREFIX.length());
                }
                JSONArray dims = t.getJSONArray("dims");
                long offset = t.getLong("offset"), length = t.getLong("length");
                if (offset != written) throw new IOException("map のオフセットが不連続です: " + t.getString("name"));
                short[] v = src.readFp16(key);
                if (lo != null && src == mo) v = mergeLora(lo, key, v);
                if ((long) v.length * 2 != length) {
                    throw new IOException("テンソルの大きさが一致しません（SD1.5 系ではないモデル？）: " + key);
                }
                if (t.getBoolean("transpose")) {
                    // Source viewed as [rows, cols] with rows = first dim; result is its transpose.
                    SafetensorsFile.Entry e = src.entries.get(key);
                    int rows = (int) e.shape[0];
                    int cols = v.length / rows;
                    short[] tr = new short[v.length];
                    for (int r = 0; r < rows; r++) {
                        for (int c = 0; c < cols; c++) tr[c * rows + r] = v[r * cols + c];
                    }
                    v = tr;
                }
                long expect = 2;
                for (int d = 0; d < dims.length(); d++) expect *= dims.getLong(d);
                if (expect != length) throw new IOException("map の dims が不正です: " + t.getString("name"));
                ByteBuffer bb = ByteBuffer.allocate(v.length * 2).order(ByteOrder.LITTLE_ENDIAN);
                bb.asShortBuffer().put(v);
                while (bb.hasRemaining()) out.write(bb);
                written += length;
                int pct = (int) (written * 100 / Math.max(1, total));
                if (progress != null && pct != lastPct) {
                    progress.onProgress(pct);
                    lastPct = pct;
                }
            }
            if (written != total) throw new IOException("重みの合計が一致しません");
            out.force(false);
        } catch (org.json.JSONException e) {
            tmpWeights.delete();
            throw new IOException(name + ".map.json の形式が不正です", e);
        } catch (IOException | RuntimeException e) {
            tmpWeights.delete();
            throw e;
        }
        File model = new File(outDir, name + ".onnx");
        File tmpModel = new File(outDir, name + ".onnx.tmp");
        IoUtil.copy(new File(templateDir, name + ".template.onnx"), tmpModel);
        IoUtil.move(tmpWeights, weights);
        IoUtil.move(tmpModel, model);
        return model;
    }

    /**
     * Motion module key "X.attn1.to_k.weight" / "X.attn1.to_out.0.weight" -> LoRA pair
     * "unet.X.attn1.processor.to_k_lora.{down,up}.weight"; returns {@code w} with up @ down added.
     */
    static short[] mergeLora(SafetensorsFile lora, String key, short[] w) throws IOException {
        String base;
        if (key.endsWith(".to_out.0.weight")) base = key.substring(0, key.length() - ".to_out.0.weight".length()) + ".processor.to_out_lora";
        else if (key.matches(".*\\.to_[qkv]\\.weight")) {
            int d = key.lastIndexOf(".to_");
            base = key.substring(0, d) + ".processor" + key.substring(d, d + 5) + "_lora";
        } else return w;
        String dk = "unet." + base + ".down.weight", uk = "unet." + base + ".up.weight";
        SafetensorsFile.Entry de = lora.entries.get(dk), ue = lora.entries.get(uk);
        if (de == null || ue == null) return w;
        int r = (int) de.shape[0], in = (int) de.shape[1], out = (int) ue.shape[0];
        if ((long) in * out != w.length || ue.shape[1] != r) throw new IOException("LoRA の形が一致しません: " + key);
        float[] down = lora.readF32(dk), up = lora.readF32(uk);
        short[] o = new short[w.length];
        float[] row = new float[in];
        for (int i = 0; i < out; i++) {
            java.util.Arrays.fill(row, 0f);
            for (int k = 0; k < r; k++) {
                float u = up[i * r + k];
                if (u == 0f) continue;
                for (int j = 0, dOff = k * in; j < in; j++) row[j] += u * down[dOff + j];
            }
            for (int j = 0; j < in; j++) o[i * in + j] = Fp16.fromFloat(Fp16.toFloat(w[i * in + j]) + row[j]);
        }
        return o;
    }
}
