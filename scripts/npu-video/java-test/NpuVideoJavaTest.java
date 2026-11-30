package com.micklab.llamaimage.npu;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.List;

/** args: videoTemplates baseAssets checkpoint motion outDir pyAsmDir("-" = no comparison) taesdVideo prompt [steps [chain|t2v [seed [cfg [negative [motionLora]]]]]] */
public class NpuVideoJavaTest {
    public static void main(String[] a) throws Exception {
        File vt = new File(a[0]), ba = new File(a[1]), ck = new File(a[2]), mo = new File(a[3]), out = new File(a[4]);
        File base = new File(out, "base"), video = new File(out, "video");
        long t0 = System.currentTimeMillis();
        NpuModelAssembler.assemble(ba, "text_encoder", ck, base, null);
        for (String f : new String[]{"tokenizer_vocab.json", "tokenizer_merges.txt"}) IoUtil.copy(new File(ba, f), new File(base, f));
        for (String p : NpuVideoPipeline.partsIn(vt, ".map.json")) {
            NpuModelAssembler.assemble(vt, p, ck, mo, a.length > 13 && !a[13].isEmpty() ? new File(a[13]) : null, video, null);
            if (a[5].equals("-")) continue;
            String j = sha(new File(video, p + ".weights")), py = sha(new File(a[5], p + ".weights"));
            System.out.println("[java] " + p + ".weights java=" + j.substring(0, 16) + " python=" + py.substring(0, 16) + (j.equals(py) ? " SAME" : " DIFF"));
            if (!j.equals(py)) throw new IllegalStateException("assembly differs");
        }
        IoUtil.copy(new File(a[6]), new File(video, "taesd_decoder_video.onnx"));
        System.out.println("[java] assembled in " + (System.currentTimeMillis() - t0) / 1000 + "s; timesteps "
                + java.util.Arrays.toString(NpuVideoPipeline.timesteps(a.length > 8 ? Integer.parseInt(a[8]) : 4)));
        int steps = a.length > 8 ? Integer.parseInt(a[8]) : 4;
        boolean chain = a.length > 9 && a[9].equals("chain");
        long seed = a.length > 10 ? Long.parseLong(a[10]) : 42;
        float cfg = a.length > 11 ? Float.parseFloat(a[11]) : 1f;
        String neg = a.length > 12 ? a[12] : "";
        try (NpuVideoPipeline vp = new NpuVideoPipeline(base, video, null, null, msg -> System.out.println(msg))) {
            long t1 = System.currentTimeMillis();
            NpuVideoPipeline.Listener li = new NpuVideoPipeline.Listener() {
                public void onStep(int s, int n, long ms) { System.out.println("[java] step " + s + "/" + n + " " + ms + "ms"); }
                public boolean isCancelled() { return false; }
            };
            List<byte[]> fr = new java.util.ArrayList<>();
            float[] x = vp.generateLatents(a[7], neg, cfg, steps, seed, null, 0, li);
            for (int f = 0; f < vp.frames; f++) fr.add(vp.decodeFrame(x, f));
            try (java.io.DataOutputStream d = new java.io.DataOutputStream(new java.io.BufferedOutputStream(
                    new java.io.FileOutputStream(new File(out, "latents.f32"))))) {   // little-endian float32 [frames,4,h,w]
                for (float v : x) d.writeInt(Integer.reverseBytes(Float.floatToIntBits(v)));
            }
            if (chain) {   // the app's next window: anchored on the last frame (motion 3 = start step steps/4)
                float[] x2 = vp.generateLatents(a[7], steps, seed + 1, vp.frameLatent(x, vp.frames - 1), steps / 4, li);
                for (int f = 1; f < vp.frames; f++) fr.add(vp.decodeFrame(x2, f));
            }
            System.out.println("[java] " + fr.size() + " frames " + vp.size + "px in " + (System.currentTimeMillis() - t1) / 1000 + "s");
            int w = vp.size;
            BufferedImage sheet = new BufferedImage(w * fr.size(), w, BufferedImage.TYPE_INT_RGB);
            for (int k = 0; k < fr.size(); k++) {
                byte[] rgb = fr.get(k);
                for (int i = 0; i < w * w; i++) {
                    int r = rgb[i * 3] & 255, g = rgb[i * 3 + 1] & 255, b = rgb[i * 3 + 2] & 255;
                    sheet.setRGB(k * w + i % w, i / w, (r << 16) | (g << 8) | b);
                }
            }
            javax.imageio.ImageIO.write(sheet, "png", new File(out, "java_sheet.png"));
            // the device's NPU-vs-CPU check (here CPU vs CPU: every part must give cos 1)
            if (a.length > 9) return;
            vp.diagnose(a[7], 42, msg -> {
                System.out.println("[java] " + msg);
                if (!msg.contains("cos 1.00000")) throw new IllegalStateException("diagnose: " + msg);
            });
        }
    }

    static String sha(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(f)) {
            byte[] b = new byte[1 << 16];
            int n;
            while ((n = in.read(b)) > 0) md.update(b, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte x : md.digest()) sb.append(String.format("%02x", x));
        return sb.toString();
    }
}
